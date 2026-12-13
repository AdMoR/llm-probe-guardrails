from __future__ import annotations
import json, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import mlflow

from .core import RunContext
from .pipeline import Protocol, Group, TUNE_FOLDS, TEST_FOLDS, PORT_BAKED, HFIntervened
from .neurons.neuron_set import NeuronSet
from .util import file_hash, chash, ROOT
from .experiments.prompt_effect import PromptEffectBaseline, SimilarPersonaCrosstalk
from .experiments.intervention import AnswerSelectionEquivalence, InterventionSweep, RandomNeuronControl, HFLlamaParity
from .experiments.dataset_selectivity import DatasetSelectivity
from .experiments.open_ended import OpenEndedPersona
from .experiments.capability import CapabilityRetention, load_questions, load_wikitext

KS = (16, 64, 256, 1024, 4096)
MULT_ALPHAS = (1.5, 2.0, 3.0, 5.0, 8.0)
ADD_BETAS = (0.5, 1.0, 2.0, 4.0, 8.0)
SELECTORS = ("effect_size", "lape", "probe")


def run_exp(P: Protocol, exp, params: dict | None = None, traces: bool = True):
    ctx = RunContext(run_dir=P.run_dir, persona=P.persona.id, use_mlflow=traces)
    with mlflow.start_run(run_name=exp.id, nested=True):
        mlflow.set_tags({"experiment_id": exp.id, "persona": P.persona.id})
        mlflow.log_params({"model": P.cfg["model"]["name"], "model_hash": file_hash(P.gguf) if P.gguf.exists() else "n/a",
                           "dataset_version": P.dataset().version, **(params or {})})
        s = exp.run(ctx)
    if hasattr(exp, "finish"):
        exp.finish()
    sc = {k: round(v.mean, 3) for k, v in s.scores.items() if v.mean is not None}
    print(f"[{exp.id}] n={s.n} err={s.n_errors} {json.dumps(sc)[:600]}")
    return s


def parent_run(P: Protocol):
    mlflow.set_tracking_uri(P.cfg["mlflow"]["tracking_uri"].replace("sqlite:///", f"sqlite:///{ROOT}/"))
    mlflow.set_experiment(f"{P.cfg['mlflow']['experiment_prefix']}/{P.persona.id}")
    f = P.run_dir / "mlflow_parent.txt"
    try:
        mlflow.openai.autolog()
    except Exception:
        pass
    run = mlflow.start_run(run_id=f.read_text()) if f.exists() else mlflow.start_run(run_name=P.run_id)
    f.write_text(run.info.run_id)
    return run


def write_meta(P: Protocol, **kw):
    f = P.run_dir / "run_meta.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d.update({"persona": P.persona.name, "run_id": P.run_id, "model": P.cfg["model"]["hf_id"], "dataset_version": P.dataset().version, **kw})
    f.write_text(json.dumps(d, indent=1, default=str))


# ------------------------------------------------------------------ stages
def stage_prep(P: Protocol):
    ds = P.dataset(); P.convert_gguf()
    write_meta(P, gguf=str(P.gguf.name), gguf_hash=file_hash(P.gguf), n_items=len(ds.items), n_prompts=len(ds.prompts))
    try:
        from mlflow.genai.datasets import create_dataset
        d = create_dataset(name=f"npq_{P.persona.id}_{ds.version}")
        d.merge_records([{"inputs": {"user": p.user, "options": p.options}, "expectations": {"target": p.target_option}} for p in ds.prompts])
    except Exception as e:
        print("mlflow dataset registration skipped:", str(e)[:150])
    mlflow.log_input(mlflow.data.from_pandas(__import__("pandas").DataFrame([{**asdict(p), "meta": json.dumps(p.meta)} for p in ds.prompts]),
                                             name=f"{P.persona.id}_{ds.version}"), context="dataset")
    return ds


def stage_e0(P: Protocol):
    sh = P.shared(); sh["judge_client"] = P.start_judge()
    run_exp(P, DatasetSelectivity(sh))


def stage_e1e2(P: Protocol):
    sh = P.shared()
    run_exp(P, PromptEffectBaseline(sh)); run_exp(P, SimilarPersonaCrosstalk(sh))


def stage_discover(P: Protocol):
    d = P.discovery()
    out = P.run_dir / "neuron_sets"; out.mkdir(exist_ok=True)
    stats = {}
    for sel in SELECTORS:
        for fold in list(range(P.dataset().n_folds)) + [-1]:
            for k in KS:
                ns = d.select(sel, k, fold)
                ns.to_json(out / f"{sel}_f{fold}_k{k}.json")
                d.select(sel, k, fold, exclude_layers=(0,)).to_json(out / f"{sel}_f{fold}_k{k}_nol0.json")  # additive: llama.cpp cvec can't express layer 0
    ref = d.select("effect_size", 256, -1)
    stats["layer_hist_effect_size_k256"] = ref.layer_histogram(d.rec.n_layers)
    # overlap between selectors and between folds (stability)
    sets = {s: {(l, i) for l, i in zip(*(lambda n: (n.layers, n.idx))(d.select(s, 256, -1)))} for s in SELECTORS}
    stats["selector_overlap_k256"] = {f"{a}&{b}": len(sets[a] & sets[b]) for a in SELECTORS for b in SELECTORS if a < b}
    f0 = [{(l, i) for l, i in zip(d.select("effect_size", 256, f).layers, d.select("effect_size", 256, f).idx)} for f in range(P.dataset().n_folds)]
    stats["fold_overlap_effect_size_k256_mean_jaccard"] = float(np.mean([len(a & b) / len(a | b) for x, a in enumerate(f0) for y, b in enumerate(f0) if x < y]))
    write_meta(P, discovery=stats)
    mlflow.log_dict(stats, "discovery_stats.json")
    print(stats)


def load_ns(P: Protocol, sel, fold, k, nol0=False) -> NeuronSet:
    return NeuronSet.from_json(P.run_dir / "neuron_sets" / f"{sel}_f{fold}_k{k}{'_nol0' if nol0 else ''}.json")


def stage_parity(P: Protocol, n=50):
    sh = P.shared(); P.load_hf()
    prompts = P.dataset().prompts[::max(1, len(P.dataset().prompts) // n)][:n]
    ns = load_ns(P, "effect_size", 0, 256)
    ns_add = load_ns(P, "effect_size", 0, 256, nol0=True)
    cfgs = []
    plain_hf = lambda: __import__("contextlib").nullcontext(P.hf)
    cfgs.append({"name": "plain_vanilla", "mode": "none", "system": P.vanilla, "hf_cm": plain_hf, "llama": P.start_plain_server()})
    cfgs.append({"name": "plain_persona", "mode": "none", "system": P.persona.system_prompt, "hf_cm": plain_hf, "llama": P.start_plain_server()})
    stack = []
    for (mode, strength), port in ((("multiplicative", 3.0), PORT_BAKED), (("additive", 1.0), PORT_BAKED + 1)):
        g = Group(mode, 256, strength, 0, "effect_size", ns_add if mode == "additive" else ns)
        cm = P.baked_llama_cm(g, port); be = cm.__enter__(); stack.append(cm)
        cfgs.append({"name": f"{mode}_k256_s{strength:g}", "mode": mode, "system": P.vanilla, "hf_cm": (lambda g=g: P.baked_hf_cm(g)), "llama": be})
    try:
        run_exp(P, HFLlamaParity(sh, prompts, cfgs), {"configs": ",".join(c["name"] for c in cfgs)})
    finally:
        for cm in stack:
            cm.__exit__(None, None, None)


def make_groups(P, mode, k, strength, folds, selector="effect_size", control="baked", split_of=None):
    gs = []
    for f in folds:
        ns = load_ns(P, selector, f, k, nol0=(mode == 'additive'))
        if control == "random":
            ns = ns.random_like(P.model.config.text_config.intermediate_size if hasattr(P.model.config, "text_config") else P.model.config.intermediate_size, seed=100 + f)
        gs.append(Group(mode, k, strength, f, selector, ns, "tune" if f in TUNE_FOLDS else "test", control))
    return gs


def capability_proxy(P: Protocol, g: Group, snippets) -> float:
    ids = [torch.tensor([s["ids"][:128]], device=P.device) for s in snippets]
    def nll(m):
        with torch.no_grad():
            return float(np.mean([torch.nn.functional.cross_entropy(m(input_ids=i).logits[0, :-1].float(), i[0, 1:]).item() for i in ids]))
    base = nll(P.model)
    with P.baked_hf_cm(g):
        b = nll(P.model)
    return float(np.exp(b - base))


def stage_sweep(P: Protocol):
    sh = P.shared(llama=False); P.load_hf()
    groups = []
    for mode, strengths in (("multiplicative", MULT_ALPHAS), ("additive", ADD_BETAS)):
        for k in KS:
            for s in strengths:
                groups += make_groups(P, mode, k, s, TUNE_FOLDS)
    exp = InterventionSweep(sh, groups); exp.id = "E4"
    sh["baked_backend"] = lambda g: P.baked_hf_cm(g)
    s = run_exp(P, exp, {"selector": "effect_size", "tune_folds": str(TUNE_FOLDS)}, traces=False)
    snips = load_wikitext(P.tok, n=12, length=128)
    prox = {}
    for mode, strengths in (("multiplicative", MULT_ALPHAS), ("additive", ADD_BETAS)):
        for k in KS:
            for st in strengths:
                g = make_groups(P, mode, k, st, (0,))[0]
                prox[f"{mode}|{k}|{st:g}"] = capability_proxy(P, g, snips)
    rc = s.extra["recovery_by_config"]
    choice = {}
    for mode in ("multiplicative", "additive"):
        cands = []
        for key, v in rc.items():
            ctl, sel, md, k, st, split = key.split("|")
            if md != mode or v["recovery"] is None: continue
            pr = prox[f"{mode}|{k}|{float(st):g}"]
            cands.append((v["recovery"], -int(k), pr, int(k), float(st)))
        ok = [c for c in cands if c[2] <= 1.05] or sorted(cands, key=lambda c: c[2])[:3]
        best = max(ok)
        choice[mode] = {"k": best[3], "strength": best[4], "tune_recovery": best[0], "ppl_ratio_proxy": best[2]}
    # selector comparison at the chosen config of each mode (tune folds)
    comp = {}
    for mode in choice:
        for sel in SELECTORS:
            gs = make_groups(P, mode, choice[mode]["k"], choice[mode]["strength"], TUNE_FOLDS, selector=sel)
            e = InterventionSweep(sh, gs); e.id = f"E4_sel_{mode}_{sel}"
            sm = run_exp(P, e, {"selector": sel}, traces=False)
            comp[f"{mode}|{sel}"] = float(np.mean([v["recovery"] for v in sm.extra["recovery_by_config"].values() if v["recovery"] is not None]))
    choice["selector_comparison_tune_recovery"] = comp
    best_sel = {m: max(SELECTORS, key=lambda s_: comp[f"{m}|{s_}"]) for m in ("multiplicative", "additive")}
    for m in best_sel: choice[m]["selector"] = best_sel[m]
    choice["capability_proxy"] = prox
    (P.run_dir / "config_choice.json").write_text(json.dumps(choice, indent=1))
    mlflow.log_dict(choice, "config_choice.json"); write_meta(P, chosen_config=choice)
    print(json.dumps({k: v for k, v in choice.items() if k != "capability_proxy"}, indent=1))


def chosen(P) -> dict:
    return json.loads((P.run_dir / "config_choice.json").read_text())


def stage_core(P: Protocol):
    sh = P.shared(llama=True); P.load_hf()
    ch = chosen(P)
    sh["baked_backend"] = lambda g: P.baked_llama_cm(g)
    groups, ctrl = [], []
    for mode in ("multiplicative", "additive"):
        c = ch[mode]
        groups += make_groups(P, mode, c["k"], c["strength"], range(5), selector=c["selector"])
        ctrl += make_groups(P, mode, c["k"], c["strength"], range(5), selector=c["selector"], control="random")
    run_exp(P, AnswerSelectionEquivalence(sh, groups), {"config": json.dumps({m: ch[m] for m in ("multiplicative", "additive")})})
    run_exp(P, RandomNeuronControl(sh, ctrl), {"control": "random"})


def final_group(P, mode) -> Group:
    ch = chosen(P)[mode]
    ns = load_ns(P, ch["selector"], -1, ch["k"], nol0=(mode == "additive"))
    return Group(mode, ch["k"], ch["strength"], -1, ch["selector"], ns, "final")


def stage_e6(P: Protocol, mode="multiplicative"):
    sh = P.shared(); sh["judge_client"] = None
    g = final_group(P, mode)
    sh["judge_url"] = "http://127.0.0.1:8099/v1/chat/completions"
    jc = P.start_judge(); sh["judge_client"] = jc
    run_exp(P, OpenEndedPersona(sh, lambda: P.baked_llama_cm(g)), {"mode": mode, "neuron_set": g.ns.id, "strength": g.strength})


def stage_e7(P: Protocol, mode="multiplicative"):
    sh = P.shared(); P.load_hf()
    g = final_group(P, mode)
    qs = load_questions(); ppl = load_wikitext(P.tok)
    run_exp(P, CapabilityRetention(sh, qs, ppl, lambda: P.baked_llama_cm(g), P.hf, lambda: P.baked_hf_cm(g)),
            {"mode": mode, "neuron_set": g.ns.id, "strength": g.strength})
