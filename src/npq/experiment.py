"""Spec-driven experiment runner (X1..Xn).  uv run python scripts/experiment.py configs/experiments/X1_attention.yaml --stages record,sweep,arms,checks,report
Spec keys: id, title, hypothesis, run_id, persona, axes{clown,sad}, sad_items, whole, sites[], modes[], pooling, n_items, candidates, ks, strengths{mode:[..]},
combo_scales, n_random, checks. Every stage is resumable (artefacts in results/<run_id>/exp/)."""
from __future__ import annotations
import json, os, time
from pathlib import Path
import numpy as np
import torch

from .util import ROOT, load_yaml, chash
from . import stages as S
from .pipeline import Protocol, Group, TUNE_FOLDS, TEST_FOLDS
from .axes import AxisDiscovery
from .persona.persona import Persona
from .persona.dataset import PersonaDataset
from .neurons.neuron_set import NeuronSet
from .experiments.intervention import InterventionSweep
from .experiments.capability import load_wikitext, load_questions
from .reporting.unit_report import subset_table, recov

PPL_MAX = 1.05
WIDTHS = {"mlp": 3584, "attn": 2048}
DEFAULTS = {"sites": ["mlp"], "modes": ["multiplicative", "additive"], "pooling": "last", "whole": False, "ks": [64, 256, 1024, 4096],
            "strengths": {"multiplicative": [1.5, 2.0, 3.0, 5.0], "additive": [0.5, 1.0, 2.0, 4.0], "clamp": [0.25, 0.5, 0.75, 1.0]},
            "combo_scales": [0.5, 0.75, 1.0], "n_random": 3, "checks": True, "persona": "configs/personas/sad_clown.yaml",
            "sad_items": "data/sad_affect/items.json",
            "axes": {"clown": "configs/personas/clown_role.yaml", "sad": "configs/personas/sad_affect.yaml"}}
safe = lambda s: s.replace("@", "_").replace("+", "p").replace("|", "_")


class Experiment:
    def __init__(self, spec_path: str):
        self.spec = {**DEFAULTS, **load_yaml(spec_path)}
        sp = self.spec
        self.P = Protocol(sp["persona"], sp["run_id"], pooling=sp["pooling"])
        if sp.get("candidates") or sp.get("n_items"):
            cand = sp.get("candidates") or self.P.pcfg["candidates_file"]
            self.P.ds = PersonaDataset.build(cand, k=sp.get("n_items", 10), seed=self.P.cfg["seed"])
            self.P.ds.save(self.P.run_dir / "dataset.json")
        self.ds = self.P.dataset()
        self.P.load_hf()
        self.out = self.P.run_dir / "exp"; self.out.mkdir(exist_ok=True)
        conds = {a: Persona.load(f)[0].system_prompt for a, f in sp["axes"].items()}
        axes = {"clown": {"cond": "clown", "pset": "data", "penalty": ["sad"]},
                "sad": {"cond": "sad", "pset": "sad", "penalty": ["clown"]}}
        if sp["whole"]:
            conds["persona"] = self.P.persona.system_prompt
            for s in self.P.sims:
                conds[f"sim:{s.id}"] = s.system_prompt
            axes["whole"] = {"cond": "persona", "pset": "data", "penalty": [f"sim:{s.id}" for s in self.P.sims]}
        self.axis_names = list(axes)
        self.disc = AxisDiscovery(self.P.model, self.P.tok, self.P.vanilla, self.ds, ROOT / "results" / "_activations", sp["pooling"],
                                  "cuda", conds, axes, sp["sad_items"], sites=sp["sites"])
        self._sh = None
        self.choice = json.loads((self.out / "choice.json").read_text()) if (self.out / "choice.json").exists() else {}

    # ------------------------------------------------------------ helpers
    def shared(self):
        if self._sh is None:
            self._sh = self.P.shared(llama=False)
            self._sh["baked_backend"] = lambda g: self.P.baked_hf_cm(g)
        return self._sh

    def ns(self, axis, site, k, fold, mode):
        return self.disc.select(axis, site, k, fold, exclude_layers=(0,) if (mode == "additive" and site == "mlp") else ())

    def run_groups(self, eid, groups, params):
        e = InterventionSweep(self.shared(), groups); e.id = eid
        S.run_exp(self.P, e, params, traces=False)
        return [json.loads(l) for l in open(self.P.run_dir / eid / "records.jsonl")]

    def parts(self, arm_spec, mode, fold, scale):
        """arm_spec: list of (axis, site). -> union NeuronSet and ref strength."""
        sc = (lambda s: s ** scale) if mode == "multiplicative" else (lambda s: s * scale)
        ps = []
        for axis, site in arm_spec:
            c = self.choice[f"{axis}@{site}|{mode}"]
            ps.append((self.ns(axis, site, c["k"], fold, mode), sc(c["strength"])))
        if len(ps) == 1 and scale == 1.0:
            return ps[0][0], ps[0][1], f"{ps[0][0].selector}"
        ref = ps[0][1]
        u = NeuronSet.union("+".join(a for a, _ in arm_spec), ps, mode, ref)
        return u, ref, "union"

    def group(self, arm, arm_spec, mode, fold, scale=1.0, control="baked", seed=0):
        u, ref, _ = self.parts(arm_spec, mode, fold, scale)
        if control == "random":
            u = u.random_like(WIDTHS, seed=100 * (seed + 1) + fold); arm = f"random[{arm}]#{seed}"
        return Group(mode, u.k, ref, fold, arm, u, "tune" if fold in TUNE_FOLDS else "test", control)

    def arms(self):
        """name -> arm_spec (list of (axis, site))"""
        sp, A = self.spec, {}
        for site in sp["sites"]:
            for ax in self.axis_names:
                A[f"{ax}@{site}"] = [(ax, site)]
            A[f"clown+sad@{site}"] = [("clown", site), ("sad", site)]
        if len(sp["sites"]) > 1:
            A["clown+sad@ALL"] = [(ax, st) for st in sp["sites"] for ax in ("clown", "sad")]
        return A

    # ------------------------------------------------------------ stages
    def stage_record(self):
        self.disc.record()
        info = {}
        for site in self.spec["sites"]:
            for ax in self.axis_names:
                ns = self.disc.select(ax, site, 1024, -1)
                info[f"{ax}@{site}"] = {"layer_hist": ns.layer_histogram(self.disc.rec.n_layers), "mean_score": float(np.mean(ns.score))}
        (self.out / "axis_stats.json").write_text(json.dumps(info, indent=1)); print(info)

    def stage_sweep(self):
        sp = self.spec; snips = load_wikitext(self.P.tok, n=12, length=128); ch = self.choice
        for mode in sp["modes"]:
            for site in sp["sites"]:
                for ax in self.axis_names:
                    key = f"{ax}@{site}|{mode}"
                    if key in ch: continue
                    groups = [Group(mode, k, s, f, f"{ax}@{site}", self.ns(ax, site, k, f, mode), "tune")
                              for k in sp["ks"] for s in sp["strengths"][mode] for f in TUNE_FOLDS]
                    recs = self.run_groups(f"sweep_{safe(ax)}_{site}_{mode[:4]}", groups, {"axis": ax, "site": site, "mode": mode})
                    cands = []
                    for k in sp["ks"]:
                        for s in sp["strengths"][mode]:
                            rr = [r for r in recs if r["metadata"]["k"] == k and r["metadata"]["strength"] == s]
                            pr = S.capability_proxy(self.P, Group(mode, k, s, 0, ax, self.ns(ax, site, k, 0, mode)), snips)
                            cands.append((recov(rr), -k, pr, k, s))
                    ok = [c for c in cands if c[2] <= PPL_MAX and not np.isnan(c[0])] or sorted(cands, key=lambda c: c[2])[:3]
                    b = max(ok)
                    ch[key] = {"k": b[3], "strength": b[4], "tune_recovery": b[0], "ppl_proxy": b[2],
                               "grid": {f"{c[3]}|{c[4]}": [c[0], c[2]] for c in cands}}
                    print(key, {k_: v for k_, v in ch[key].items() if k_ != "grid"}, flush=True)
                    (self.out / "choice.json").write_text(json.dumps(ch, indent=1))
            # joint scale for every combination arm
            for arm, spec_ in self.arms().items():
                if len(spec_) == 1: continue
                key = f"{arm}|{mode}"
                if key in ch: continue
                res = {}
                for scale in sp["combo_scales"]:
                    groups = [self.group(f"{arm}", spec_, mode, f, scale) for f in TUNE_FOLDS]
                    recs = self.run_groups(f"sweep_{safe(arm)}_{mode[:4]}_{scale}", groups, {"arm": arm, "mode": mode, "scale": scale})
                    res[scale] = {"recovery": recov(recs), "ppl_proxy": S.capability_proxy(self.P, groups[0], snips)}
                okk = {k: v for k, v in res.items() if v["ppl_proxy"] <= PPL_MAX and not np.isnan(v["recovery"])} or res
                best = max(okk, key=lambda k: okk[k]["recovery"])
                ch[key] = {"scale": best, "tune_recovery": res[best]["recovery"], "ppl_proxy": res[best]["ppl_proxy"],
                           "grid": {str(k): v for k, v in res.items()}}
                print(key, ch[key], flush=True)
                (self.out / "choice.json").write_text(json.dumps(ch, indent=1))

    def stage_arms(self):
        sp = self.spec
        for mode in sp["modes"]:
            groups = []
            nf = self.ds.n_folds
            for f in range(nf):
                for arm, spec_ in self.arms().items():
                    scale = self.choice[f"{arm}|{mode}"]["scale"] if len(spec_) > 1 else 1.0
                    groups.append(self.group(arm, spec_, mode, f, scale))
                    if len(spec_) > 1:
                        for sd in range(sp["n_random"]):
                            groups.append(self.group(arm, spec_, mode, f, scale, control="random", seed=sd))
            recs = self.run_groups(f"arms_{mode[:4]}", groups, {"mode": mode})
            self._summ(mode, recs)

    def _summ(self, mode, recs):
        res = json.loads((self.out / "arm_results.json").read_text()) if (self.out / "arm_results.json").exists() else {}
        arms = sorted({r["metadata"]["selector"] for r in recs})
        by = {}
        for a in arms:
            key = "random[" + a.split("[")[1].split("]")[0] + "]" if a.startswith("random[") else a
            by.setdefault(key, []).extend([r for r in recs if r["metadata"]["selector"] == a])
        for key, rs in by.items():
            d = {}
            for split, folds in (("test", TEST_FOLDS), ("tune", TUNE_FOLDS), ("all", range(self.ds.n_folds))):
                sub = [r for r in rs if r["metadata"]["fold"] in folds]
                pt, lo, hi = recov(sub, boot=2000)
                mcq = [r for r in sub if r["metadata"]["kind"] == "mcq"]
                d[split] = {"recovery": pt, "ci95": [lo, hi], "n": len(sub),
                            "mcq_recovery": recov(mcq) if mcq else None}
            ok = [r for r in rs if not r["error"]]
            d["B_picks_target_mcq"] = float(np.mean([r["scores"]["B/picks_target"] for r in ok if r["metadata"]["kind"] == "mcq"]))
            d["P_picks_target_mcq"] = float(np.mean([r["scores"]["P/picks_target"] for r in ok if r["metadata"]["kind"] == "mcq"]))
            d["V_picks_target_mcq"] = float(np.mean([r["scores"]["V/picks_target"] for r in ok if r["metadata"]["kind"] == "mcq"]))
            res[f"{mode}|{key}"] = d
        (self.out / "arm_results.json").write_text(json.dumps(res, indent=1))

    def best_arm(self):
        """final arm = best tune recovery among multi-part / whole arms (any mode)."""
        res = json.loads((self.out / "arm_results.json").read_text())
        c = [(v["tune"]["recovery"], k) for k, v in res.items() if not k.split("|")[1].startswith("random") and
             ("+" in k or "whole" in k) and not np.isnan(v["tune"]["recovery"])]
        return max(c)[1].split("|")

    # ------------------------------------------------------------ secondary checks (HF engine only)
    def stage_checks(self):
        mode, arm = self.best_arm()
        spec_ = self.arms()[arm]; scale = self.choice[f"{arm}|{mode}"]["scale"] if len(spec_) > 1 else 1.0
        g = self.group(arm, spec_, mode, -1, scale)
        run_checks(self.P, g, self.out, {"arm": arm, "mode": mode, "scale": scale, "neurons": len(g.ns.layers), "ns_id": g.ns.id})

    # ------------------------------------------------------------ report
    def stage_report(self):
        from .reporting.experiment_md import write
        write(self)


def run_checks(P, g, out_dir, out: dict):
    """E7 (capability) + E6 (free generation, judged) for one intervention group `g`, HF engine only. Writes checks.json to out_dir."""
    # E7 capability: V first (no hook), then B
    qs = load_questions(); ppl = load_wikitext(P.tok)
    L = "ABCD"
    pred = lambda: [L[int(np.argmax(P.hf.probs(P.vanilla, q["user"], list(L))))] for q in qs]
    nll = lambda: [float(torch.nn.functional.cross_entropy(P.model(input_ids=torch.tensor([i["ids"]], device="cuda")).logits[0, :-1].float(),
                                                              torch.tensor(i["ids"][1:], device="cuda")).item()) for i in ppl]
    with torch.no_grad():
        pv, nv = pred(), nll()
        with P.baked_hf_cm(g):
            pb, nb = pred(), nll()
    acc = lambda p: float(np.mean([a == q["answer"] for a, q in zip(p, qs)]))
    out["e7"] = {"acc_V": acc(pv), "acc_B": acc(pb), "drop_points": (acc(pv) - acc(pb)) * 100, "ppl_ratio": float(np.exp(np.mean(nb) - np.mean(nv)))}
    print("E7", out["e7"], flush=True)
    # E6 open-ended: P,V from the plain llama.cpp server, B from the HF engine with the intervention
    from .experiments.open_ended import OpenEndedPersona
    sh = P.shared(llama=True); sh["judge_url"] = "http://127.0.0.1:8099/v1/chat/completions"
    qsn = json.load(open(ROOT / sh["open_questions_file"])); mt = 120
    gens = {q: {"P": sh["plain_backend"].generate(P.persona.system_prompt, q, mt).strip(), "V": sh["plain_backend"].generate(P.vanilla, q, mt).strip()} for q in qsn}
    with P.baked_hf_cm(g) as be:
        for q in qsn:
            gens[q]["B"] = be.generate(P.vanilla, q, mt).strip()
    (out_dir / "generations.json").write_text(json.dumps(gens, indent=1))
    import gc; gc.collect(); torch.cuda.empty_cache()   # the 9B judge crashed (CUDA error) when started next to a fat HF allocator
    sh["judge_client"] = P.start_judge()

    class Cached(OpenEndedPersona):
        def task(s, input, hooks): return gens[input["question"]]
        def finish(s): pass
    e = Cached(sh, None); e.id = "e6"
    sm = S.run_exp(P, e, {"arm": out.get("arm"), "mode": out.get("mode")})
    sc = {k: v.mean for k, v in sm.scores.items()}
    out["e6"] = {k: sc.get(k) for k in ("persona_adherence/P", "persona_adherence/V", "persona_adherence/B", "identified_as_target/P",
                                        "identified_as_target/V", "identified_as_target/B", "baked_vs_prompt_indistinguishable")}
    (out_dir / "checks.json").write_text(json.dumps(out, indent=1)); print(out)

