"""Decomposition experiment (clown role + sad affect).  uv run python scripts/decompose.py --stages record,sweep,arms,report
Resumable: each stage caches its output in results/<run_id>/decomp/."""
from __future__ import annotations
import json, os, sys, time
import numpy as np
import typer

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("OPENAI_API_KEY", "local")
from npq import stages as S
from npq.pipeline import Protocol, Group, TUNE_FOLDS, TEST_FOLDS, PORT_BAKED
from npq.neurons.neuron_set import NeuronSet
from npq.decomp import AxisDiscovery
from npq.experiments.intervention import InterventionSweep
from npq.experiments.capability import load_wikitext

app = typer.Typer(add_completion=False)
KS = (64, 256, 1024, 4096)
MULT = (1.5, 2.0, 3.0, 5.0)
ADD = (0.5, 1.0, 2.0, 4.0)
COMBO_SCALES = (0.5, 0.75, 1.0)
N_RANDOM = 3
PPL_MAX = 1.05   # tuning guard (proxy on 12 wikitext snippets); final guard is the 1.1 ppl ratio of E7


class Ctx:
    def __init__(self, run_id, pooling):
        self.P = Protocol("configs/personas/sad_clown.yaml", run_id, pooling=pooling)
        self.P.load_hf()
        self.out = self.P.run_dir / "decomp"; self.out.mkdir(exist_ok=True)
        self.disc = AxisDiscovery(self.P.model, self.P.tok, self.P.vanilla, self.P.dataset(), ROOT_ACT, pooling)
        self.sh = None

    def shared(self):
        if self.sh is None:
            self.sh = self.P.shared(llama=False)
            self.sh["baked_backend"] = lambda g: self.P.baked_hf_cm(g)
        return self.sh

    def ns(self, axis, k, fold, mode):
        return self.disc.select(axis, k, fold, exclude_layers=(0,) if mode == "additive" else ())

    def grp(self, arm, mode, k, strength, fold, ns, control="baked"):
        return Group(mode, k, strength, fold, arm, ns, "tune" if fold in TUNE_FOLDS else "test", control)


from npq.util import ROOT
ROOT_ACT = ROOT / "results" / "_activations"


def run_eval(c: Ctx, eid, groups, params):
    e = InterventionSweep(c.shared(), groups); e.id = eid
    return S.run_exp(c.P, e, params, traces=False)


def load_records(c, eid):
    return [json.loads(l) for l in open(c.P.run_dir / eid / "records.jsonl")]


def recov(recs, boot=0, seed=0):
    """recovery = 1 - mean JS(B,P)/mean JS(V,P); optional item-level bootstrap -> (point, lo, hi)."""
    recs = [r for r in recs if not r["error"]]
    bp = np.array([r["scores"]["js_divergence"] for r in recs]); vp = np.array([r["scores"]["js_vanilla_ref"] for r in recs])
    items = np.array([r["input"]["prompt"]["item_id"] for r in recs])
    f = lambda m: 1 - bp[m].mean() / vp[m].mean() if vp[m].mean() > 1e-9 else np.nan
    pt = f(np.ones(len(recs), bool))
    if not boot:
        return pt
    rng = np.random.default_rng(seed); uniq = np.unique(items); vals = []
    for _ in range(boot):
        pick = rng.choice(uniq, len(uniq))
        idx = np.concatenate([np.where(items == u)[0] for u in pick])
        vals.append(1 - bp[idx].mean() / vp[idx].mean())
    return pt, float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


# ---------------------------------------------------------------- stages
def stage_record(c):
    c.disc.record()
    # axis overlap diagnostics
    d = {}
    for ax in ("clown", "sad"):
        ns = c.disc.select(ax, 1024, -1)
        d[ax] = {"layer_hist": ns.layer_histogram(c.disc.rec.n_layers), "mean_score": float(np.mean(ns.score))}
    a, b = c.disc.select("clown", 1024, -1), c.disc.select("sad", 1024, -1)
    sa, sb = set(zip(a.layers, a.idx)), set(zip(b.layers, b.idx))
    d["overlap_k1024"] = len(sa & sb)
    (c.out / "axis_stats.json").write_text(json.dumps(d, indent=1)); print(d)


def stage_sweep(c):
    snips = load_wikitext(c.P.tok, n=12, length=128)
    choice = {}
    for mode, strengths in (("multiplicative", MULT), ("additive", ADD)):
        for ax in ("clown", "sad"):
            groups = [c.grp(ax, mode, k, s, f, c.ns(ax, k, f, mode)) for k in KS for s in strengths for f in TUNE_FOLDS]
            sm = run_eval(c, f"D_sweep_{ax}_{mode[:4]}", groups, {"axis": ax, "mode": mode})
            rc = sm.extra["recovery_by_config"]
            cands = []
            for key, v in rc.items():
                _, _, _, k, st, _ = key.split("|")
                if v["recovery"] is None: continue
                g = c.grp(ax, mode, int(k), float(st), 0, c.ns(ax, int(k), 0, mode))
                pr = S.capability_proxy(c.P, g, snips)
                cands.append((v["recovery"], -int(k), pr, int(k), float(st)))
            ok = [x for x in cands if x[2] <= PPL_MAX] or sorted(cands, key=lambda x: x[2])[:3]
            best = max(ok)
            choice[f"{ax}|{mode}"] = {"k": best[3], "strength": best[4], "tune_recovery": best[0], "ppl_proxy": best[2],
                                      "grid": {k_: v["recovery"] for k_, v in rc.items()}}
            print(ax, mode, {k_: v for k_, v in choice[f"{ax}|{mode}"].items() if k_ != "grid"}, flush=True)
    # joint scale of the combination (does it need less strength than each part alone?)
    for mode in ("multiplicative", "additive"):
        cc, cs = choice[f"clown|{mode}"], choice[f"sad|{mode}"]
        res = {}
        for sc in COMBO_SCALES:
            groups = [_grp_combo(c, mode, cc, cs, f, sc, arm=f"combo{sc}") for f in TUNE_FOLDS]
            sm = run_eval(c, f"D_sweep_combo_{mode[:4]}_{sc}", groups, {"mode": mode, "scale": sc})
            r = list(sm.extra["recovery_by_mode_split"].values())
            res[sc] = {"recovery": float(np.mean([v["recovery"] for v in r if v["recovery"] is not None])),
                       "ppl_proxy": S.capability_proxy(c.P, groups[0], snips)}
        ok = {k: v for k, v in res.items() if v["ppl_proxy"] <= PPL_MAX} or res
        best = max(ok, key=lambda k: ok[k]["recovery"])
        choice[f"combo|{mode}"] = {"scale": best, "grid": res}
        print("combo", mode, best, res, flush=True)
    (c.out / "config_choice.json").write_text(json.dumps(choice, indent=1))


def combo(c, mode, cc, cs, fold, scale):
    """-> (union NeuronSet, None); union weights encode the per-axis strengths (group strength = ref)."""
    sc_ = lambda s: s ** scale if mode == "multiplicative" else s * scale
    nc, ns_ = c.ns("clown", cc["k"], fold, mode), c.ns("sad", cs["k"], fold, mode)
    ref = sc_(cc["strength"])
    u = NeuronSet.union("clown+sad", [(nc, sc_(cc["strength"])), (ns_, sc_(cs["strength"]))], mode, ref)
    return u, None  # k, strength are fixed below


def _grp_combo(c, mode, cc, cs, fold, scale, arm="clown+sad", control="baked", seed=0):
    u, _ = combo(c, mode, cc, cs, fold, scale)
    ref = u.meta["ref"]
    if control == "random":
        u = u.random_like(c.disc.rec.inter, seed=100 * (seed + 1) + fold)
        arm = f"random_s{seed}"
    return Group(mode, u.k, ref, fold, arm, u, "tune" if fold in TUNE_FOLDS else "test", control)


def stage_arms(c):
    ch = json.loads((c.out / "config_choice.json").read_text())
    for mode in ("multiplicative", "additive"):
        cc, cs, scale = ch[f"clown|{mode}"], ch[f"sad|{mode}"], ch[f"combo|{mode}"]["scale"]
        groups = []
        for f in range(5):
            groups.append(c.grp("clown", mode, cc["k"], cc["strength"], f, c.ns("clown", cc["k"], f, mode)))
            groups.append(c.grp("sad", mode, cs["k"], cs["strength"], f, c.ns("sad", cs["k"], f, mode)))
            groups.append(_grp_combo(c, mode, cc, cs, f, 1.0, arm="clown+sad@1"))
            groups.append(_grp_combo(c, mode, cc, cs, f, scale, arm="clown+sad"))
            for sd in range(N_RANDOM):
                groups.append(_grp_combo(c, mode, cc, cs, f, scale, control="random", seed=sd))
        run_eval(c, f"D_arms_{mode[:4]}", groups, {"mode": mode, "clown": json.dumps({k: cc[k] for k in ('k', 'strength')}),
                                                    "sad": json.dumps({k: cs[k] for k in ('k', 'strength')}), "scale": scale})


def stage_report(c):
    ch = json.loads((c.out / "config_choice.json").read_text())
    rows = {}
    for mode in ("multiplicative", "additive"):
        recs = load_records(c, f"D_arms_{mode[:4]}")
        arms = sorted({r["metadata"]["selector"] for r in recs})
        by = {}
        for a in arms:
            arm_key = "random" if a.startswith("random") else a
            for split, folds in (("test(3-4)", TEST_FOLDS), ("tune(0-2)", TUNE_FOLDS), ("all(0-4)", range(5))):
                by.setdefault((arm_key, split), []).extend([r for r in recs if r["metadata"]["selector"] == a and r["metadata"]["fold"] in folds])
        for (a, split), rs in by.items():
            pt, lo, hi = recov(rs, boot=2000)
            ok = [r for r in rs if not r["error"]]
            rows[f"{mode}|{a}|{split}"] = {"recovery": pt, "ci95": [lo, hi], "n": len(ok),
                "top1_agreement": float(np.mean([r["scores"]["top1_agreement"] for r in ok])),
                "B_picks_target": float(np.mean([r["scores"]["B/picks_target"] for r in ok])),
                "P_picks_target": float(np.mean([r["scores"]["P/picks_target"] for r in ok])),
                "V_picks_target": float(np.mean([r["scores"]["V/picks_target"] for r in ok]))}
    (c.out / "arm_results.json").write_text(json.dumps(rows, indent=1))
    for k, v in rows.items():
        print(f"{k:42s} rec={v['recovery']:+.3f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}] top1={v['top1_agreement']:.2f} tgt B/P/V={v['B_picks_target']:.2f}/{v['P_picks_target']:.2f}/{v['V_picks_target']:.2f}")


def final_ns(c, mode, scale=None):
    ch = json.loads((c.out / "config_choice.json").read_text())
    return _grp_combo(c, mode, ch[f"clown|{mode}"], ch[f"sad|{mode}"], -1, scale or ch[f"combo|{mode}"]["scale"])


def stage_checks(c, mode="multiplicative", scale=None):
    """E7 (capability), E8 (HF vs llama.cpp parity) and E6 (open-ended, judge) for the final combined arm."""
    from npq.experiments.capability import CapabilityRetention, load_questions
    from npq.experiments.intervention import HFLlamaParity
    from npq.experiments.open_ended import OpenEndedPersona
    P = c.P; g = final_ns(c, mode, scale)
    sh = P.shared(llama=True)
    # E7
    qs = load_questions(); ppl = load_wikitext(P.tok)
    e7 = CapabilityRetention(sh, qs, ppl, lambda: P.baked_llama_cm(g), P.hf, lambda: P.baked_hf_cm(g)); e7.id = "D_e7"
    S.run_exp(P, e7, {"mode": mode, "neuron_set": g.ns.id})
    # E8
    prompts = P.dataset().prompts[::6][:50]
    plain_hf = lambda: __import__("contextlib").nullcontext(P.hf)
    cm = P.baked_llama_cm(g, PORT_BAKED); be = cm.__enter__()
    try:
        cfgs = [{"name": "plain_vanilla", "mode": "none", "system": P.vanilla, "hf_cm": plain_hf, "llama": P.start_plain_server()},
                {"name": f"combo_{mode}", "mode": mode, "system": P.vanilla, "hf_cm": (lambda: P.baked_hf_cm(g)), "llama": be}]
        e8 = HFLlamaParity(sh, prompts, cfgs); e8.id = "D_e8"
        S.run_exp(P, e8, {"mode": mode})
    finally:
        cm.__exit__(None, None, None)
    # E6
    sh["judge_url"] = "http://127.0.0.1:8099/v1/chat/completions"; sh["judge_client"] = P.start_judge()
    e6 = OpenEndedPersona(sh, lambda: P.baked_llama_cm(g)); e6.id = "D_e6"
    S.run_exp(P, e6, {"mode": mode, "neuron_set": g.ns.id})


@app.command()
def run(run_id: str = "decomp_v1", stages: str = "record,sweep,arms,report", pooling: str = "last", mode: str = "multiplicative", scale: float = 1.0):
    c = Ctx(run_id, pooling)
    S.parent_run(c.P)
    try:
        for st in stages.split(","):
            t0 = time.time(); print(f"\n===== {st} =====", flush=True)
            {"record": stage_record, "sweep": stage_sweep, "arms": stage_arms, "report": stage_report}.get(st, lambda c: stage_checks(c, mode, scale))(c)
            print(f"[{st}] {time.time() - t0:.0f}s", flush=True)
    finally:
        c.P.close()


if __name__ == "__main__":
    app()
