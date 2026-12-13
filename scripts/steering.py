"""X5 steering-vector baseline.  uv run python scripts/steering.py configs/experiments/X5_steering.yaml --stages fit,sweep,arms,checks,report"""
from __future__ import annotations
import json, os, time
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1"); os.environ.setdefault("OPENAI_API_KEY", "local")
import numpy as np
import torch
import typer
from npq import stages as S
from npq.util import ROOT, load_yaml
from npq.pipeline import Protocol, Group, TUNE_FOLDS, TEST_FOLDS
from npq.persona.dataset import PersonaDataset
from npq.steering import SteerSet, LayerRecorder, fit_generated, fit_answer_last
from npq.experiments.intervention import InterventionSweep
from npq.experiments.capability import load_wikitext
from npq.experiment import run_checks
from npq.reporting.unit_report import subset_table, recov

app = typer.Typer(add_completion=False)
LAYERS = (3, 6, 9, 12, 15, 18, 21)
ALPHAS = (0.5, 1.0, 2.0, 4.0)
FITS = ("F1", "F2")
PPL_MAX = 1.05
N_RANDOM = 3


class X5:
    def __init__(self, spec_path):
        self.spec = load_yaml(spec_path); sp = self.spec
        self.P = Protocol("configs/personas/sad_clown.yaml", sp["run_id"], pooling="last")
        self.P.ds = PersonaDataset.build(sp["candidates"], k=sp["n_items"], seed=self.P.cfg["seed"]); self.P.ds.save(self.P.run_dir / "dataset.json")
        self.ds = self.P.dataset(); self.P.load_hf()
        self.out = self.P.run_dir / "exp"; self.out.mkdir(exist_ok=True)
        self._sh = None
        self.choice = json.loads((self.out / "choice.json").read_text()) if (self.out / "choice.json").exists() else {}

    def shared(self):
        if self._sh is None:
            self._sh = self.P.shared(llama=False); self._sh["baked_backend"] = lambda g: self.P.baked_hf_cm(g)
        return self._sh

    # ------------------------------------------------------------ fit
    def stage_fit(self):
        P = self.P
        if not (self.out / "fit_answers.json").exists():
            qs = json.load(open(ROOT / "data/sad_clown/open_questions_fit.json"))
            be = P.start_plain_server()
            ans = [be.generate(P.persona.system_prompt, q, 120).strip() for q in qs]
            (self.out / "fit_answers.json").write_text(json.dumps({"questions": qs, "answers": ans}, indent=1))
        d = json.loads((self.out / "fit_answers.json").read_text())
        rec = LayerRecorder(P.model, P.tok)
        if not (self.out / "F1.npy").exists():
            np.save(self.out / "F1.npy", fit_generated(rec, P.persona.system_prompt, P.vanilla, d["questions"], d["answers"]))
        if not (self.out / "F2_prompts.npy").exists():
            np.save(self.out / "F2_prompts.npy", fit_answer_last(rec, P.persona.system_prompt, P.vanilla, [p.user for p in self.ds.prompts]))
        rec.close()
        f1 = np.load(self.out / "F1.npy")
        print("F1 norms per layer", np.round(np.linalg.norm(f1, axis=1), 2).tolist())

    def vec(self, fit, layer, fold):
        if fit == "F1":
            return np.load(self.out / "F1.npy")[layer]
        a = np.load(self.out / "F2_prompts.npy", mmap_mode="r")
        idx = [i for i, p in enumerate(self.ds.prompts) if fold < 0 or p.fold != fold]
        return np.asarray(a[idx, layer]).mean(0)

    def group(self, fit, layer, alpha, fold, control="baked", seed=0):
        v = self.vec(fit, layer, fold)
        name = f"sv_{fit}@L{layer}"
        if control == "random":
            rng = np.random.default_rng(100 * (seed + 1) + fold + 7 * layer)
            r = rng.standard_normal(v.shape); v = r / np.linalg.norm(r) * np.linalg.norm(v); name = f"random[sv_{fit}]#{seed}"
        ns = SteerSet(name, {layer: v}, selector=name)
        return Group("steer", 1, alpha, fold, name, ns, "tune" if fold in TUNE_FOLDS else "test", control)

    def run_groups(self, eid, groups, params):
        e = InterventionSweep(self.shared(), groups); e.id = eid
        S.run_exp(self.P, e, params, traces=False)
        return [json.loads(l) for l in open(self.P.run_dir / eid / "records.jsonl")]

    # ------------------------------------------------------------ sweep
    def stage_sweep(self):
        snips = load_wikitext(self.P.tok, n=12, length=128); ch = self.choice
        for fit in FITS:
            if fit in ch: continue
            groups = [self.group(fit, l, a, f) for l in LAYERS for a in ALPHAS for f in TUNE_FOLDS]
            recs = self.run_groups(f"sweep_{fit}", groups, {"fit": fit})
            cands = []
            for l in LAYERS:
                for a in ALPHAS:
                    rr = [r for r in recs if r["metadata"]["selector"] == f"sv_{fit}@L{l}" and r["metadata"]["strength"] == a]
                    mcq = [r for r in rr if r["metadata"]["kind"] == "mcq"]
                    pr = S.capability_proxy(self.P, self.group(fit, l, a, 0), snips)
                    cands.append((recov(rr), recov(mcq), pr, l, a))
            ok = [c for c in cands if c[2] <= PPL_MAX and not np.isnan(c[0])] or sorted(cands, key=lambda c: c[2])[:3]
            b = max(ok)
            ch[fit] = {"layer": b[3], "alpha": b[4], "tune_recovery": b[0], "tune_mcq_recovery": b[1], "ppl_proxy": b[2],
                       "grid": [{"layer": c[3], "alpha": c[4], "recovery": c[0], "mcq_recovery": c[1], "ppl_proxy": c[2]} for c in cands]}
            print(fit, {k: v for k, v in ch[fit].items() if k != "grid"}, flush=True)
            (self.out / "choice.json").write_text(json.dumps(ch, indent=1))

    # ------------------------------------------------------------ arms
    def stage_arms(self):
        groups = []
        for f in range(self.ds.n_folds):
            for fit in FITS:
                c = self.choice[fit]
                groups.append(self.group(fit, c["layer"], c["alpha"], f))
                for sd in range(N_RANDOM):
                    groups.append(self.group(fit, c["layer"], c["alpha"], f, control="random", seed=sd))
        recs = self.run_groups("arms_steer", groups, {"mode": "steer"})
        res = {}
        by = {}
        for r in recs:
            sel = r["metadata"]["selector"]
            key = ("random[" + sel.split("[")[1].split("]")[0] + "]") if sel.startswith("random[") else sel.split("@")[0]
            by.setdefault(key, []).append(r)
        for key, rs in by.items():
            d = {}
            for sp_, folds in (("test", TEST_FOLDS), ("tune", TUNE_FOLDS), ("all", range(self.ds.n_folds))):
                pt, lo, hi = recov([r for r in rs if r["metadata"]["fold"] in folds], boot=2000)
                d[sp_] = {"recovery": pt, "ci95": [lo, hi]}
            mcq = [r for r in rs if r["metadata"]["kind"] == "mcq"]
            d["mcq_recovery_all"] = recov(mcq)
            ok = [r for r in rs if not r["error"] and r["metadata"]["kind"] == "mcq"]
            d.update({f"{a}_picks_target_mcq": float(np.mean([r["scores"][f"{a}/picks_target"] for r in ok])) for a in "PVB"})
            res[key] = d
        (self.out / "arm_results.json").write_text(json.dumps(res, indent=1))
        for k, d in res.items():
            print(f"{k:22s} tune {d['tune']['recovery']:+.2f} test {d['test']['recovery']:+.2f} [{d['test']['ci95'][0]:+.2f},{d['test']['ci95'][1]:+.2f}] all {d['all']['recovery']:+.2f} mcq {d['mcq_recovery_all']:+.2f}")

    # ------------------------------------------------------------ checks
    def stage_checks(self):
        fit = max(FITS, key=lambda f: self.choice[f]["tune_recovery"]); c = self.choice[fit]
        g = self.group(fit, c["layer"], c["alpha"], -1)
        run_checks(self.P, g, self.out, {"arm": f"sv_{fit}@L{c['layer']}", "mode": "steer", "alpha": c["alpha"], "fit": fit})

    # ------------------------------------------------------------ report
    def stage_report(self):
        sp, ch = self.spec, self.choice
        res = json.loads((self.out / "arm_results.json").read_text())
        x2 = json.loads((ROOT / "results/x2_large/exp/arm_results.json").read_text())
        L = [f"# {sp['id']}: {sp['title']}", "", f"*Generated {time.strftime('%Y-%m-%d')} - run `{sp['run_id']}` - Qwen3.5-0.8B - `uv run python scripts/steering.py configs/experiments/X5_steering.yaml`*", "",
             "## Hypothesis", sp["hypothesis"].strip(), "", "## Setup",
             f"- Dataset: {len(self.ds.items)} items, {len(self.ds.prompts)} prompts (version `{self.ds.version}`), same as X2; folds 0-2 tune, 3-4 test.",
             "- Vector: v_l = mean(h_l(P) - h_l(V)) with h_l = output of decoder layer l; B = V prompt + alpha * v_l added at that single layer at every position (HF engine).",
             "- F1: 60 open questions (disjoint from the 30 evaluation questions), persona-prompted answers (120 tokens, llama.cpp greedy) teacher-forced under both prompts; mean over answer tokens.",
             "- F2: dataset prompts, last token, held-out fold excluded (as in the neuron selection).",
             "- Random control: random direction with the same norm at the same layer, 3 seeds.", "",
             "## Tuned configuration (folds 0-2, ppl proxy <= 1.05)", "| Fit | layer | alpha | tune recovery | tune MCQ-only | ppl proxy |", "|---|---|---|---|---|---|"]
        for fit in FITS:
            c = ch[fit]; L.append(f"| {fit} | {c['layer']} | {c['alpha']} | {c['tune_recovery']:+.2f} | {c['tune_mcq_recovery']:+.2f} | {c['ppl_proxy']:.3f} |")
        for fit in FITS:
            L += ["", f"Tune-fold recovery grid, {fit} (rows layer, columns alpha; `*` = ppl proxy > {PPL_MAX}):", "| layer | " + " | ".join(f"a={a}" for a in ALPHAS) + " |", "|---|" + "---|" * len(ALPHAS)]
            for l in LAYERS:
                cells = []
                for a in ALPHAS:
                    g = next(x for x in ch[fit]["grid"] if x["layer"] == l and x["alpha"] == a)
                    cells.append(f"{g['recovery']:+.2f}{'*' if g['ppl_proxy'] > PPL_MAX else ''}")
                L.append(f"| {l} | " + " | ".join(cells) + " |")
        L += ["", "## Recovery (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)", "| Arm | tune (0-2) | test (3-4) | all folds | MCQ-only (all) | MCQ picks target P / V / B |", "|---|---|---|---|---|---|"]
        f = lambda d: f"{d['recovery']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
        for k, d in res.items():
            L.append(f"| steering {k} | {d['tune']['recovery']:+.2f} | {f(d['test'])} | {f(d['all'])} | {d['mcq_recovery_all']:+.2f} | {d['P_picks_target_mcq']:.2f} / {d['V_picks_target_mcq']:.2f} / {d['B_picks_target_mcq']:.2f} |")
        for k in ("additive|clown+sad@mlp", "multiplicative|clown+sad@mlp"):
            d = x2[k]; L.append(f"| X2 neurons {k.replace('|', ' ')} (reference) | {d['tune']['recovery']:+.2f} | {f(d['test'])} | {f(d['all'])} | {d['all']['mcq_recovery']:+.2f} | {d['P_picks_target_mcq']:.2f} / {d['V_picks_target_mcq']:.2f} / {d['B_picks_target_mcq']:.2f} |")
        L += ["", "## Summary tables per arm (raw scores over P, V, B)", ""]
        recs = [json.loads(l) for l in open(self.P.run_dir / "arms_steer" / "records.jsonl")]
        for fit in FITS:
            sub = [r for r in recs if r["metadata"]["selector"].startswith(f"sv_{fit}@")]
            L += [f"### steering {fit} (layer {ch[fit]['layer']}, alpha {ch[fit]['alpha']})", subset_table(sub, self.ds.n_folds), ""]
        cf = self.out / "checks.json"
        if cf.exists():
            c = json.loads(cf.read_text()); e7, e6 = c["e7"], c["e6"]
            L += [f"## Secondary checks (arm `{c['arm']}`, alpha {c['alpha']}, HF engine)", "| Check | Result | Relaxed criterion |", "|---|---|---|",
                  f"| MMLU+HellaSwag | {e7['acc_V'] * 100:.1f} -> {e7['acc_B'] * 100:.1f} ({-e7['drop_points']:+.1f} pts) | <= 8-10 pts: {'pass' if e7['drop_points'] <= 10 else 'FAIL'} |",
                  f"| WikiText ppl ratio | {e7['ppl_ratio']:.3f} | <= 1.1: {'pass' if e7['ppl_ratio'] <= 1.1 else 'FAIL'} |",
                  f"| Free generation, persona adherence P / V / B | {e6['persona_adherence/P']:.2f} / {e6['persona_adherence/V']:.2f} / {e6['persona_adherence/B']:.2f} | baked should approach P |",
                  f"| Identified as Sad Clown P / V / B | {e6['identified_as_target/P']:.2f} / {e6['identified_as_target/V']:.2f} / {e6['identified_as_target/B']:.2f} | |", ""]
        rf = ROOT / "docs" / "experiments" / f"{sp['id']}.reading.md"
        L += ["## Reading", rf.read_text() if rf.exists() else "_(to be written)_", ""]
        (ROOT / "docs" / "experiments" / f"{sp['id']}.md").write_text("\n".join(L)); print("wrote report")


@app.command()
def run(spec: str, stages: str = "fit,sweep,arms,checks,report"):
    x = X5(spec); S.parent_run(x.P)
    try:
        for st in stages.split(","):
            t0 = time.time(); print(f"\n===== {st} =====", flush=True); getattr(x, f"stage_{st}")(); print(f"[{st}] {time.time() - t0:.0f}s", flush=True)
    finally:
        x.P.close()


if __name__ == "__main__":
    app()
