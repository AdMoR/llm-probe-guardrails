"""Unit experiment report: docs/experiments/<id>.md (auto-generated from artefacts + optional hand-written docs/experiments/<id>.reading.md)."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from ..util import ROOT
from .unit_report import subset_table


def _load(path):
    return [json.loads(l) for l in open(path)]


def write(x) -> Path:
    sp, P, out = x.spec, x.P, x.out
    res = json.loads((out / "arm_results.json").read_text())
    ch = x.choice
    L = [f"# {sp['id']}: {sp['title']}", "", f"*Generated {time.strftime('%Y-%m-%d')} - run `{sp['run_id']}` - model Qwen3.5-0.8B - `uv run python scripts/experiment.py configs/experiments/{sp['id']}.yaml`*", "",
         "## Hypothesis", sp["hypothesis"].strip(), "", "## Setup",
         f"- Dataset: {len(x.ds.items)} items, {len(x.ds.prompts)} prompts (version `{x.ds.version}`), 5 item-level folds; folds 0-2 tune, 3-4 test.",
         f"- Sites: {', '.join(sp['sites'])} (mlp = input of `down_proj`, 3584/layer; attn = input of the attention output projection, 2048/layer; 24 layers)",
         f"- Modes: {', '.join(sp['modes'])}; pooling `{sp['pooling']}`; axes: {', '.join(x.axis_names)}",
         f"- P (target) prompt: \"{P.persona.system_prompt[:400]}{'...' if len(P.persona.system_prompt) > 400 else ''}\"",
         f"- V prompt: \"{P.vanilla}\"; B = V prompt + intervention (HF engine).", "",
         "## Tuned configuration (folds 0-2, ppl proxy <= 1.05)", "| Unit | Mode | k | strength / scale | tune recovery | ppl proxy |", "|---|---|---|---|---|---|"]
    for key, v in ch.items():
        unit, mode = key.split("|")
        L.append(f"| {unit} | {mode} | {v.get('k', '-')} | {v.get('strength', v.get('scale'))} | {v['tune_recovery']:+.2f} | {v['ppl_proxy']:.3f} |")
    L += ["", "## Recovery (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)", "| Mode | Arm | tune (0-2) | test (3-4) | all folds | MCQ-only recovery (all) | MCQ picks target P / V / B |", "|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['recovery']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
    for k, d in res.items():
        mode, arm = k.split("|")
        L.append(f"| {mode} | {arm} | {d['tune']['recovery']:+.2f} | {f(d['test'])} | {f(d['all'])} | {d['all']['mcq_recovery']:+.2f} | "
                 f"{d['P_picks_target_mcq']:.2f} / {d['V_picks_target_mcq']:.2f} / {d['B_picks_target_mcq']:.2f} |")
    L += ["", "## Summary tables per arm (raw scores over P, V, B; each fold = its held-out prompts)", ""]
    for mode in sp["modes"]:
        recs = _load(P.run_dir / f"arms_{mode[:4]}" / "records.jsonl")
        for arm in x.arms():
            sub = [r for r in recs if r["metadata"]["selector"] == arm]
            L += [f"### {mode} - {arm}", subset_table(sub, x.ds.n_folds), ""]
    cf = out / "checks.json"
    if cf.exists():
        c = json.loads(cf.read_text())
        e7, e6 = c["e7"], c["e6"]
        L += ["## Secondary checks (arm `%s`, %s, scale %s, %d neurons, HF engine)" % (c["arm"], c["mode"], c["scale"], c["neurons"]),
              "| Check | Result | Relaxed criterion |", "|---|---|---|",
              f"| MMLU+HellaSwag | {e7['acc_V'] * 100:.1f} -> {e7['acc_B'] * 100:.1f} ({-e7['drop_points']:+.1f} pts) | <= 8-10 pts drop: {'pass' if e7['drop_points'] <= 10 else 'FAIL'} |",
              f"| WikiText ppl ratio | {e7['ppl_ratio']:.3f} | <= 1.1: {'pass' if e7['ppl_ratio'] <= 1.1 else 'FAIL'} |",
              f"| Free generation, persona adherence P / V / B | {e6['persona_adherence/P']:.2f} / {e6['persona_adherence/V']:.2f} / {e6['persona_adherence/B']:.2f} | baked should approach P |",
              f"| Identified as Sad Clown P / V / B | {e6['identified_as_target/P']:.2f} / {e6['identified_as_target/V']:.2f} / {e6['identified_as_target/B']:.2f} | |", ""]
    rf = ROOT / "docs" / "experiments" / f"{sp['id']}.reading.md"
    L += ["## Reading", rf.read_text() if rf.exists() else "_(to be written)_", ""]
    md = "\n".join(L)
    (ROOT / "docs" / "experiments" / f"{sp['id']}.md").write_text(md)
    (P.run_dir / "report_exp.md").write_text(md)
    print("wrote", ROOT / "docs" / "experiments" / f"{sp['id']}.md")
    return ROOT / "docs" / "experiments" / f"{sp['id']}.md"
