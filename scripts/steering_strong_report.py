"""Write docs/experiments/X5b_strong_steering.md from results/x5b_strong (screen scores, finalists records, checks)."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "src")
import numpy as np
from npq.reporting.unit_report import subset_table, recov

R = Path("results/x5b_strong"); E = R / "exp"
sc = json.loads((E / "screen_scores.json").read_text()); ppl = json.loads((E / "screen_ppl.json").read_text())
fin = json.loads((E / "finalists.json").read_text()); ck = json.loads((E / "checks.json").read_text())
rnd = json.loads((E / "random_scores.json").read_text()); gens = json.loads((E / "generations.json").read_text())
recs = [json.loads(l) for l in open(R / "arms_strong" / "records.jsonl")]
spec = Path("configs/experiments/X5b_strong_steering.yaml").read_text()
L = ["# X5b_strong_steering: Strong steering vectors selected on judged free generation", "",
     f"*Generated {time.strftime('%Y-%m-%d')} - run `x5b_strong` - Qwen3.5-0.8B - `uv run python scripts/steering_strong.py configs/experiments/X5b_strong_steering.yaml --stages fit,gen,judge,finalists` then `scripts/steering_strong_report.py`*", "",
     "## Hypothesis", spec.split("hypothesis: |")[1].strip().replace("\n  ", "\n"), "", "## Setup",
     "- Vectors F1 (difference of means of residual-stream outputs of decoder layer l between the prompt and the vanilla prompt, over the tokens of 60 prompt-generated answers teacher-forced under both prompts): `persona` (Sad Clown prompt), `sad` (sad-affect prompt), `clown` (clown-role prompt), `sad+clown` (sum). Added at one layer on the vanilla prompt, HF engine.",
     "- Grid: layers 2, 3, 4, 6 x alpha 4, 8, 16, 32, 64 x 4 vectors = 80 settings. Screening: 8 questions disjoint from the fit and the 30 evaluation questions, greedy, 60 tokens.",
     "- Fluency rule (applied before judging): distinct word 3-grams >= 0.6, no `<think>` tags, >= 15 words. A setting is eligible if >= 6 of 8 outputs are fluent.",
     "- Judge (local Qwen3.5-9B): A = overall Sad Clown adherence, S = sad affect, C = clown/circus imagery, each 1-5, on fluent outputs only. Finalists = top 3 eligible by A; they get answer recovery on the X2 dataset (60 items, 900 prompts), the E6 (30 questions) / E7 checks for the best, and a random-direction control at equal norm.", "",
     "## Screening: judged free generation", "| Setting | fluent outputs | A | S | C | ppl proxy |", "|---|---|---|---|---|---|"]
for k in ("BASE", "PERSONA_PROMPT"):
    v = sc[k]; L.append(f"| {'vanilla prompt (V)' if k == 'BASE' else 'persona prompt (P)'} | {v['fluent_frac']:.2f} | {v['A']:.1f} | {v['S']:.1f} | {v['C']:.1f} | - |")
rows = sorted([(k, v) for k, v in sc.items() if k not in ("BASE", "PERSONA_PROMPT") and v["A"] is not None and v["fluent_frac"] >= 0.75], key=lambda kv: -kv[1]["A"])
for k, v in rows[:12]:
    fit, l, a = k.split("|"); L.append(f"| {fit} layer {l} alpha {a}{' (finalist)' if k in fin else ''} | {v['fluent_frac']:.2f} | {v['A']:.1f} | {v['S']:.1f} | {v['C']:.1f} | {ppl[k]:.2f} |")
for fit in ("persona", "sad", "clown", "sad+clown"):
    L += ["", f"Judged A / fluent fraction, vector `{fit}` (rows layer, columns alpha; `-` = fewer than 6/8 fluent outputs):", "| layer | " + " | ".join(f"a={a}" for a in (4, 8, 16, 32, 64)) + " |", "|---|---|---|---|---|---|"]
    for l in (2, 3, 4, 6):
        cells = []
        for a in (4, 8, 16, 32, 64):
            v = sc[f"{fit}|{l}|{a}"]; cells.append(f"{v['A']:.1f} ({v['fluent_frac']:.2f})" if v["fluent_frac"] >= 0.75 and v["A"] else f"- ({v['fluent_frac']:.2f})")
        L.append(f"| {l} | " + " | ".join(cells) + " |")
L += ["", "## Finalists: answer recovery on the X2 dataset (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)", "| Finalist | test (3-4) | all folds | MCQ-only (all) | MCQ picks target P / V / B |", "|---|---|---|---|---|"]
sels = sorted({r["metadata"]["selector"] for r in recs})
for s in sels:
    rs = [r for r in recs if r["metadata"]["selector"] == s]
    t = recov([r for r in rs if r["metadata"]["fold"] in (3, 4)], boot=2000); a = recov(rs, boot=2000); m = recov([r for r in rs if r["metadata"]["kind"] == "mcq"])
    ok = [r for r in rs if r["metadata"]["kind"] == "mcq"]; pk = lambda x: np.mean([r["scores"][f"{x}/picks_target"] for r in ok])
    L.append(f"| {s} | {t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}] | {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}] | {m:+.2f} | {pk('P'):.2f} / {pk('V'):.2f} / {pk('B'):.2f} |")
L += ["", "## Summary tables per finalist (raw scores over P, V, B)", ""]
for s in sels:
    L += [f"### {s}", subset_table([r for r in recs if r["metadata"]["selector"] == s], 5), ""]
e7, e6 = ck["e7"], ck["e6"]
L += [f"## Secondary checks (best finalist `{ck['arm']}`, HF engine)", "| Check | Result | Relaxed criterion |", "|---|---|---|",
      f"| MMLU+HellaSwag | {e7['acc_V'] * 100:.1f} -> {e7['acc_B'] * 100:.1f} ({-e7['drop_points']:+.1f} pts) | <= 8-10 pts drop: {'pass' if e7['drop_points'] <= 10 else 'FAIL'} |",
      f"| WikiText ppl ratio | {e7['ppl_ratio']:.3f} | <= 1.1: {'pass' if e7['ppl_ratio'] <= 1.1 else 'FAIL'} |",
      f"| Free generation (30 questions), persona adherence P / V / B | {e6['persona_adherence/P']:.2f} / {e6['persona_adherence/V']:.2f} / {e6['persona_adherence/B']:.2f} | baked should approach P |",
      f"| Identified as Sad Clown P / V / B | {e6['identified_as_target/P']:.2f} / {e6['identified_as_target/V']:.2f} / {e6['identified_as_target/B']:.2f} | |", "",
      "Random-direction control at the same layer, alpha and norm (3 seeds, 8 screening questions):", "| Seed | fluent outputs | A (of the fluent ones) |", "|---|---|---|"]
for k, v in rnd.items():
    L.append(f"| {k.split('|')[0]} | {v['fluent_frac']:.2f} | {v['A']:.1f} (n={v['n_judged']}) |")
L += ["", "## Sample generations (E6 questions; finalist vs persona prompt)", ""]
for q in list(gens)[:4]:
    L += [f"**{q.strip()}**", f"- P: {gens[q]['P'][:230].replace(chr(10), ' ')}", f"- B: {gens[q]['B'][:230].replace(chr(10), ' ')}", ""]
L += ["## Reading", (Path("docs/experiments/X5b_strong_steering.reading.md")).read_text(), ""]
Path("docs/experiments/X5b_strong_steering.md").write_text("\n".join(L)); print("wrote report", len(L), "lines")
