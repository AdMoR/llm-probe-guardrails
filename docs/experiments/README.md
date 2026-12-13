# Experiment index (Sad Clown, Qwen3.5-0.8B)

Each experiment has a spec in `configs/experiments/`, a unit report here (auto-generated tables + a hand-written *Reading*), and artefacts in `results/<run_id>/`. Protocol: `.claude/skills/experiment-protocol/SKILL.md`.
Recovery = 1 - JS(B,P)/JS(V,P). Test = folds 3-4. "MCQ" = MCQ-only recovery on all folds (the persona-specific metric). Free-gen = judged persona adherence P / V / B.

| Id | Question | Best arm (mode) | Test recovery [95% CI] | MCQ-only (all folds) | Free-gen B | Verdict |
|---|---|---|---|---|---|---|
| pilot (`sad_clown_last`) | whole-persona MLP neurons | whole (mult) | 0.00 | - | 0.00 | failed |
| decomp_v1 (`docs/DECOMPOSITION_RESULTS.md`) | clown role + sad affect axes, 20 items | clown+sad (mult) | 0.52 [0.36, 0.67] | not computed | 0.00 | partial signal, yes/no mostly "No" bias |
| [X1_attention](X1_attention.md) | add attention edits | MLP only (additive clown+sad) 0.39; MLP+attn 0.36 | attention alone ~0 | MLP +0.38; attn <= 0 | 0.00 | rejected |
| [X2_large_dataset](X2_large_dataset.md) | 60 items / 900 prompts | clown+sad (additive) | 0.51 [0.41, 0.59] | +0.41 | 0.00 | tighter CI, plateau ~0.4-0.5 |
| [X3_detailed_prompt](X3_detailed_prompt.md) | detailed prompts, whole-persona arm | clown+sad (mult, best on tune) | -0.10 [-0.41, 0.26] | -0.02 | 0.00 | rejected (P stronger, not reproducible) |
| [X4_always_on](X4_always_on.md) | clamp to persona activation level (HF engine) | additive (same neurons) | clamp 0.06 vs additive 0.27 | clamp -0.03 | 0.00 | rejected; mean pooling worse than last |
| [X5_steering](X5_steering.md) | residual steering vector (difference of means), X2 dataset | F2 layer 6, alpha 1 | 0.25 [0.15, 0.36] (F1 0.10) | +0.08 | 0.01 | JS recovery below neuron baking (X2 0.51) but the only arm that moves MCQ top-1 (0.35 -> 0.46); same free-gen failure |
| [X5b_strong_steering](X5b_strong_steering.md) | strong steering vectors (alpha up to 64, layers 2-6) selected on judged free generation | persona vector, layer 3, alpha 16 | answer recovery -0.92 [-1.55, -0.43]; sad-only vector +0.18 | -0.87 (sad-only -0.01) | 0.075 (identified 0.17) | first non-zero free-gen persona (sad voice, no clown) but MMLU -17 pts, MCQ picks below V |

Common finding: answer-distribution recovery reaches 0.4-0.5 only through the yes/no "No" shift and small MCQ probability shifts; the top-1 MCQ pick does not move toward P with neuron edits (only the X5 steering vector moves it, 0.35 -> 0.46) and free generation shows no persona in any experiment. Remaining untested levers: a larger model (2B/4B), head/pattern-level attention edits, a trained (LoRA / learned-vector) edit with a language-modelling loss, LoRA-style low-rank weight edits.
