**Verdict: hypothesis rejected. Always-on clamping is worse than additive baking with the same neurons.**
- Clamp (pull selected neurons toward their persona-prompt mean at every position) gives test recovery 0.06 [-0.14, 0.26] for clown+sad and 0.04 for clown, vs additive 0.27 [-0.05, 0.54] / 0.29 on the same neurons. MCQ-only recovery is negative (-0.03 / -0.14).
- Clamp improves only the "No" bias on yes/no negatives (B 0.62 -> 0.80) and leaves MCQ unchanged (B 0.36 vs V 0.35, P 0.52).
- Mean pooling (all-token levels, needed for the clamp target) lowers additive recovery from 0.39 (last-token pooling, decomp_v1) to 0.27 on test, so this run is also a pooling ablation: last-token pooling is better for the baked edits.
- Tuning chose the largest additive strength (4.0) and clamp g=0.75; the capability cost is the highest of the batch (MMLU+HellaSwag 45.4 -> 38.8, -6.6 pts, ppl 1.025) for the additive arm that was re-checked.
- Free generation: B adherence 0.00 again (P 0.72), even with the engine applying edits at every generated token, so the missing persona is not due to the baked edit being "too static".
- Not tested: clamping the *residual stream* (not individual neurons), per-token (context-dependent) targets, or clamping to a higher-percentile level instead of the mean.
