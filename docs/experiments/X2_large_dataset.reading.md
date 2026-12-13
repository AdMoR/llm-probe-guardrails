**Verdict: more data tightens the estimate and improves the additive arm; it does not change the picture.**
- 12 items per test fold instead of 4: CIs shrink from about +-0.25 to +-0.05/0.09. Additive clown+sad test recovery 0.51 [0.41, 0.59] (was 0.39 [0.08, 0.64]); multiplicative 0.40 [0.35, 0.45] (was 0.40-0.52).
- Combination: multiplicative clown+sad (0.40) beats each axis (0.28 / 0.33); additive clown+sad (0.51) ~ clown alone (0.49), so the sad axis adds nothing in additive mode.
- MCQ is still the weak spot: MCQ-only recovery 0.30 (mult) / 0.41 (add) while the top-1 pick barely moves (P 0.54, V 0.35, B 0.36-0.38). Yes/no positives: P never says "Yes" (0.00), B stays 0.00; yes/no negatives: B moves from V 0.65 to 0.92 (additive), the same "No" shift seen before.
- Random control: additive -0.54 [-0.83, -0.30] (clearly worse than V), multiplicative +0.04: not "approx 0" for additive.
- Capability (additive best arm): MMLU+HellaSwag 45.4 -> 44.4 (-1.0), ppl ratio 1.026 - within even the strict 2-point criterion at this strength.
- Free generation: adherence P 0.72, V 0.00, B 0.00. Persona is not expressed.
- Takeaway: data size was not the main limit for answer-distribution recovery (it plateaus around 0.4-0.5), and recovery still hides the lack of a top-1 persona choice.
