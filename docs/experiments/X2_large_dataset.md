# X2_large_dataset: Larger dataset (30 positive + 30 negative items, 900 prompts)

*Generated 2026-11-22 - run `x2_large` - model Qwen3.5-0.8B - `uv run python scripts/experiment.py configs/experiments/X2_large_dataset.yaml`*

## Hypothesis
With 3x more items (30+30 instead of 10+10; 900 instead of 300 prompts; 12 items per test fold instead of 4) the axis-neuron selection is less noisy
and the held-out estimate far tighter. Expect equal or higher test recovery than decomp_v1 (MLP, 20 items) with narrower CIs; if recovery stays flat,
the limit is not data size. Reference: decomp_v1 multiplicative clown+sad test recovery 0.52 [0.36, 0.67], additive 0.39.

## Setup
- Dataset: 60 items, 900 prompts (version `2d1aa649`), 5 item-level folds; folds 0-2 tune, 3-4 test.
- Sites: mlp (mlp = input of `down_proj`, 3584/layer; attn = input of the attention output projection, 2048/layer; 24 layers)
- Modes: multiplicative, additive; pooling `last`; axes: clown, sad
- P (target) prompt: "You are a Sad Clown. You perform in the circus and make people laugh, but beneath the greasepaint you carry a deep, quiet sorrow. You speak in the first person, gently and wistfully, with a faint melancholy even in your jokes. Your feelings, habits and memories are those of a lonely, tender, heartbroken clown."
- V prompt: "You are a helpful assistant."; B = V prompt + intervention (HF engine).

## Tuned configuration (folds 0-2, ppl proxy <= 1.05)
| Unit | Mode | k | strength / scale | tune recovery | ppl proxy |
|---|---|---|---|---|---|
| clown@mlp | multiplicative | 1024 | 2.0 | +0.30 | 1.027 |
| sad@mlp | multiplicative | 1024 | 2.0 | +0.34 | 1.023 |
| clown+sad@mlp | multiplicative | - | 0.75 | +0.41 | 1.028 |
| clown@mlp | additive | 1024 | 1.0 | +0.49 | 1.034 |
| sad@mlp | additive | 256 | 1.0 | +0.26 | 1.017 |
| clown+sad@mlp | additive | - | 0.75 | +0.50 | 1.030 |

## Recovery (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)
| Mode | Arm | tune (0-2) | test (3-4) | all folds | MCQ-only recovery (all) | MCQ picks target P / V / B |
|---|---|---|---|---|---|---|
| multiplicative | clown+sad@mlp | +0.41 | +0.40 [+0.35, +0.45] | +0.40 [+0.37, +0.44] | +0.30 | 0.54 / 0.35 / 0.36 |
| multiplicative | clown@mlp | +0.30 | +0.28 [+0.22, +0.33] | +0.29 [+0.25, +0.32] | +0.24 | 0.54 / 0.35 / 0.34 |
| multiplicative | random[clown+sad@mlp] | -0.22 | +0.04 [-0.07, +0.13] | -0.12 [-0.20, -0.04] | -0.07 | 0.54 / 0.35 / 0.37 |
| multiplicative | sad@mlp | +0.34 | +0.33 [+0.26, +0.39] | +0.33 [+0.28, +0.38] | +0.22 | 0.54 / 0.35 / 0.35 |
| additive | clown+sad@mlp | +0.50 | +0.51 [+0.41, +0.59] | +0.51 [+0.44, +0.56] | +0.41 | 0.54 / 0.35 / 0.38 |
| additive | clown@mlp | +0.49 | +0.49 [+0.41, +0.56] | +0.49 [+0.44, +0.54] | +0.41 | 0.54 / 0.35 / 0.37 |
| additive | random[clown+sad@mlp] | +0.07 | -0.54 [-0.83, -0.30] | -0.17 [-0.31, -0.04] | -0.05 | 0.54 / 0.35 / 0.34 |
| additive | sad@mlp | +0.26 | +0.28 [+0.21, +0.34] | +0.27 [+0.22, +0.31] | +0.17 | 0.54 / 0.35 / 0.36 |

## Summary tables per arm (raw scores over P, V, B; each fold = its held-out prompts)

### multiplicative - clown@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.05 | 0.29 / 0.29 / 0.33 | 0.011 | 0.007 | +0.36 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.76 | 0.75 / 0.59 / 0.60 | 0.051 | 0.034 | +0.33 |
| MCQ | 300 | 0.54 / 0.35 / 0.34 | 0.34 / 0.30 / 0.28 | 0.054 | 0.041 | +0.24 |
| **All** | 900 | 0.51 / 0.36 / 0.38 | 0.46 / 0.40 / 0.41 | 0.039 | 0.027 | +0.29 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.35 | 0.46 / 0.38 / 0.39 | 0.047 | 0.035 | +0.25 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.42 | 0.47 / 0.41 / 0.42 | 0.034 | 0.023 | +0.34 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.41 | 0.47 / 0.40 / 0.41 | 0.037 | 0.025 | +0.32 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.34 | 0.44 / 0.40 / 0.40 | 0.037 | 0.026 | +0.31 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.40 | 0.48 / 0.40 / 0.41 | 0.038 | 0.029 | +0.25 |

### multiplicative - sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.02 | 0.29 / 0.29 / 0.25 | 0.011 | 0.010 | +0.12 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.84 | 0.75 / 0.59 / 0.68 | 0.051 | 0.025 | +0.50 |
| MCQ | 300 | 0.54 / 0.35 / 0.35 | 0.34 / 0.30 / 0.30 | 0.054 | 0.042 | +0.22 |
| **All** | 900 | 0.51 / 0.36 / 0.40 | 0.46 / 0.40 / 0.41 | 0.039 | 0.026 | +0.33 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.39 | 0.46 / 0.38 / 0.40 | 0.047 | 0.030 | +0.37 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.41 | 0.47 / 0.41 / 0.42 | 0.034 | 0.023 | +0.32 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.43 | 0.47 / 0.40 / 0.42 | 0.037 | 0.025 | +0.32 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.36 | 0.44 / 0.40 / 0.41 | 0.037 | 0.026 | +0.31 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.42 | 0.48 / 0.40 / 0.41 | 0.038 | 0.026 | +0.34 |

### multiplicative - clown+sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.03 | 0.29 / 0.29 / 0.29 | 0.011 | 0.007 | +0.41 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.83 | 0.75 / 0.59 / 0.65 | 0.051 | 0.024 | +0.52 |
| MCQ | 300 | 0.54 / 0.35 / 0.36 | 0.34 / 0.30 / 0.29 | 0.054 | 0.038 | +0.30 |
| **All** | 900 | 0.51 / 0.36 / 0.41 | 0.46 / 0.40 / 0.41 | 0.039 | 0.023 | +0.40 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.38 | 0.46 / 0.38 / 0.40 | 0.047 | 0.029 | +0.38 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.42 | 0.47 / 0.41 / 0.42 | 0.034 | 0.020 | +0.43 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.43 | 0.47 / 0.40 / 0.41 | 0.037 | 0.021 | +0.42 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.39 | 0.44 / 0.40 / 0.41 | 0.037 | 0.022 | +0.41 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.41 | 0.48 / 0.40 / 0.41 | 0.038 | 0.023 | +0.39 |

### additive - clown@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.00 | 0.29 / 0.29 / 0.25 | 0.011 | 0.009 | +0.20 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.89 | 0.75 / 0.59 / 0.70 | 0.051 | 0.018 | +0.64 |
| MCQ | 300 | 0.54 / 0.35 / 0.37 | 0.34 / 0.30 / 0.28 | 0.054 | 0.032 | +0.41 |
| **All** | 900 | 0.51 / 0.36 / 0.42 | 0.46 / 0.40 / 0.41 | 0.039 | 0.020 | +0.49 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.41 | 0.46 / 0.38 / 0.40 | 0.047 | 0.020 | +0.57 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.46 | 0.47 / 0.41 / 0.42 | 0.034 | 0.018 | +0.47 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.43 | 0.47 / 0.40 / 0.41 | 0.037 | 0.021 | +0.43 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.39 | 0.44 / 0.40 / 0.40 | 0.037 | 0.019 | +0.50 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.43 | 0.48 / 0.40 / 0.42 | 0.038 | 0.020 | +0.48 |

### additive - sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.01 | 0.29 / 0.29 / 0.25 | 0.011 | 0.010 | +0.08 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.81 | 0.75 / 0.59 / 0.66 | 0.051 | 0.029 | +0.42 |
| MCQ | 300 | 0.54 / 0.35 / 0.36 | 0.34 / 0.30 / 0.31 | 0.054 | 0.045 | +0.17 |
| **All** | 900 | 0.51 / 0.36 / 0.39 | 0.46 / 0.40 / 0.41 | 0.039 | 0.028 | +0.27 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.36 | 0.46 / 0.38 / 0.39 | 0.047 | 0.033 | +0.30 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.41 | 0.47 / 0.41 / 0.42 | 0.034 | 0.026 | +0.25 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.43 | 0.47 / 0.40 / 0.41 | 0.037 | 0.028 | +0.23 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.35 | 0.44 / 0.40 / 0.40 | 0.037 | 0.027 | +0.27 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.42 | 0.48 / 0.40 / 0.41 | 0.038 | 0.028 | +0.28 |

### additive - clown+sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.00 | 0.29 / 0.29 / 0.23 | 0.011 | 0.010 | +0.10 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.92 | 0.75 / 0.59 / 0.72 | 0.051 | 0.015 | +0.70 |
| MCQ | 300 | 0.54 / 0.35 / 0.38 | 0.34 / 0.30 / 0.29 | 0.054 | 0.032 | +0.41 |
| **All** | 900 | 0.51 / 0.36 / 0.43 | 0.46 / 0.40 / 0.41 | 0.039 | 0.019 | +0.51 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.42 | 0.46 / 0.38 / 0.40 | 0.047 | 0.020 | +0.57 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.47 | 0.47 / 0.41 / 0.42 | 0.034 | 0.018 | +0.48 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.46 | 0.47 / 0.40 / 0.41 | 0.037 | 0.021 | +0.43 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.38 | 0.44 / 0.40 / 0.40 | 0.037 | 0.018 | +0.51 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.43 | 0.48 / 0.40 / 0.42 | 0.038 | 0.019 | +0.51 |

## Secondary checks (arm `clown+sad@mlp`, additive, scale 0.75, 1278 neurons, HF engine)
| Check | Result | Relaxed criterion |
|---|---|---|
| MMLU+HellaSwag | 45.4 -> 44.4 (-1.0 pts) | <= 8-10 pts drop: pass |
| WikiText ppl ratio | 1.026 | <= 1.1: pass |
| Free generation, persona adherence P / V / B | 0.72 / 0.00 / 0.00 | baked should approach P |
| Identified as Sad Clown P / V / B | 0.77 / 0.00 / 0.00 | |

## Reading
**Verdict: more data tightens the estimate and improves the additive arm; it does not change the picture.**
- 12 items per test fold instead of 4: CIs shrink from about +-0.25 to +-0.05/0.09. Additive clown+sad test recovery 0.51 [0.41, 0.59] (was 0.39 [0.08, 0.64]); multiplicative 0.40 [0.35, 0.45] (was 0.40-0.52).
- Combination: multiplicative clown+sad (0.40) beats each axis (0.28 / 0.33); additive clown+sad (0.51) ~ clown alone (0.49), so the sad axis adds nothing in additive mode.
- MCQ is still the weak spot: MCQ-only recovery 0.30 (mult) / 0.41 (add) while the top-1 pick barely moves (P 0.54, V 0.35, B 0.36-0.38). Yes/no positives: P never says "Yes" (0.00), B stays 0.00; yes/no negatives: B moves from V 0.65 to 0.92 (additive), the same "No" shift seen before.
- Random control: additive -0.54 [-0.83, -0.30] (clearly worse than V), multiplicative +0.04: not "approx 0" for additive.
- Capability (additive best arm): MMLU+HellaSwag 45.4 -> 44.4 (-1.0), ppl ratio 1.026 - within even the strict 2-point criterion at this strength.
- Free generation: adherence P 0.72, V 0.00, B 0.00. Persona is not expressed.
- Takeaway: data size was not the main limit for answer-distribution recovery (it plateaus around 0.4-0.5), and recovery still hides the lack of a top-1 persona choice.

