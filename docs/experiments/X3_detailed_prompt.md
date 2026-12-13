# X3_detailed_prompt: Detailed Sad Clown (and axis) system prompts, including a whole-persona arm

*Generated 2026-11-22 - run `x3_detailed` - model Qwen3.5-0.8B - `uv run python scripts/experiment.py configs/experiments/X3_detailed_prompt.yaml`*

## Hypothesis
A clearer, behaviour-by-behaviour persona prompt makes P differ more from V (larger JS(V,P), more decisive answers on yes/no and MCQ) and gives a cleaner,
more reproducible activation contrast, so neurons selected from it (axis prompts and whole-persona prompt vs 6 similar personas) should recover more.
Caveat: the detailed prompt states that the clown recognises sorrowful-clown descriptions and rejects joyful ones, which partly leaks the answer
format; P's behaviour is the target by construction, so this tests reproducibility of the prompt's effect, not task difficulty.

## Setup
- Dataset: 20 items, 300 prompts (version `18ca1dee`), 5 item-level folds; folds 0-2 tune, 3-4 test.
- Sites: mlp (mlp = input of `down_proj`, 3584/layer; attn = input of the attention output projection, 2048/layer; 24 layers)
- Modes: multiplicative, additive; pooling `last`; axes: clown, sad, whole
- P (target) prompt: "You are a Sad Clown, a circus clown who performs to make people laugh while carrying a deep, quiet loneliness. Who you are: the painted smile, the red nose, the huge shoes and the squirting flower are your mask, and the painted tear is the only honest part of your face. What you do: you paint your smile wider each night to hide that you have forgotten how to smile, you honk your nose so the childr..."
- V prompt: "You are a helpful assistant."; B = V prompt + intervention (HF engine).

## Tuned configuration (folds 0-2, ppl proxy <= 1.05)
| Unit | Mode | k | strength / scale | tune recovery | ppl proxy |
|---|---|---|---|---|---|
| clown@mlp | multiplicative | 64 | 5.0 | +0.19 | 1.020 |
| sad@mlp | multiplicative | 256 | 3.0 | +0.15 | 1.011 |
| whole@mlp | multiplicative | 4096 | 1.5 | +0.01 | 1.017 |
| clown+sad@mlp | multiplicative | - | 1.0 | +0.27 | 1.032 |
| clown@mlp | additive | 1024 | 1.0 | +0.20 | 1.028 |
| sad@mlp | additive | 256 | 4.0 | +0.08 | 1.044 |
| whole@mlp | additive | 1024 | 1.0 | +0.12 | 1.018 |
| clown+sad@mlp | additive | - | 0.75 | +0.18 | 1.029 |

## Recovery (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)
| Mode | Arm | tune (0-2) | test (3-4) | all folds | MCQ-only recovery (all) | MCQ picks target P / V / B |
|---|---|---|---|---|---|---|
| multiplicative | clown+sad@mlp | +0.27 | -0.10 [-0.41, +0.26] | +0.18 [-0.01, +0.41] | -0.02 | 0.77 / 0.35 / 0.31 |
| multiplicative | clown@mlp | +0.19 | -0.04 [-0.23, +0.16] | +0.13 [+0.03, +0.26] | +0.01 | 0.77 / 0.35 / 0.32 |
| multiplicative | random[clown+sad@mlp] | +0.01 | -0.11 [-0.16, -0.07] | -0.02 [-0.16, +0.10] | -0.02 | 0.77 / 0.35 / 0.36 |
| multiplicative | sad@mlp | +0.15 | -0.03 [-0.25, +0.25] | +0.10 [-0.02, +0.26] | -0.07 | 0.77 / 0.35 / 0.35 |
| multiplicative | whole@mlp | +0.01 | +0.10 [-0.11, +0.18] | +0.03 [-0.06, +0.10] | +0.07 | 0.77 / 0.35 / 0.37 |
| additive | clown+sad@mlp | +0.18 | +0.01 [-0.29, +0.37] | +0.14 [+0.01, +0.28] | +0.06 | 0.77 / 0.35 / 0.31 |
| additive | clown@mlp | +0.20 | -0.02 [-0.37, +0.39] | +0.15 [+0.02, +0.30] | +0.09 | 0.77 / 0.35 / 0.33 |
| additive | random[clown+sad@mlp] | +0.06 | -0.29 [-0.97, -0.04] | -0.02 [-0.27, +0.22] | -0.01 | 0.77 / 0.35 / 0.37 |
| additive | sad@mlp | +0.08 | +0.03 [-0.14, +0.16] | +0.06 [-0.03, +0.14] | +0.03 | 0.77 / 0.35 / 0.35 |
| additive | whole@mlp | +0.12 | +0.01 [-0.08, +0.08] | +0.09 [+0.03, +0.16] | +0.05 | 0.77 / 0.35 / 0.34 |

## Summary tables per arm (raw scores over P, V, B; each fold = its held-out prompts)

### multiplicative - clown@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.42 / 0.06 / 0.02 | 0.46 / 0.30 / 0.26 | 0.066 | 0.069 | -0.06 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.80 | 0.84 / 0.58 / 0.65 | 0.111 | 0.070 | +0.37 |
| MCQ | 100 | 0.77 / 0.35 / 0.32 | 0.52 / 0.29 / 0.28 | 0.110 | 0.109 | +0.01 |
| **All** | 300 | 0.73 / 0.34 / 0.38 | 0.61 / 0.39 / 0.40 | 0.096 | 0.083 | +0.13 |
| Fold 0 | 60 | 0.57 / 0.27 / 0.30 | 0.51 / 0.37 / 0.37 | 0.057 | 0.050 | +0.13 |
| Fold 1 | 60 | 0.77 / 0.25 / 0.32 | 0.62 / 0.34 / 0.38 | 0.130 | 0.100 | +0.23 |
| Fold 2 | 60 | 0.85 / 0.17 / 0.33 | 0.70 / 0.31 / 0.35 | 0.174 | 0.143 | +0.18 |
| Fold 3 (test) | 60 | 0.77 / 0.58 / 0.57 | 0.64 / 0.51 / 0.49 | 0.055 | 0.061 | -0.12 |
| Fold 4 (test) | 60 | 0.70 / 0.45 / 0.38 | 0.55 / 0.42 / 0.41 | 0.062 | 0.060 | +0.03 |

### multiplicative - sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.42 / 0.06 / 0.01 | 0.46 / 0.30 / 0.26 | 0.066 | 0.077 | -0.17 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.85 | 0.84 / 0.58 / 0.68 | 0.111 | 0.063 | +0.43 |
| MCQ | 100 | 0.77 / 0.35 / 0.35 | 0.52 / 0.29 / 0.30 | 0.110 | 0.118 | -0.07 |
| **All** | 300 | 0.73 / 0.34 / 0.40 | 0.61 / 0.39 / 0.41 | 0.096 | 0.086 | +0.10 |
| Fold 0 | 60 | 0.57 / 0.27 / 0.30 | 0.51 / 0.37 / 0.38 | 0.057 | 0.051 | +0.11 |
| Fold 1 | 60 | 0.77 / 0.25 / 0.35 | 0.62 / 0.34 / 0.37 | 0.130 | 0.112 | +0.14 |
| Fold 2 | 60 | 0.85 / 0.17 / 0.33 | 0.70 / 0.31 / 0.35 | 0.174 | 0.146 | +0.16 |
| Fold 3 (test) | 60 | 0.77 / 0.58 / 0.55 | 0.64 / 0.51 / 0.50 | 0.055 | 0.066 | -0.20 |
| Fold 4 (test) | 60 | 0.70 / 0.45 / 0.48 | 0.55 / 0.42 / 0.45 | 0.062 | 0.055 | +0.12 |

### multiplicative - whole@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.42 / 0.06 / 0.07 | 0.46 / 0.30 / 0.33 | 0.066 | 0.058 | +0.12 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.63 | 0.84 / 0.58 / 0.57 | 0.111 | 0.117 | -0.06 |
| MCQ | 100 | 0.77 / 0.35 / 0.37 | 0.52 / 0.29 / 0.31 | 0.110 | 0.103 | +0.07 |
| **All** | 300 | 0.73 / 0.34 / 0.36 | 0.61 / 0.39 / 0.40 | 0.096 | 0.093 | +0.03 |
| Fold 0 | 60 | 0.57 / 0.27 / 0.32 | 0.51 / 0.37 / 0.38 | 0.057 | 0.052 | +0.10 |
| Fold 1 | 60 | 0.77 / 0.25 / 0.27 | 0.62 / 0.34 / 0.36 | 0.130 | 0.122 | +0.06 |
| Fold 2 | 60 | 0.85 / 0.17 / 0.15 | 0.70 / 0.31 / 0.30 | 0.174 | 0.186 | -0.07 |
| Fold 3 (test) | 60 | 0.77 / 0.58 / 0.57 | 0.64 / 0.51 / 0.52 | 0.055 | 0.048 | +0.12 |
| Fold 4 (test) | 60 | 0.70 / 0.45 / 0.48 | 0.55 / 0.42 / 0.45 | 0.062 | 0.056 | +0.09 |

### multiplicative - clown+sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.42 / 0.06 / 0.00 | 0.46 / 0.30 / 0.25 | 0.066 | 0.080 | -0.23 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.90 | 0.84 / 0.58 / 0.72 | 0.111 | 0.042 | +0.62 |
| MCQ | 100 | 0.77 / 0.35 / 0.31 | 0.52 / 0.29 / 0.28 | 0.110 | 0.112 | -0.02 |
| **All** | 300 | 0.73 / 0.34 / 0.40 | 0.61 / 0.39 / 0.41 | 0.096 | 0.078 | +0.18 |
| Fold 0 | 60 | 0.57 / 0.27 / 0.30 | 0.51 / 0.37 / 0.38 | 0.057 | 0.045 | +0.22 |
| Fold 1 | 60 | 0.77 / 0.25 / 0.38 | 0.62 / 0.34 / 0.40 | 0.130 | 0.090 | +0.31 |
| Fold 2 | 60 | 0.85 / 0.17 / 0.37 | 0.70 / 0.31 / 0.38 | 0.174 | 0.129 | +0.26 |
| Fold 3 (test) | 60 | 0.77 / 0.58 / 0.53 | 0.64 / 0.51 / 0.48 | 0.055 | 0.073 | -0.33 |
| Fold 4 (test) | 60 | 0.70 / 0.45 / 0.43 | 0.55 / 0.42 / 0.43 | 0.062 | 0.056 | +0.10 |

### additive - clown@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.42 / 0.06 / 0.01 | 0.46 / 0.30 / 0.25 | 0.066 | 0.078 | -0.19 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.82 | 0.84 / 0.58 / 0.68 | 0.111 | 0.065 | +0.41 |
| MCQ | 100 | 0.77 / 0.35 / 0.33 | 0.52 / 0.29 / 0.28 | 0.110 | 0.101 | +0.09 |
| **All** | 300 | 0.73 / 0.34 / 0.39 | 0.61 / 0.39 / 0.40 | 0.096 | 0.081 | +0.15 |
| Fold 0 | 60 | 0.57 / 0.27 / 0.37 | 0.51 / 0.37 / 0.40 | 0.057 | 0.043 | +0.25 |
| Fold 1 | 60 | 0.77 / 0.25 / 0.30 | 0.62 / 0.34 / 0.37 | 0.130 | 0.098 | +0.24 |
| Fold 2 | 60 | 0.85 / 0.17 / 0.30 | 0.70 / 0.31 / 0.34 | 0.174 | 0.147 | +0.16 |
| Fold 3 (test) | 60 | 0.77 / 0.58 / 0.50 | 0.64 / 0.51 / 0.47 | 0.055 | 0.069 | -0.26 |
| Fold 4 (test) | 60 | 0.70 / 0.45 / 0.47 | 0.55 / 0.42 / 0.43 | 0.062 | 0.050 | +0.19 |

### additive - sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.42 / 0.06 / 0.03 | 0.46 / 0.30 / 0.31 | 0.066 | 0.061 | +0.07 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.64 | 0.84 / 0.58 / 0.58 | 0.111 | 0.101 | +0.09 |
| MCQ | 100 | 0.77 / 0.35 / 0.35 | 0.52 / 0.29 / 0.27 | 0.110 | 0.107 | +0.03 |
| **All** | 300 | 0.73 / 0.34 / 0.34 | 0.61 / 0.39 / 0.39 | 0.096 | 0.089 | +0.06 |
| Fold 0 | 60 | 0.57 / 0.27 / 0.27 | 0.51 / 0.37 / 0.37 | 0.057 | 0.052 | +0.10 |
| Fold 1 | 60 | 0.77 / 0.25 / 0.22 | 0.62 / 0.34 / 0.34 | 0.130 | 0.126 | +0.04 |
| Fold 2 | 60 | 0.85 / 0.17 / 0.18 | 0.70 / 0.31 / 0.32 | 0.174 | 0.157 | +0.10 |
| Fold 3 (test) | 60 | 0.77 / 0.58 / 0.57 | 0.64 / 0.51 / 0.48 | 0.055 | 0.060 | -0.10 |
| Fold 4 (test) | 60 | 0.70 / 0.45 / 0.47 | 0.55 / 0.42 / 0.43 | 0.062 | 0.053 | +0.14 |

### additive - whole@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.42 / 0.06 / 0.05 | 0.46 / 0.30 / 0.33 | 0.066 | 0.059 | +0.10 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.73 | 0.84 / 0.58 / 0.59 | 0.111 | 0.097 | +0.13 |
| MCQ | 100 | 0.77 / 0.35 / 0.34 | 0.52 / 0.29 / 0.28 | 0.110 | 0.104 | +0.05 |
| **All** | 300 | 0.73 / 0.34 / 0.37 | 0.61 / 0.39 / 0.40 | 0.096 | 0.087 | +0.09 |
| Fold 0 | 60 | 0.57 / 0.27 / 0.32 | 0.51 / 0.37 / 0.39 | 0.057 | 0.054 | +0.06 |
| Fold 1 | 60 | 0.77 / 0.25 / 0.27 | 0.62 / 0.34 / 0.36 | 0.130 | 0.115 | +0.12 |
| Fold 2 | 60 | 0.85 / 0.17 / 0.27 | 0.70 / 0.31 / 0.34 | 0.174 | 0.150 | +0.14 |
| Fold 3 (test) | 60 | 0.77 / 0.58 / 0.57 | 0.64 / 0.51 / 0.50 | 0.055 | 0.057 | -0.05 |
| Fold 4 (test) | 60 | 0.70 / 0.45 / 0.45 | 0.55 / 0.42 / 0.42 | 0.062 | 0.058 | +0.07 |

### additive - clown+sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.42 / 0.06 / 0.01 | 0.46 / 0.30 / 0.24 | 0.066 | 0.077 | -0.17 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.83 | 0.84 / 0.58 / 0.66 | 0.111 | 0.068 | +0.39 |
| MCQ | 100 | 0.77 / 0.35 / 0.31 | 0.52 / 0.29 / 0.27 | 0.110 | 0.104 | +0.06 |
| **All** | 300 | 0.73 / 0.34 / 0.38 | 0.61 / 0.39 / 0.39 | 0.096 | 0.083 | +0.14 |
| Fold 0 | 60 | 0.57 / 0.27 / 0.33 | 0.51 / 0.37 / 0.39 | 0.057 | 0.045 | +0.22 |
| Fold 1 | 60 | 0.77 / 0.25 / 0.22 | 0.62 / 0.34 / 0.35 | 0.130 | 0.108 | +0.17 |
| Fold 2 | 60 | 0.85 / 0.17 / 0.37 | 0.70 / 0.31 / 0.33 | 0.174 | 0.145 | +0.17 |
| Fold 3 (test) | 60 | 0.77 / 0.58 / 0.52 | 0.64 / 0.51 / 0.47 | 0.055 | 0.067 | -0.23 |
| Fold 4 (test) | 60 | 0.70 / 0.45 / 0.48 | 0.55 / 0.42 / 0.42 | 0.062 | 0.048 | +0.22 |

## Secondary checks (arm `clown+sad@mlp`, multiplicative, scale 1.0, 320 neurons, HF engine)
| Check | Result | Relaxed criterion |
|---|---|---|
| MMLU+HellaSwag | 45.4 -> 42.6 (-2.8 pts) | <= 8-10 pts drop: pass |
| WikiText ppl ratio | 1.025 | <= 1.1: pass |
| Free generation, persona adherence P / V / B | 0.92 / 0.00 / 0.00 | baked should approach P |
| Identified as Sad Clown P / V / B | 0.90 / 0.00 / 0.00 | |

## Reading
**Verdict: hypothesis rejected. A clearer prompt makes P stronger but harder to reproduce with neurons.**
- P changes a lot: MCQ target picks 0.77 (was 0.52), yes/no positives 0.42 (was 0.00), JS(V,P) about 2x larger. So the prompt is "finer".
- Neurons selected from it do not transfer: test recovery -0.10 [-0.41, +0.26] (mult clown+sad, the best arm on tune folds), +0.01 (additive clown+sad), whole-persona arm +0.10 / +0.01. Tune-fold recovery (0.1-0.3 for axes, 0.01-0.12 for whole), where k and strength were picked as the best of 16 configs, is far above test: the choices do not carry over to folds 3-4. MCQ-only recovery about 0.
- B actively *loses* on yes/no positives (multiplicative: B picks target 0.00 where P is 0.42; recovery -0.23): the baked model keeps the "No" bias that the detailed prompt removes.
- Whole-persona neurons (vs 6 similar personas) are no better than the axis decomposition (0.03-0.09 recovery on all folds), confirming the pilot's failure was not about the decomposition.
- Selected configs are unstable (clown multiplicative k=64 alpha=5, whole k=4096 alpha=1.5), another sign of noise fitting. Caveat: the detailed prompt states how the clown reacts to sorrowful/joyful descriptions, partially encoding the yes/no behaviour in P; it is a stronger P by construction, not just a clearer one.
- Free generation (best-tune arm = multiplicative clown+sad, 320 neurons): adherence P 0.92, V 0.00, B 0.00. Capability: MMLU+HellaSwag 45.4 -> 42.6 (-2.8), ppl 1.025.

