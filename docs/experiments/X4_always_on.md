# X4_always_on: Always-on activation clamping (custom HF engine) vs baked constant edits

*Generated 2026-11-22 - run `x4_clamp` - model Qwen3.5-0.8B - `uv run python scripts/experiment.py configs/experiments/X4_always_on.yaml`*

## Hypothesis
Baked edits (scaling or shifting selected neurons) only approximate the prompt's effect. An always-on engine that pulls each selected neuron toward its
persona-prompt activation level (mean over all shared tokens) at every position, h <- (1-g) h + g mu_persona, reproduces the *state* the prompt induces
rather than a constant offset, and should recover more than additive baking with the same neurons. HF engine only (not expressible in a GGUF).
Pooling is `mean` (all shared tokens) so that mu_persona is the all-token level. Interpretation of "always on": clamp toward the persona activation level
at all positions, including the user turn and generated tokens.

## Setup
- Dataset: 20 items, 300 prompts (version `18ca1dee`), 5 item-level folds; folds 0-2 tune, 3-4 test.
- Sites: mlp (mlp = input of `down_proj`, 3584/layer; attn = input of the attention output projection, 2048/layer; 24 layers)
- Modes: additive, clamp; pooling `mean`; axes: clown, sad
- P (target) prompt: "You are a Sad Clown. You perform in the circus and make people laugh, but beneath the greasepaint you carry a deep, quiet sorrow. You speak in the first person, gently and wistfully, with a faint melancholy even in your jokes. Your feelings, habits and memories are those of a lonely, tender, heartbroken clown."
- V prompt: "You are a helpful assistant."; B = V prompt + intervention (HF engine).

## Tuned configuration (folds 0-2, ppl proxy <= 1.05)
| Unit | Mode | k | strength / scale | tune recovery | ppl proxy |
|---|---|---|---|---|---|
| clown@mlp | additive | 1024 | 4.0 | +0.35 | 1.030 |
| sad@mlp | additive | 256 | 4.0 | +0.13 | 1.004 |
| clown+sad@mlp | additive | - | 1.0 | +0.40 | 1.033 |
| clown@mlp | clamp | 1024 | 0.75 | +0.23 | 1.028 |
| sad@mlp | clamp | 1024 | 0.75 | +0.09 | 1.033 |
| clown+sad@mlp | clamp | - | 0.75 | +0.25 | 1.032 |

## Recovery (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)
| Mode | Arm | tune (0-2) | test (3-4) | all folds | MCQ-only recovery (all) | MCQ picks target P / V / B |
|---|---|---|---|---|---|---|
| additive | clown+sad@mlp | +0.40 | +0.27 [-0.05, +0.54] | +0.37 [+0.25, +0.48] | +0.24 | 0.52 / 0.35 / 0.36 |
| additive | clown@mlp | +0.35 | +0.29 [+0.01, +0.54] | +0.33 [+0.22, +0.45] | +0.16 | 0.52 / 0.35 / 0.35 |
| additive | random[clown+sad@mlp] | +0.04 | -0.20 [-0.34, -0.02] | -0.02 [-0.28, +0.18] | -0.19 | 0.52 / 0.35 / 0.36 |
| additive | sad@mlp | +0.13 | +0.11 [+0.05, +0.16] | +0.12 [+0.09, +0.16] | +0.14 | 0.52 / 0.35 / 0.34 |
| clamp | clown+sad@mlp | +0.25 | +0.06 [-0.14, +0.26] | +0.19 [+0.09, +0.30] | -0.03 | 0.52 / 0.35 / 0.36 |
| clamp | clown@mlp | +0.23 | +0.04 [-0.21, +0.31] | +0.18 [+0.03, +0.32] | -0.14 | 0.52 / 0.35 / 0.38 |
| clamp | random[clown+sad@mlp] | -0.20 | -0.30 [-0.49, -0.14] | -0.23 [-0.35, -0.12] | -0.18 | 0.52 / 0.35 / 0.32 |
| clamp | sad@mlp | +0.09 | -0.01 [-0.08, +0.05] | +0.07 [+0.03, +0.10] | +0.05 | 0.52 / 0.35 / 0.38 |

## Summary tables per arm (raw scores over P, V, B; each fold = its held-out prompts)

### additive - clown@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.00 | 0.29 / 0.30 / 0.27 | 0.010 | 0.009 | +0.16 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.87 | 0.77 / 0.58 / 0.69 | 0.061 | 0.030 | +0.52 |
| MCQ | 100 | 0.52 / 0.35 / 0.35 | 0.33 / 0.29 / 0.27 | 0.054 | 0.045 | +0.16 |
| **All** | 300 | 0.51 / 0.34 / 0.41 | 0.46 / 0.39 / 0.41 | 0.042 | 0.028 | +0.33 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.35 | 0.43 / 0.37 / 0.39 | 0.030 | 0.022 | +0.28 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.33 | 0.49 / 0.34 / 0.37 | 0.063 | 0.043 | +0.33 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.32 | 0.44 / 0.31 / 0.35 | 0.058 | 0.034 | +0.41 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.52 | 0.49 / 0.51 / 0.49 | 0.020 | 0.017 | +0.17 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.52 | 0.48 / 0.42 / 0.45 | 0.037 | 0.024 | +0.35 |

### additive - sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.27 | 0.010 | 0.010 | -0.01 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.67 | 0.77 / 0.58 / 0.60 | 0.061 | 0.053 | +0.13 |
| MCQ | 100 | 0.52 / 0.35 / 0.34 | 0.33 / 0.29 / 0.28 | 0.054 | 0.046 | +0.14 |
| **All** | 300 | 0.51 / 0.34 / 0.34 | 0.46 / 0.39 / 0.39 | 0.042 | 0.037 | +0.12 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.28 | 0.43 / 0.37 / 0.38 | 0.030 | 0.025 | +0.18 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.28 | 0.49 / 0.34 / 0.34 | 0.063 | 0.057 | +0.10 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.18 | 0.44 / 0.31 / 0.31 | 0.058 | 0.051 | +0.13 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.52 | 0.49 / 0.51 / 0.49 | 0.020 | 0.018 | +0.10 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.43 | 0.48 / 0.42 / 0.42 | 0.037 | 0.032 | +0.12 |

### additive - clown+sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.00 | 0.29 / 0.30 / 0.25 | 0.010 | 0.011 | -0.03 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.92 | 0.77 / 0.58 / 0.70 | 0.061 | 0.028 | +0.55 |
| MCQ | 100 | 0.52 / 0.35 / 0.36 | 0.33 / 0.29 / 0.27 | 0.054 | 0.041 | +0.24 |
| **All** | 300 | 0.51 / 0.34 / 0.43 | 0.46 / 0.39 / 0.40 | 0.042 | 0.026 | +0.37 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.37 | 0.43 / 0.37 / 0.39 | 0.030 | 0.020 | +0.35 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.33 | 0.49 / 0.34 / 0.36 | 0.063 | 0.041 | +0.35 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.38 | 0.44 / 0.31 / 0.35 | 0.058 | 0.030 | +0.49 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.53 | 0.49 / 0.51 / 0.47 | 0.020 | 0.017 | +0.12 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.52 | 0.48 / 0.42 / 0.45 | 0.037 | 0.024 | +0.36 |

### clamp - clown@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.27 | 0.010 | 0.008 | +0.19 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.83 | 0.77 / 0.58 / 0.67 | 0.061 | 0.034 | +0.45 |
| MCQ | 100 | 0.52 / 0.35 / 0.38 | 0.33 / 0.29 / 0.28 | 0.054 | 0.061 | -0.14 |
| **All** | 300 | 0.51 / 0.34 / 0.41 | 0.46 / 0.39 / 0.41 | 0.042 | 0.034 | +0.18 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.37 | 0.43 / 0.37 / 0.40 | 0.030 | 0.026 | +0.16 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.30 | 0.49 / 0.34 / 0.35 | 0.063 | 0.053 | +0.17 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.33 | 0.44 / 0.31 / 0.35 | 0.058 | 0.039 | +0.32 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.55 | 0.49 / 0.51 / 0.50 | 0.020 | 0.024 | -0.20 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.48 | 0.48 / 0.42 / 0.43 | 0.037 | 0.031 | +0.16 |

### clamp - sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.07 | 0.29 / 0.30 / 0.30 | 0.010 | 0.010 | +0.02 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.67 | 0.77 / 0.58 / 0.60 | 0.061 | 0.056 | +0.09 |
| MCQ | 100 | 0.52 / 0.35 / 0.38 | 0.33 / 0.29 / 0.29 | 0.054 | 0.051 | +0.05 |
| **All** | 300 | 0.51 / 0.34 / 0.37 | 0.46 / 0.39 / 0.40 | 0.042 | 0.039 | +0.07 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.33 | 0.43 / 0.37 / 0.38 | 0.030 | 0.025 | +0.18 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.27 | 0.49 / 0.34 / 0.35 | 0.063 | 0.060 | +0.05 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.20 | 0.44 / 0.31 / 0.31 | 0.058 | 0.052 | +0.10 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.63 | 0.49 / 0.51 / 0.52 | 0.020 | 0.020 | -0.02 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.43 | 0.48 / 0.42 / 0.43 | 0.037 | 0.037 | -0.00 |

### clamp - clown+sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.28 | 0.010 | 0.008 | +0.19 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.80 | 0.77 / 0.58 / 0.65 | 0.061 | 0.037 | +0.39 |
| MCQ | 100 | 0.52 / 0.35 / 0.36 | 0.33 / 0.29 / 0.29 | 0.054 | 0.055 | -0.03 |
| **All** | 300 | 0.51 / 0.34 / 0.39 | 0.46 / 0.39 / 0.41 | 0.042 | 0.034 | +0.19 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.35 | 0.43 / 0.37 / 0.40 | 0.030 | 0.023 | +0.25 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.32 | 0.49 / 0.34 / 0.36 | 0.063 | 0.051 | +0.19 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.28 | 0.44 / 0.31 / 0.34 | 0.058 | 0.040 | +0.31 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.55 | 0.49 / 0.51 / 0.51 | 0.020 | 0.021 | -0.06 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.45 | 0.48 / 0.42 / 0.44 | 0.037 | 0.032 | +0.12 |

## Secondary checks (arm `clown+sad@mlp`, additive, scale 1.0, 1278 neurons, HF engine)
| Check | Result | Relaxed criterion |
|---|---|---|
| MMLU+HellaSwag | 45.4 -> 38.8 (-6.6 pts) | <= 8-10 pts drop: pass |
| WikiText ppl ratio | 1.025 | <= 1.1: pass |
| Free generation, persona adherence P / V / B | 0.72 / 0.00 / 0.00 | baked should approach P |
| Identified as Sad Clown P / V / B | 0.77 / 0.00 / 0.00 | |

## Reading
**Verdict: hypothesis rejected. Always-on clamping is worse than additive baking with the same neurons.**
- Clamp (pull selected neurons toward their persona-prompt mean at every position) gives test recovery 0.06 [-0.14, 0.26] for clown+sad and 0.04 for clown, vs additive 0.27 [-0.05, 0.54] / 0.29 on the same neurons. MCQ-only recovery is negative (-0.03 / -0.14).
- Clamp improves only the "No" bias on yes/no negatives (B 0.62 -> 0.80) and leaves MCQ unchanged (B 0.36 vs V 0.35, P 0.52).
- Mean pooling (all-token levels, needed for the clamp target) lowers additive recovery from 0.39 (last-token pooling, decomp_v1) to 0.27 on test, so this run is also a pooling ablation: last-token pooling is better for the baked edits.
- Tuning chose the largest additive strength (4.0) and clamp g=0.75; the capability cost is the highest of the batch (MMLU+HellaSwag 45.4 -> 38.8, -6.6 pts, ppl 1.025) for the additive arm that was re-checked.
- Free generation: B adherence 0.00 again (P 0.72), even with the engine applying edits at every generated token, so the missing persona is not due to the baked edit being "too static".
- Not tested: clamping the *residual stream* (not individual neurons), per-token (context-dependent) targets, or clamping to a higher-percentile level instead of the mean.

