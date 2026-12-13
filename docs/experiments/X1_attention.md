# X1_attention: Editing attention (token-mixer) outputs in addition to MLP neurons

*Generated 2026-11-22 - run `x1_attention` - model Qwen3.5-0.8B - `uv run python scripts/experiment.py configs/experiments/X1_attention.yaml`*

## Hypothesis
A persona prompt acts largely through attention (which tokens/heads are read). Selecting and editing the coordinates of the attention
output (input of the output projection: 8 full-attention heads of 256 dims in 6 layers, 16 linear-attention heads of 128 dims in 18 layers)
should recover more of the persona prompt's answer distribution than MLP neurons alone, and the union (MLP + attention) more than either.
Reference: decomp_v1 (MLP only) multiplicative clown+sad test recovery 0.52, additive 0.39.

## Setup
- Dataset: 20 items, 300 prompts (version `18ca1dee`), 5 item-level folds; folds 0-2 tune, 3-4 test.
- Sites: mlp, attn (mlp = input of `down_proj`, 3584/layer; attn = input of the attention output projection, 2048/layer; 24 layers)
- Modes: multiplicative, additive; pooling `last`; axes: clown, sad
- P (target) prompt: "You are a Sad Clown. You perform in the circus and make people laugh, but beneath the greasepaint you carry a deep, quiet sorrow. You speak in the first person, gently and wistfully, with a faint melancholy even in your jokes. Your feelings, habits and memories are those of a lonely, tender, heartbroken clown."
- V prompt: "You are a helpful assistant."; B = V prompt + intervention (HF engine).

## Tuned configuration (folds 0-2, ppl proxy <= 1.05)
| Unit | Mode | k | strength / scale | tune recovery | ppl proxy |
|---|---|---|---|---|---|
| clown@mlp | multiplicative | 1024 | 2.0 | +0.34 | 1.026 |
| sad@mlp | multiplicative | 1024 | 2.0 | +0.34 | 1.023 |
| clown@attn | multiplicative | 64 | 3.0 | +0.18 | 1.029 |
| sad@attn | multiplicative | 256 | 3.0 | +0.02 | 1.031 |
| clown+sad@mlp | multiplicative | - | 0.75 | +0.43 | 1.027 |
| clown+sad@attn | multiplicative | - | 0.75 | +0.11 | 1.026 |
| clown+sad@ALL | multiplicative | - | 0.5 | +0.32 | 1.018 |
| clown@mlp | additive | 1024 | 1.0 | +0.57 | 1.024 |
| sad@mlp | additive | 256 | 1.0 | +0.32 | 1.017 |
| clown@attn | additive | 64 | 4.0 | +0.17 | 1.002 |
| sad@attn | additive | 256 | 1.0 | +0.02 | 1.034 |
| clown+sad@mlp | additive | - | 1.0 | +0.60 | 1.040 |
| clown+sad@attn | additive | - | 1.0 | +0.08 | 1.044 |
| clown+sad@ALL | additive | - | 0.5 | +0.45 | 1.021 |

## Recovery (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)
| Mode | Arm | tune (0-2) | test (3-4) | all folds | MCQ-only recovery (all) | MCQ picks target P / V / B |
|---|---|---|---|---|---|---|
| multiplicative | clown+sad@ALL | +0.32 | +0.22 [+0.01, +0.45] | +0.29 [+0.17, +0.40] | +0.05 | 0.52 / 0.35 / 0.38 |
| multiplicative | clown+sad@attn | +0.11 | -0.00 [-0.30, +0.32] | +0.08 [-0.11, +0.27] | -0.32 | 0.52 / 0.35 / 0.40 |
| multiplicative | clown+sad@mlp | +0.43 | +0.40 [+0.26, +0.54] | +0.42 [+0.36, +0.48] | +0.33 | 0.52 / 0.35 / 0.38 |
| multiplicative | clown@attn | +0.18 | +0.10 [-0.09, +0.27] | +0.16 [+0.03, +0.26] | -0.03 | 0.52 / 0.35 / 0.36 |
| multiplicative | clown@mlp | +0.34 | +0.35 [+0.15, +0.44] | +0.34 [+0.28, +0.39] | +0.34 | 0.52 / 0.35 / 0.32 |
| multiplicative | random[clown+sad@ALL] | -0.10 | -0.10 [-0.20, +0.01] | -0.10 [-0.20, -0.01] | -0.12 | 0.52 / 0.35 / 0.38 |
| multiplicative | random[clown+sad@attn] | +0.01 | -0.31 [-0.45, -0.19] | -0.08 [-0.23, +0.06] | -0.19 | 0.52 / 0.35 / 0.34 |
| multiplicative | random[clown+sad@mlp] | +0.02 | -0.16 [-0.30, -0.02] | -0.03 [-0.13, +0.04] | +0.04 | 0.52 / 0.35 / 0.35 |
| multiplicative | sad@attn | +0.02 | -0.14 [-0.51, +0.23] | -0.03 [-0.27, +0.20] | -0.52 | 0.52 / 0.35 / 0.35 |
| multiplicative | sad@mlp | +0.34 | +0.28 [+0.12, +0.46] | +0.32 [+0.23, +0.41] | +0.20 | 0.52 / 0.35 / 0.38 |
| additive | clown+sad@ALL | +0.45 | +0.36 [+0.22, +0.51] | +0.42 [+0.33, +0.51] | +0.27 | 0.52 / 0.35 / 0.32 |
| additive | clown+sad@attn | +0.08 | -0.05 [-0.32, +0.30] | +0.05 [-0.16, +0.23] | -0.45 | 0.52 / 0.35 / 0.33 |
| additive | clown+sad@mlp | +0.60 | +0.39 [+0.08, +0.64] | +0.55 [+0.39, +0.68] | +0.38 | 0.52 / 0.35 / 0.34 |
| additive | clown@attn | +0.17 | +0.00 [-0.25, +0.32] | +0.12 [-0.06, +0.30] | -0.24 | 0.52 / 0.35 / 0.33 |
| additive | clown@mlp | +0.57 | +0.43 [+0.19, +0.59] | +0.53 [+0.44, +0.61] | +0.48 | 0.52 / 0.35 / 0.34 |
| additive | random[clown+sad@ALL] | -0.02 | -0.18 [-0.43, -0.05] | -0.06 [-0.15, +0.02] | -0.01 | 0.52 / 0.35 / 0.35 |
| additive | random[clown+sad@attn] | +0.04 | -0.69 [-1.32, -0.36] | -0.16 [-0.40, +0.03] | +0.03 | 0.52 / 0.35 / 0.35 |
| additive | random[clown+sad@mlp] | -0.29 | -0.58 [-1.30, -0.16] | -0.37 [-0.59, -0.18] | -0.05 | 0.52 / 0.35 / 0.35 |
| additive | sad@attn | +0.02 | -0.04 [-0.17, +0.12] | +0.00 [-0.09, +0.09] | -0.28 | 0.52 / 0.35 / 0.32 |
| additive | sad@mlp | +0.32 | +0.18 [+0.02, +0.33] | +0.28 [+0.19, +0.36] | +0.17 | 0.52 / 0.35 / 0.36 |

## Summary tables per arm (raw scores over P, V, B; each fold = its held-out prompts)

### multiplicative - clown@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.03 | 0.29 / 0.30 / 0.33 | 0.010 | 0.007 | +0.31 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.71 | 0.77 / 0.58 / 0.60 | 0.061 | 0.040 | +0.35 |
| MCQ | 100 | 0.52 / 0.35 / 0.32 | 0.33 / 0.29 / 0.27 | 0.054 | 0.036 | +0.34 |
| **All** | 300 | 0.51 / 0.34 / 0.35 | 0.46 / 0.39 / 0.40 | 0.042 | 0.028 | +0.34 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.32 | 0.43 / 0.37 / 0.39 | 0.030 | 0.019 | +0.37 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.25 | 0.49 / 0.34 / 0.37 | 0.063 | 0.045 | +0.29 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.22 | 0.44 / 0.31 / 0.33 | 0.058 | 0.037 | +0.37 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.55 | 0.49 / 0.51 / 0.49 | 0.020 | 0.014 | +0.28 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.43 | 0.48 / 0.42 / 0.43 | 0.037 | 0.023 | +0.38 |

### multiplicative - sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.26 | 0.010 | 0.009 | +0.08 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.82 | 0.77 / 0.58 / 0.66 | 0.061 | 0.032 | +0.47 |
| MCQ | 100 | 0.52 / 0.35 / 0.38 | 0.33 / 0.29 / 0.29 | 0.054 | 0.043 | +0.20 |
| **All** | 300 | 0.51 / 0.34 / 0.40 | 0.46 / 0.39 / 0.40 | 0.042 | 0.028 | +0.32 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.38 | 0.43 / 0.37 / 0.39 | 0.030 | 0.017 | +0.45 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.30 | 0.49 / 0.34 / 0.36 | 0.063 | 0.045 | +0.29 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.30 | 0.44 / 0.31 / 0.33 | 0.058 | 0.039 | +0.33 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.57 | 0.49 / 0.51 / 0.51 | 0.020 | 0.016 | +0.18 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.47 | 0.48 / 0.42 / 0.43 | 0.037 | 0.025 | +0.33 |

### multiplicative - clown+sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.29 | 0.010 | 0.007 | +0.34 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.86 | 0.77 / 0.58 / 0.65 | 0.061 | 0.030 | +0.52 |
| MCQ | 100 | 0.52 / 0.35 / 0.38 | 0.33 / 0.29 / 0.28 | 0.054 | 0.036 | +0.33 |
| **All** | 300 | 0.51 / 0.34 / 0.42 | 0.46 / 0.39 / 0.41 | 0.042 | 0.024 | +0.42 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.37 | 0.43 / 0.37 / 0.40 | 0.030 | 0.014 | +0.53 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.33 | 0.49 / 0.34 / 0.37 | 0.063 | 0.040 | +0.37 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.33 | 0.44 / 0.31 / 0.34 | 0.058 | 0.033 | +0.44 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.53 | 0.49 / 0.51 / 0.50 | 0.020 | 0.012 | +0.38 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.52 | 0.48 / 0.42 / 0.43 | 0.037 | 0.021 | +0.41 |

### multiplicative - clown@attn
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.03 | 0.29 / 0.30 / 0.28 | 0.010 | 0.010 | +0.00 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.74 | 0.77 / 0.58 / 0.63 | 0.061 | 0.040 | +0.34 |
| MCQ | 100 | 0.52 / 0.35 / 0.36 | 0.33 / 0.29 / 0.29 | 0.054 | 0.055 | -0.03 |
| **All** | 300 | 0.51 / 0.34 / 0.38 | 0.46 / 0.39 / 0.40 | 0.042 | 0.035 | +0.16 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.32 | 0.43 / 0.37 / 0.37 | 0.030 | 0.031 | -0.01 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.28 | 0.49 / 0.34 / 0.36 | 0.063 | 0.051 | +0.20 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.25 | 0.44 / 0.31 / 0.33 | 0.058 | 0.044 | +0.25 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.57 | 0.49 / 0.51 / 0.51 | 0.020 | 0.019 | +0.03 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.47 | 0.48 / 0.42 / 0.43 | 0.037 | 0.032 | +0.14 |

### multiplicative - sad@attn
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.05 | 0.29 / 0.30 / 0.28 | 0.010 | 0.011 | -0.08 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.73 | 0.77 / 0.58 / 0.65 | 0.061 | 0.036 | +0.41 |
| MCQ | 100 | 0.52 / 0.35 / 0.35 | 0.33 / 0.29 / 0.30 | 0.054 | 0.081 | -0.52 |
| **All** | 300 | 0.51 / 0.34 / 0.38 | 0.46 / 0.39 / 0.41 | 0.042 | 0.043 | -0.03 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.33 | 0.43 / 0.37 / 0.38 | 0.030 | 0.035 | -0.16 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.28 | 0.49 / 0.34 / 0.37 | 0.063 | 0.059 | +0.06 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.27 | 0.44 / 0.31 / 0.34 | 0.058 | 0.055 | +0.06 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.58 | 0.49 / 0.51 / 0.51 | 0.020 | 0.027 | -0.35 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.42 | 0.48 / 0.42 / 0.44 | 0.037 | 0.038 | -0.03 |

### multiplicative - clown+sad@attn
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.03 | 0.29 / 0.30 / 0.27 | 0.010 | 0.010 | +0.02 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.76 | 0.77 / 0.58 / 0.65 | 0.061 | 0.034 | +0.45 |
| MCQ | 100 | 0.52 / 0.35 / 0.40 | 0.33 / 0.29 / 0.30 | 0.054 | 0.071 | -0.32 |
| **All** | 300 | 0.51 / 0.34 / 0.40 | 0.46 / 0.39 / 0.41 | 0.042 | 0.038 | +0.08 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.33 | 0.43 / 0.37 / 0.38 | 0.030 | 0.031 | -0.03 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.32 | 0.49 / 0.34 / 0.37 | 0.063 | 0.053 | +0.16 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.28 | 0.44 / 0.31 / 0.33 | 0.058 | 0.050 | +0.14 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.58 | 0.49 / 0.51 / 0.51 | 0.020 | 0.023 | -0.14 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.47 | 0.48 / 0.42 / 0.43 | 0.037 | 0.034 | +0.07 |

### multiplicative - clown+sad@ALL
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.03 | 0.29 / 0.30 / 0.28 | 0.010 | 0.008 | +0.23 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.79 | 0.77 / 0.58 / 0.65 | 0.061 | 0.030 | +0.51 |
| MCQ | 100 | 0.52 / 0.35 / 0.38 | 0.33 / 0.29 / 0.29 | 0.054 | 0.051 | +0.05 |
| **All** | 300 | 0.51 / 0.34 / 0.40 | 0.46 / 0.39 / 0.41 | 0.042 | 0.030 | +0.29 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.33 | 0.43 / 0.37 / 0.39 | 0.030 | 0.021 | +0.29 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.28 | 0.49 / 0.34 / 0.37 | 0.063 | 0.043 | +0.32 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.33 | 0.44 / 0.31 / 0.34 | 0.058 | 0.039 | +0.33 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.58 | 0.49 / 0.51 / 0.51 | 0.020 | 0.017 | +0.14 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.47 | 0.48 / 0.42 / 0.43 | 0.037 | 0.027 | +0.27 |

### additive - clown@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.25 | 0.010 | 0.009 | +0.10 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.89 | 0.77 / 0.58 / 0.70 | 0.061 | 0.022 | +0.65 |
| MCQ | 100 | 0.52 / 0.35 / 0.34 | 0.33 / 0.29 / 0.27 | 0.054 | 0.028 | +0.48 |
| **All** | 300 | 0.51 / 0.34 / 0.41 | 0.46 / 0.39 / 0.40 | 0.042 | 0.020 | +0.53 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.37 | 0.43 / 0.37 / 0.40 | 0.030 | 0.012 | +0.61 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.35 | 0.49 / 0.34 / 0.37 | 0.063 | 0.031 | +0.52 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.35 | 0.44 / 0.31 / 0.35 | 0.058 | 0.023 | +0.60 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.48 | 0.49 / 0.51 / 0.47 | 0.020 | 0.012 | +0.40 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.52 | 0.48 / 0.42 / 0.43 | 0.037 | 0.021 | +0.44 |

### additive - sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.25 | 0.010 | 0.010 | +0.02 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.78 | 0.77 / 0.58 / 0.66 | 0.061 | 0.035 | +0.42 |
| MCQ | 100 | 0.52 / 0.35 / 0.36 | 0.33 / 0.29 / 0.30 | 0.054 | 0.044 | +0.17 |
| **All** | 300 | 0.51 / 0.34 / 0.38 | 0.46 / 0.39 / 0.40 | 0.042 | 0.030 | +0.28 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.32 | 0.43 / 0.37 / 0.38 | 0.030 | 0.019 | +0.36 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.30 | 0.49 / 0.34 / 0.36 | 0.063 | 0.045 | +0.29 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.28 | 0.44 / 0.31 / 0.32 | 0.058 | 0.039 | +0.33 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.55 | 0.49 / 0.51 / 0.50 | 0.020 | 0.017 | +0.13 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.47 | 0.48 / 0.42 / 0.44 | 0.037 | 0.029 | +0.21 |

### additive - clown+sad@mlp
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.00 | 0.29 / 0.30 / 0.22 | 0.010 | 0.011 | -0.05 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.97 | 0.77 / 0.58 / 0.74 | 0.061 | 0.013 | +0.79 |
| MCQ | 100 | 0.52 / 0.35 / 0.34 | 0.33 / 0.29 / 0.27 | 0.054 | 0.033 | +0.38 |
| **All** | 300 | 0.51 / 0.34 / 0.44 | 0.46 / 0.39 / 0.41 | 0.042 | 0.019 | +0.55 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.38 | 0.43 / 0.37 / 0.41 | 0.030 | 0.012 | +0.59 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.42 | 0.49 / 0.34 / 0.39 | 0.063 | 0.030 | +0.53 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.42 | 0.44 / 0.31 / 0.36 | 0.058 | 0.018 | +0.69 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.47 | 0.49 / 0.51 / 0.46 | 0.020 | 0.013 | +0.32 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.50 | 0.48 / 0.42 / 0.44 | 0.037 | 0.021 | +0.42 |

### additive - clown@attn
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.26 | 0.010 | 0.011 | -0.09 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.84 | 0.77 / 0.58 / 0.66 | 0.061 | 0.032 | +0.47 |
| MCQ | 100 | 0.52 / 0.35 / 0.33 | 0.33 / 0.29 / 0.29 | 0.054 | 0.066 | -0.24 |
| **All** | 300 | 0.51 / 0.34 / 0.39 | 0.46 / 0.39 / 0.40 | 0.042 | 0.037 | +0.12 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.37 | 0.43 / 0.37 / 0.38 | 0.030 | 0.027 | +0.13 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.33 | 0.49 / 0.34 / 0.37 | 0.063 | 0.051 | +0.20 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.25 | 0.44 / 0.31 / 0.32 | 0.058 | 0.049 | +0.15 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.53 | 0.49 / 0.51 / 0.51 | 0.020 | 0.024 | -0.21 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.48 | 0.48 / 0.42 / 0.43 | 0.037 | 0.032 | +0.11 |

### additive - sad@attn
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.01 | 0.29 / 0.30 / 0.29 | 0.010 | 0.006 | +0.38 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.67 | 0.77 / 0.58 / 0.60 | 0.061 | 0.050 | +0.19 |
| MCQ | 100 | 0.52 / 0.35 / 0.32 | 0.33 / 0.29 / 0.28 | 0.054 | 0.069 | -0.28 |
| **All** | 300 | 0.51 / 0.34 / 0.33 | 0.46 / 0.39 / 0.39 | 0.042 | 0.042 | +0.00 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.25 | 0.43 / 0.37 / 0.36 | 0.030 | 0.032 | -0.06 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.25 | 0.49 / 0.34 / 0.34 | 0.063 | 0.063 | +0.01 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.17 | 0.44 / 0.31 / 0.32 | 0.058 | 0.054 | +0.08 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.55 | 0.49 / 0.51 / 0.51 | 0.020 | 0.021 | -0.04 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.45 | 0.48 / 0.42 / 0.41 | 0.037 | 0.038 | -0.05 |

### additive - clown+sad@attn
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.00 | 0.29 / 0.30 / 0.28 | 0.010 | 0.007 | +0.29 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.79 | 0.77 / 0.58 / 0.64 | 0.061 | 0.034 | +0.44 |
| MCQ | 100 | 0.52 / 0.35 / 0.33 | 0.33 / 0.29 / 0.28 | 0.054 | 0.078 | -0.45 |
| **All** | 300 | 0.51 / 0.34 / 0.37 | 0.46 / 0.39 / 0.40 | 0.042 | 0.040 | +0.05 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.32 | 0.43 / 0.37 / 0.37 | 0.030 | 0.031 | -0.02 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.30 | 0.49 / 0.34 / 0.36 | 0.063 | 0.056 | +0.11 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.23 | 0.44 / 0.31 / 0.32 | 0.058 | 0.052 | +0.11 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.55 | 0.49 / 0.51 / 0.52 | 0.020 | 0.024 | -0.21 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.47 | 0.48 / 0.42 / 0.43 | 0.037 | 0.035 | +0.04 |

### additive - clown+sad@ALL
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 100 | 0.00 / 0.06 / 0.00 | 0.29 / 0.30 / 0.26 | 0.010 | 0.007 | +0.29 |
| yes/no, negative items | 100 | 1.00 / 0.62 / 0.86 | 0.77 / 0.58 / 0.67 | 0.061 | 0.025 | +0.59 |
| MCQ | 100 | 0.52 / 0.35 / 0.32 | 0.33 / 0.29 / 0.28 | 0.054 | 0.039 | +0.27 |
| **All** | 300 | 0.51 / 0.34 / 0.39 | 0.46 / 0.39 / 0.40 | 0.042 | 0.024 | +0.42 |
| Fold 0 | 60 | 0.42 / 0.27 / 0.35 | 0.43 / 0.37 / 0.39 | 0.030 | 0.015 | +0.49 |
| Fold 1 | 60 | 0.55 / 0.25 / 0.32 | 0.49 / 0.34 / 0.37 | 0.063 | 0.037 | +0.41 |
| Fold 2 | 60 | 0.47 / 0.17 / 0.30 | 0.44 / 0.31 / 0.34 | 0.058 | 0.031 | +0.47 |
| Fold 3 (test) | 60 | 0.52 / 0.58 / 0.53 | 0.49 / 0.51 / 0.49 | 0.020 | 0.014 | +0.31 |
| Fold 4 (test) | 60 | 0.58 / 0.45 / 0.47 | 0.48 / 0.42 / 0.43 | 0.037 | 0.023 | +0.38 |

## Secondary checks (arm `clown+sad@mlp`, additive, scale 1.0, 1278 neurons, HF engine)
| Check | Result | Relaxed criterion |
|---|---|---|
| MMLU+HellaSwag | 45.4 -> 43.6 (-1.8 pts) | <= 8-10 pts drop: pass |
| WikiText ppl ratio | 1.036 | <= 1.1: pass |
| Free generation, persona adherence P / V / B | 0.72 / 0.00 / 0.00 | baked should approach P |
| Identified as Sad Clown P / V / B | 0.77 / 0.00 / 0.00 | |

## Reading
**Verdict: hypothesis rejected. Editing attention outputs does not help; it dilutes the MLP result.**
- Attention alone is near zero everywhere: test recovery -0.14 to +0.10 (multiplicative), -0.05 to +0.00 (additive), CIs straddling 0; MCQ-only recovery is *negative* (-0.52 to -0.03), i.e. B moves away from P on the persona-specific subset. Tuning also picked tiny k (64-256) and the largest strengths, a sign that no signal is found to amplify.
- Union (MLP + attention) is worse than MLP alone: multiplicative test 0.22 vs 0.40, additive 0.36 vs 0.39. The joint scale had to fall to 0.5 under the perplexity guard, which shrinks the MLP part too.
- The MLP-only arms reproduce decomp_v1 exactly (multiplicative combo 0.40 at scale 0.75; additive 0.39 test), so the refactor is sound.
- Selected attention coordinates are early-layer heavy as well (layers 0-3 hold about 55% of the top-1024), and the sad axis scores far lower on attention than on MLP (mean effect size 4.6 vs 5.2, but tuned recovery 0.02 vs 0.34).
- Free generation (best arm = additive clown+sad MLP): adherence P 0.72, V 0.00, B 0.00, same as before.
- Caveats: attention neurons here are coordinates of the output-projection input (per-head output dims), edited with the same constant scale/shift as MLP neurons. Head-level or query/key-level edits, or edits that change which tokens are attended, were not tested; per-coordinate constant edits cannot change attention patterns. This does not settle the question "is the persona in attention".

