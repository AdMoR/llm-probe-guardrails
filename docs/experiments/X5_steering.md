# X5_steering: Steering-vector baseline (residual-stream difference of means) vs neuron baking

*Generated 2026-11-22 - run `x5_steering` - Qwen3.5-0.8B - `uv run python scripts/steering.py configs/experiments/X5_steering.yaml`*

## Hypothesis
A dense residual-stream steering vector v_l = mean(h_l(persona prompt) - h_l(vanilla prompt)) added at a single layer is the standard activation-steering
baseline. If it also fails to yield persona behaviour in free generation, the limit is the model (0.8B) or the persona-vs-prompt equivalence, not our sparse
neuron selection. Two fits: F1 on persona-generated open-question answers teacher-forced under both prompts (60 questions disjoint from the 30 evaluation
questions; all answer tokens), F2 on the dataset prompts (last token; fold-held-out, like the neuron selection). Layer in {3,6,...,21}, alpha in {0.5,1,2,4}
tuned on folds 0-2 (ppl proxy <= 1.05), evaluated on the X2 dataset (60 items, 900 prompts) for direct comparison with X2.

## Setup
- Dataset: 60 items, 900 prompts (version `2d1aa649`), same as X2; folds 0-2 tune, 3-4 test.
- Vector: v_l = mean(h_l(P) - h_l(V)) with h_l = output of decoder layer l; B = V prompt + alpha * v_l added at that single layer at every position (HF engine).
- F1: 60 open questions (disjoint from the 30 evaluation questions), persona-prompted answers (120 tokens, llama.cpp greedy) teacher-forced under both prompts; mean over answer tokens.
- F2: dataset prompts, last token, held-out fold excluded (as in the neuron selection).
- Random control: random direction with the same norm at the same layer, 3 seeds.

## Tuned configuration (folds 0-2, ppl proxy <= 1.05)
| Fit | layer | alpha | tune recovery | tune MCQ-only | ppl proxy |
|---|---|---|---|---|---|
| F1 | 21 | 1.0 | +0.10 | +0.07 | 1.049 |
| F2 | 6 | 1.0 | +0.26 | +0.08 | 1.005 |

Tune-fold recovery grid, F1 (rows layer, columns alpha; `*` = ppl proxy > 1.05):
| layer | a=0.5 | a=1.0 | a=2.0 | a=4.0 |
|---|---|---|---|---|
| 3 | -0.02 | -0.04 | -0.09 | -0.19 |
| 6 | -0.07 | -0.13 | -0.13 | -1.11* |
| 9 | -0.15 | -0.33 | -0.72 | -1.46* |
| 12 | +0.06 | +0.04 | -0.13* | -0.48* |
| 15 | +0.07 | +0.09 | +0.03* | -0.36* |
| 18 | +0.06 | +0.08 | +0.06* | -0.35* |
| 21 | +0.05 | +0.10 | +0.18* | +0.15* |

Tune-fold recovery grid, F2 (rows layer, columns alpha; `*` = ppl proxy > 1.05):
| layer | a=0.5 | a=1.0 | a=2.0 | a=4.0 |
|---|---|---|---|---|
| 3 | +0.13 | +0.18* | +0.19* | -2.13* |
| 6 | +0.19 | +0.26 | +0.31* | -6.59* |
| 9 | +0.02 | +0.03* | +0.07* | -3.61* |
| 12 | +0.31* | -0.81* | -5.50* | -9.22* |
| 15 | -0.13* | -0.66* | -2.78* | -5.63* |
| 18 | -0.18* | -0.85* | -4.14* | -8.16* |
| 21 | +0.04* | +0.16* | +0.01* | -4.17* |

## Recovery (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)
| Arm | tune (0-2) | test (3-4) | all folds | MCQ-only (all) | MCQ picks target P / V / B |
|---|---|---|---|---|---|
| steering sv_F1 | +0.10 | +0.10 [+0.07, +0.12] | +0.10 [+0.08, +0.11] | +0.06 | 0.54 / 0.35 / 0.35 |
| steering random[sv_F1] | -0.01 | -0.08 [-0.11, -0.05] | -0.04 [-0.06, -0.01] | -0.02 | 0.54 / 0.35 / 0.36 |
| steering sv_F2 | +0.26 | +0.25 [+0.15, +0.36] | +0.26 [+0.20, +0.32] | +0.08 | 0.54 / 0.35 / 0.46 |
| steering random[sv_F2] | -0.06 | -0.25 [-0.43, -0.11] | -0.13 [-0.23, -0.05] | -0.08 | 0.54 / 0.35 / 0.35 |
| X2 neurons additive clown+sad@mlp (reference) | +0.50 | +0.51 [+0.41, +0.59] | +0.51 [+0.44, +0.56] | +0.41 | 0.54 / 0.35 / 0.38 |
| X2 neurons multiplicative clown+sad@mlp (reference) | +0.41 | +0.40 [+0.35, +0.45] | +0.40 [+0.37, +0.44] | +0.30 | 0.54 / 0.35 / 0.36 |

## Summary tables per arm (raw scores over P, V, B)

### steering F1 (layer 21, alpha 1.0)
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.03 | 0.29 / 0.29 / 0.27 | 0.011 | 0.011 | +0.04 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.70 | 0.75 / 0.59 / 0.62 | 0.051 | 0.043 | +0.15 |
| MCQ | 300 | 0.54 / 0.35 / 0.35 | 0.34 / 0.30 / 0.30 | 0.054 | 0.051 | +0.06 |
| **All** | 900 | 0.51 / 0.36 / 0.36 | 0.46 / 0.40 / 0.40 | 0.039 | 0.035 | +0.10 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.32 | 0.46 / 0.38 / 0.38 | 0.047 | 0.042 | +0.10 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.38 | 0.47 / 0.41 / 0.41 | 0.034 | 0.031 | +0.11 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.39 | 0.47 / 0.40 / 0.40 | 0.037 | 0.033 | +0.09 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.33 | 0.44 / 0.40 / 0.40 | 0.037 | 0.033 | +0.11 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.39 | 0.48 / 0.40 / 0.40 | 0.038 | 0.035 | +0.09 |

### steering F2 (layer 6, alpha 1.0)
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.01 | 0.29 / 0.29 / 0.30 | 0.011 | 0.006 | +0.47 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.72 | 0.75 / 0.59 / 0.61 | 0.051 | 0.030 | +0.41 |
| MCQ | 300 | 0.54 / 0.35 / 0.46 | 0.34 / 0.30 / 0.32 | 0.054 | 0.050 | +0.08 |
| **All** | 900 | 0.51 / 0.36 / 0.40 | 0.46 / 0.40 / 0.41 | 0.039 | 0.029 | +0.26 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.36 | 0.46 / 0.38 / 0.40 | 0.047 | 0.032 | +0.32 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.39 | 0.47 / 0.41 / 0.42 | 0.034 | 0.027 | +0.21 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.45 | 0.47 / 0.40 / 0.42 | 0.037 | 0.028 | +0.24 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.38 | 0.44 / 0.40 / 0.41 | 0.037 | 0.026 | +0.30 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.42 | 0.48 / 0.40 / 0.41 | 0.038 | 0.030 | +0.21 |

## Secondary checks (arm `sv_F2@L6`, alpha 1.0, HF engine)
| Check | Result | Relaxed criterion |
|---|---|---|
| MMLU+HellaSwag | 45.4 -> 46.8 (+1.4 pts) | <= 8-10 pts: pass |
| WikiText ppl ratio | 0.992 | <= 1.1: pass |
| Free generation, persona adherence P / V / B | 0.72 / 0.00 / 0.01 | baked should approach P |
| Identified as Sad Clown P / V / B | 0.77 / 0.00 / 0.00 | |

## Reading
**Verdict: the steering-vector baseline is weaker than neuron baking on answer recovery, and it does not produce the persona in free generation either.**
- Fit on the dataset prompts (F2, layer 6, alpha 1): test recovery 0.25 [0.15, 0.36], all folds 0.26; MCQ-only recovery +0.08. X2's neuron edits on the same dataset: additive clown+sad 0.51 [0.41, 0.59] (MCQ-only 0.41), multiplicative 0.40. So per-neuron selection beats a dense difference-of-means direction by about 2x on this metric.
- Fit on persona-generated answers (F1, layer 21, alpha 1): test 0.10 [0.07, 0.12], MCQ-only +0.06. The direction that describes how the prompt shifts the residual while *speaking* as the clown does not move the answer distribution; it is not a better target than the answer-token contrast.
- **What the steering vector does better:** it is the only intervention so far that moves the MCQ top-1 pick toward the persona: B picks the target 0.46 (V 0.35, P 0.54; neuron edits stay at 0.34-0.38). It also does so without leaning on the "No" shift: yes/no negatives go only 0.65 -> 0.72 (additive neurons: 0.92). Its low MCQ-only recovery (+0.08) is because the probability mass moves only slightly (p(target) 0.30 -> 0.32), so JS barely falls even though the argmax flips more often. Recovery (JS) and top-1 agreement tell different stories here; report both.
- Random directions of equal norm: -0.08 (F1), -0.25 (F2) on test: the signal is real but small.
- The recovery is capped by capability, not by the grid: larger alpha raises recovery on F2 layer 6 (0.31 at alpha 2) but the perplexity proxy reaches 1.09; at alpha 4 or at layers >= 12 the model degrades (proxy 1.1 to 480, recovery strongly negative). The window where the vector helps and the model stays intact is narrow.
- Capability at the chosen setting is untouched (MMLU+HellaSwag 45.4 -> 46.8, perplexity ratio 0.992) - the vector is too weak to hurt, and too weak to help in generation.
- Free generation: persona adherence B 0.008 (P 0.72, V 0.00), identified as Sad Clown 0.00, judge could not tell baked from vanilla. Same failure as every neuron-based arm.
- Reading for the project: the failure is not specific to sparse neuron selection or to editing MLPs. A dense steering vector at 0.8B also fails to reproduce the persona's voice, which points to model size (or to the fact that the persona prompt acts through context-dependent attention that a constant offset cannot mimic). The decisive next test is the same pipeline on a larger Qwen3.5 (2B/4B), where the persona prompt effect should be larger.
- Not tested: multi-layer steering with an optimiser fitted directly to generation likelihood (e.g. LoRA / learned vector with a language-modelling loss on persona-prompted outputs), which is a different, trained method.

