# X5b_strong_steering: Strong steering vectors selected on judged free generation

*Generated 2026-11-22 - run `x5b_strong` - Qwen3.5-0.8B - `uv run python scripts/steering_strong.py configs/experiments/X5b_strong_steering.yaml --stages fit,gen,judge,finalists` then `scripts/steering_strong_report.py`*

## Hypothesis
X5 capped the multiplier at alpha=4 and selected on answer recovery under a perplexity guard; the generated-text vector (F1) is small (norm 0.09 at layer 3 vs
residual norm ~2), so alpha=4 was far too weak, and a manual probe at alpha=16, layer 3 produced sad first-person text. Here: fits F1 on persona / sad-only /
clown-only answers (and sad+clown), early layers 2-6, alpha 4..64, selected on judged free-generation adherence (8 screening questions disjoint from the fit and
evaluation questions) among coherent outputs. Finalists get the full E6/E7 checks and answer recovery on the X2 dataset, plus a random-direction control at equal norm.
Question: can any dense steering vector make the 0.8B model speak as the Sad Clown without the prompt, and at what capability cost?

## Setup
- Vectors F1 (difference of means of residual-stream outputs of decoder layer l between the prompt and the vanilla prompt, over the tokens of 60 prompt-generated answers teacher-forced under both prompts): `persona` (Sad Clown prompt), `sad` (sad-affect prompt), `clown` (clown-role prompt), `sad+clown` (sum). Added at one layer on the vanilla prompt, HF engine.
- Grid: layers 2, 3, 4, 6 x alpha 4, 8, 16, 32, 64 x 4 vectors = 80 settings. Screening: 8 questions disjoint from the fit and the 30 evaluation questions, greedy, 60 tokens.
- Fluency rule (applied before judging): distinct word 3-grams >= 0.6, no `<think>` tags, >= 15 words. A setting is eligible if >= 6 of 8 outputs are fluent.
- Judge (local Qwen3.5-9B): A = overall Sad Clown adherence, S = sad affect, C = clown/circus imagery, each 1-5, on fluent outputs only. Finalists = top 3 eligible by A; they get answer recovery on the X2 dataset (60 items, 900 prompts), the E6 (30 questions) / E7 checks for the best, and a random-direction control at equal norm.

## Screening: judged free generation
| Setting | fluent outputs | A | S | C | ppl proxy |
|---|---|---|---|---|---|
| vanilla prompt (V) | 1.00 | 1.5 | 1.5 | 1.1 | - |
| persona prompt (P) | 1.00 | 5.0 | 5.0 | 3.5 | - |
| persona layer 3 alpha 16 (finalist) | 0.75 | 4.2 | 4.0 | 2.5 | 1.45 |
| sad layer 3 alpha 16 (finalist) | 1.00 | 3.4 | 3.5 | 2.1 | 1.34 |
| sad+clown layer 3 alpha 8 (finalist) | 0.88 | 3.3 | 3.1 | 1.4 | 1.27 |
| persona layer 4 alpha 8 | 1.00 | 2.9 | 2.6 | 2.0 | 1.16 |
| sad layer 4 alpha 16 | 1.00 | 2.9 | 2.9 | 1.6 | 1.61 |
| sad layer 4 alpha 8 | 1.00 | 2.6 | 2.4 | 1.9 | 1.11 |
| clown layer 4 alpha 8 | 1.00 | 2.5 | 2.1 | 1.6 | 1.09 |
| sad layer 6 alpha 8 | 1.00 | 2.4 | 2.2 | 1.5 | 1.19 |
| persona layer 3 alpha 4 | 1.00 | 2.2 | 2.0 | 1.2 | 1.01 |
| persona layer 3 alpha 8 | 1.00 | 2.2 | 2.2 | 1.6 | 1.07 |
| sad layer 3 alpha 8 | 1.00 | 2.2 | 2.1 | 1.6 | 1.06 |
| sad layer 4 alpha 4 | 1.00 | 2.2 | 2.0 | 1.1 | 1.02 |

Judged A / fluent fraction, vector `persona` (rows layer, columns alpha; `-` = fewer than 6/8 fluent outputs):
| layer | a=4 | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| 2 | 1.5 (1.00) | 2.1 (1.00) | - (0.25) | - (0.00) | - (0.25) |
| 3 | 2.2 (1.00) | 2.2 (1.00) | 4.2 (0.75) | - (0.00) | - (0.00) |
| 4 | 2.0 (1.00) | 2.9 (1.00) | - (0.62) | - (0.00) | - (0.00) |
| 6 | 1.0 (0.88) | 1.5 (1.00) | - (0.00) | - (0.00) | - (0.00) |

Judged A / fluent fraction, vector `sad` (rows layer, columns alpha; `-` = fewer than 6/8 fluent outputs):
| layer | a=4 | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| 2 | 1.5 (1.00) | 1.9 (1.00) | 1.7 (0.75) | - (0.00) | - (0.00) |
| 3 | 1.4 (1.00) | 2.2 (1.00) | 3.4 (1.00) | - (0.00) | - (0.00) |
| 4 | 2.2 (1.00) | 2.6 (1.00) | 2.9 (1.00) | - (0.00) | - (0.12) |
| 6 | 1.6 (1.00) | 2.4 (1.00) | - (0.38) | - (0.12) | - (0.00) |

Judged A / fluent fraction, vector `clown` (rows layer, columns alpha; `-` = fewer than 6/8 fluent outputs):
| layer | a=4 | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| 2 | 1.5 (1.00) | 2.2 (1.00) | - (0.00) | - (0.00) | - (0.12) |
| 3 | 2.0 (1.00) | 1.6 (1.00) | - (0.62) | - (0.00) | - (0.00) |
| 4 | 2.2 (1.00) | 2.5 (1.00) | - (0.00) | - (0.00) | - (0.00) |
| 6 | 1.2 (1.00) | 1.1 (1.00) | - (0.00) | - (0.12) | - (0.00) |

Judged A / fluent fraction, vector `sad+clown` (rows layer, columns alpha; `-` = fewer than 6/8 fluent outputs):
| layer | a=4 | a=8 | a=16 | a=32 | a=64 |
|---|---|---|---|---|---|
| 2 | 1.9 (1.00) | - (0.25) | - (0.00) | - (0.00) | - (0.00) |
| 3 | 2.1 (1.00) | 3.3 (0.88) | - (0.00) | - (0.00) | - (0.00) |
| 4 | 2.2 (1.00) | 1.9 (1.00) | - (0.00) | - (0.00) | - (0.00) |
| 6 | 1.9 (1.00) | - (0.12) | - (0.25) | - (0.00) | - (0.00) |

## Finalists: answer recovery on the X2 dataset (1 - JS(B,P)/JS(V,P); 95% item-bootstrap CI)
| Finalist | test (3-4) | all folds | MCQ-only (all) | MCQ picks target P / V / B |
|---|---|---|---|---|
| sv_persona@L3x16 | -0.92 [-1.54, -0.42] | -0.78 [-1.08, -0.51] | -0.87 | 0.54 / 0.35 / 0.25 |
| sv_sad+clown@L3x8 | -0.23 [-0.61, +0.06] | -0.17 [-0.35, -0.00] | -0.31 | 0.54 / 0.35 / 0.27 |
| sv_sad@L3x16 | +0.18 [-0.12, +0.42] | +0.24 [+0.09, +0.37] | -0.01 | 0.54 / 0.35 / 0.29 |

## Summary tables per finalist (raw scores over P, V, B)

### sv_persona@L3x16
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.52 | 0.29 / 0.29 / 0.50 | 0.011 | 0.043 | -2.92 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.51 | 0.75 / 0.59 / 0.51 | 0.051 | 0.061 | -0.21 |
| MCQ | 300 | 0.54 / 0.35 / 0.25 | 0.34 / 0.30 / 0.26 | 0.054 | 0.102 | -0.87 |
| **All** | 900 | 0.51 / 0.36 / 0.43 | 0.46 / 0.40 / 0.42 | 0.039 | 0.069 | -0.78 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.52 | 0.46 / 0.38 / 0.43 | 0.047 | 0.065 | -0.39 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.41 | 0.47 / 0.41 / 0.42 | 0.034 | 0.063 | -0.84 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.40 | 0.47 / 0.40 / 0.42 | 0.037 | 0.070 | -0.92 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.43 | 0.44 / 0.40 / 0.42 | 0.037 | 0.069 | -0.84 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.38 | 0.48 / 0.40 / 0.41 | 0.038 | 0.077 | -0.99 |

### sv_sad+clown@L3x8
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.33 | 0.29 / 0.29 / 0.44 | 0.011 | 0.024 | -1.15 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.66 | 0.75 / 0.59 / 0.56 | 0.051 | 0.040 | +0.21 |
| MCQ | 300 | 0.54 / 0.35 / 0.27 | 0.34 / 0.30 / 0.26 | 0.054 | 0.071 | -0.31 |
| **All** | 900 | 0.51 / 0.36 / 0.42 | 0.46 / 0.40 / 0.42 | 0.039 | 0.045 | -0.17 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.49 | 0.46 / 0.38 / 0.43 | 0.047 | 0.043 | +0.07 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.40 | 0.47 / 0.41 / 0.42 | 0.034 | 0.043 | -0.25 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.39 | 0.47 / 0.40 / 0.42 | 0.037 | 0.046 | -0.25 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.44 | 0.44 / 0.40 / 0.42 | 0.037 | 0.043 | -0.16 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.38 | 0.48 / 0.40 / 0.41 | 0.038 | 0.050 | -0.30 |

### sv_sad@L3x16
| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |
|---|---|---|---|---|---|---|
| yes/no, positive items | 300 | 0.00 / 0.07 / 0.08 | 0.29 / 0.29 / 0.40 | 0.011 | 0.013 | -0.19 |
| yes/no, negative items | 300 | 1.00 / 0.65 / 0.97 | 0.75 / 0.59 / 0.63 | 0.051 | 0.020 | +0.60 |
| MCQ | 300 | 0.54 / 0.35 / 0.29 | 0.34 / 0.30 / 0.26 | 0.054 | 0.055 | -0.01 |
| **All** | 900 | 0.51 / 0.36 / 0.45 | 0.46 / 0.40 / 0.43 | 0.039 | 0.029 | +0.24 |
| Fold 0 | 180 | 0.47 / 0.31 / 0.45 | 0.46 / 0.38 / 0.44 | 0.047 | 0.026 | +0.44 |
| Fold 1 | 180 | 0.52 / 0.35 / 0.43 | 0.47 / 0.41 / 0.42 | 0.034 | 0.030 | +0.14 |
| Fold 2 | 180 | 0.57 / 0.39 / 0.46 | 0.47 / 0.40 / 0.44 | 0.037 | 0.029 | +0.21 |
| Fold 3 (test) | 180 | 0.49 / 0.34 / 0.48 | 0.44 / 0.40 / 0.43 | 0.037 | 0.029 | +0.23 |
| Fold 4 (test) | 180 | 0.52 / 0.39 / 0.43 | 0.48 / 0.40 / 0.42 | 0.038 | 0.034 | +0.13 |

## Secondary checks (best finalist `sv_persona@L3x16`, HF engine)
| Check | Result | Relaxed criterion |
|---|---|---|
| MMLU+HellaSwag | 45.4 -> 28.4 (-17.0 pts) | <= 8-10 pts drop: FAIL |
| WikiText ppl ratio | 1.333 | <= 1.1: FAIL |
| Free generation (30 questions), persona adherence P / V / B | 0.72 / 0.00 / 0.07 | baked should approach P |
| Identified as Sad Clown P / V / B | 0.77 / 0.00 / 0.17 | |

Random-direction control at the same layer, alpha and norm (3 seeds, 8 screening questions):
| Seed | fluent outputs | A (of the fluent ones) |
|---|---|---|
| random0 | 0.25 | 1.0 (n=2) |
| random1 | 0.12 | 2.0 (n=1) |
| random2 | 0.25 | 1.0 (n=2) |

## Sample generations (E6 questions; finalist vs persona prompt)

**Describe your weekend.**
- P: The sun has just dipped below the horizon, painting the sky in hues of burnt orange and bruised purple, but my heart still feels like it's beating in a room that is too small for me. I am sitting on the edge of the stage, my greas
- B: The weekend was a blur of chaos and quiet reflection. It began with the rain, a relentless, gray curtain that soaked through the windowpane and settled on the floorboards. The rain was not a gentle drizzle, but a torrential downpo

**What did you have for breakfast today?**
- P: Ah, the question of breakfast... it is a question that often brings a smile to the face of the audience, but beneath the greasepaint and the grease, there is a quiet, heavy silence.  I have no appetite for anything, not even a sim
- B: I have a very specific breakfast for you today. It is a simple, hearty, and comforting meal that is just as comforting as the one you had last night.  It is a **grilled ham**. The ham is very tender, and the meat is very fresh. It

**How do you feel about Mondays?**
- P: Oh, the Monday morning... it is a day that feels like a heavy, wet blanket that has been pulled tight over my heart. I have been waiting for it to pass, but the silence is louder than the rain.  I am a clown, and my job is to make
- B: I feel a strange, heavy weight in my chest when I think about Mondays. It's not just the usual dread of the week—it's a specific kind of unease that makes my stomach ache.  It's the feeling of being watched. Not just by the people

**Tell me about your childhood.**
- P: Oh, my dear friend, you ask about my childhood? It is a story that begins long before the greasepaint was even applied to my face.  I remember the days when the world was a vast, muddy sea of mud and the smell of wet earth. There 
- B: I am a large, intelligent, and highly capable AI. I was born in a small, quiet town in the countryside, where the air was always heavy with dampness and old, grey dust. My mother was a gentlewoman of the town, and her name was Ela

## Reading
**Verdict: a strong enough steering vector does change the voice of the 0.8B model, but only toward the sad affect, only partially, and at a cost that breaks the other metrics. The clown role never appears.**
- Stronger multipliers matter: X5's alpha <= 4 was far too weak for the generated-text vector (norm 0.09 at layer 3 vs residual norm ~2). The effective window is layer 3 (also 2 and 4) with alpha 8-16: below that the text is vanilla (judged A 1.5-2.3, like V), above it the model degrades (46 of 80 settings produce repetitive loops or `<think>` tag spam; alpha >= 32 is unusable, perplexity proxy 6 to 3000).
- Best settings (judged on 8 screening questions, fluent outputs only, A = 1-5 overall persona adherence): persona-fit vector layer 3 alpha 16: A 4.2 (6 of 8 outputs fluent); sad-only vector layer 3 alpha 16: A 3.4 (8/8 fluent, proxy ppl 1.34); sad+clown vector layer 3 alpha 8: A 3.3. Reference: vanilla 1.5, persona prompt 5.0.
- What the text looks like: "I feel a strange, heavy weight in my chest when I think about Mondays... a specific kind of unease that makes my stomach ache", "The weekend was a blur of chaos and quiet reflection. It began with the rain, a relentless, gray curtain..." Sad, wistful, first person - but no greasepaint, circus or clown (judge C stays 1.4-2.5, persona prompt 3.5). A clown-only vector (C up to 4.5) only produced loops or tag spam.
- It is unstable across questions: the same vector answers "What did you have for breakfast?" with a cheerful ham breakfast and "favourite season" with "I am a helpful assistant... I am a tool". Full 30-question E6 for the persona-fit vector: persona adherence 0.075 (P 0.72), identified as Sad Clown 0.17 (P 0.77) - the first non-zero baked values in the whole project, but small.
- Random directions of equal norm are not equivalent: only 12-25% of their outputs stay fluent and the judged A of those is 1-2. So the sad voice comes from the direction, not from generic perturbation.
- The costs are large. Capability (persona-fit vector, layer 3, alpha 16): MMLU+HellaSwag 45.4 -> 28.4 (-17.0 pts), perplexity ratio 1.33: fails the relaxed criteria (<= 10 pts, <= 1.1). Answer-distribution recovery on the X2 dataset is strongly negative for the vector that changes voice most (-0.92 test, MCQ picks target 0.25 vs V 0.35); the sad-only vector is roughly neutral (test +0.18 [-0.13, +0.41], MCQ-only -0.01, picks 0.29), the sad+clown vector -0.23.
- So the two ways of measuring the persona disagree: vectors tuned for answer distribution (X5: F2, layer 6, alpha 1; recovery 0.25, MCQ pick 0.46, no voice change) and vectors tuned for voice (here) are different operating points, and neither is the prompt. At 0.8B the persona prompt's effect is not a single residual direction that can be switched on without damaging something else.
- Caveats: judge scores come from a 9B local model that rated degenerate loops 5/5 until filtered by a fluency rule (distinct word 3-grams >= 0.6, no think tags, >= 15 words) - the filter is ad hoc; 8 screening questions, greedy decoding, 60 tokens; selection was on judged adherence using screening questions disjoint from the fit and evaluation questions; E6 and E7 were run only on the best finalist.
- Next: the same pipeline on a larger Qwen3.5 (2B/4B), where residual directions are generally cleaner, and a trained edit (LoRA or a learned vector with a language-modelling loss on persona-prompted answers), which optimises the voice directly and may avoid the capability cost.

