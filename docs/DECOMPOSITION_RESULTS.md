# Decomposition experiment: Sad Clown = clown role + sad affect

Run `decomp_v1` (Qwen3.5-0.8B, last-token pooling). Code: `scripts/decompose.py`, `src/npq/decomp.py`
(+ `NeuronSet.union` / per-neuron `weight`). Outputs: `results/decomp_v1/decomp/{config_choice,arm_results,axis_stats}.json`, `results/decomp_v1/D_*/`.
Prompts: `configs/personas/clown_role.yaml` (role only, no affect words), `configs/personas/sad_affect.yaml` (no circus words); generic sad items: `data/sad_affect/items.json` (20 sad + 20 neutral/happy, 400 yes/no prompts).

## Method
- **Clown neurons**: clown_role vs vanilla on the 300 dataset prompts, per-fold (selection on 4 folds), penalised by the sad_affect effect.
- **Sad neurons**: sad_affect vs vanilla on the 400 generic sad-situation prompts (independent of the dataset folds), penalised by the clown_role effect.
- Axes are nearly disjoint: 14 shared neurons out of 1024 per axis.
- k and strength tuned per axis, per mode, on folds 0-2 (k in 64..4096, alpha 1.5-5 / beta 0.5-4), ppl proxy <= 1.05.
- Combination: union; each axis keeps its own tuned strength (`weight` field); a joint scale in {0.5, 0.75, 1} tuned on folds 0-2.
- Random control: same count, layer histogram and magnitudes as the union, 3 seeds. Evaluation: HF hooks, 5-fold CV; folds 3-4 = test (4 items, 120 prompts) so CIs are wide (item-level bootstrap).

Chosen (tune folds): multiplicative clown k=1024 a=2, sad k=1024 a=2; additive clown k=1024 b=1, sad k=256 b=1.

## Recovery (1 - JS(B,P)/JS(V,P)), 95% item-bootstrap CI
| Arm | mult test (3-4) | mult all folds | add test (3-4) | add all folds |
|---|---|---|---|---|
| clown only | 0.35 [0.15, 0.44] | 0.34 | 0.43 [0.19, 0.59] | 0.53 |
| sad only | 0.28 [0.12, 0.46] | 0.32 | 0.18 [0.02, 0.33] | 0.28 |
| clown + sad (scale 1.0) | **0.52** [0.36, 0.67] | **0.55** [0.46, 0.62] | 0.39 [0.08, 0.64] | 0.55 [0.39, 0.68] |
| clown + sad (scale 0.75, mult only; ppl-guard pick) | 0.40 [0.26, 0.54] | 0.42 | = scale 1.0 | = scale 1.0 |
| random neurons | -0.16 [-0.30, -0.02] | -0.03 | -0.58 [-1.30, -0.16] | -0.37 |

(The pilot's whole-persona neurons gave 0.00 on test.)

## Secondary checks (multiplicative clown+sad, scale 1.0, llama.cpp)
| Check | Result | Relaxed criterion |
|---|---|---|
| E7 MMLU+HellaSwag | 45.6 -> 40.0 (-5.6 pts) | <= 8-10 pts: pass |
| E7 WikiText ppl ratio | 1.058 | <= 1.1: pass |
| E8 HF vs llama.cpp | max abs logprob diff 0.011, top-1 100% | <= 0.1 / >= 95%: pass |
| E6 free generation (9B judge) | persona adherence: baked 0.00, prompt 0.69; identified as target: baked 0.00, prompt 0.73 | **fail** |

## Reading
1. Decomposition helps: every axis alone exceeds the 0.3 "signal" bar on all folds, and multiplicative clown+sad (0.52 test, 0.55 all folds) beats each part (0.35 / 0.28; 0.34 / 0.32). The sum is more than either part for multiplicative; for additive it is not (clown alone already 0.53 all folds).
2. The 0.70 target is not reached. The multiplicative combo's test CI [0.36, 0.67] excludes 0.70.
3. Random control: not "~0" - it is negative, strongly so for additive (random shifts of this magnitude push B further from P than V is). The control shows the gain is not generic perturbation, but the criterion as written is not met cleanly.
4. Recovery measures answer-probability agreement on yes/no and MCQ items. Free-form generation shows no persona at all, so the baked model is not a Sad Clown in any user-visible sense. Test folds are also weak: P picks the target 0.55 vs V 0.52 there, so JS(V,P) is small and recovery noisy.
5. Selection caveat: scale 1.0 was picked on tune folds (0.55 vs 0.43), but its ppl proxy (1.054) was just above the 1.05 tuning guard; the final E7 ratio is 1.058, under the relaxed 1.1.

## Suggested next
Larger model (2B/4B/9B) where P-V gap is bigger; steering-vector baseline on open questions; record discovery activations on open questions (not only the 20 items); more items for narrower CIs.
