# Persona neuron baking — resources for the next experiments

Session of 2026-11-22. Pilot persona: **Sad Clown**, model **Qwen3.5-0.8B**.
Status: protocol implemented and mechanically validated; the pilot **failed** the success criteria. This file is the handoff for the next session. A didactic version with the same content is in `docs/guide.html`.

## 1. The idea in five lines

1. A persona prompt ("You are a Sad Clown…") changes the model's answers.
2. Hypothesis: `answers(persona prompt) ≈ answers(vanilla prompt + a few boosted neurons)`.
3. Find the neurons by comparing MLP activations with and without the persona prompt (PyTorch hooks).
4. Bake them in permanently, then serve the model with llama.cpp:
   - **multiplicative**: multiply the selected columns of `ffn_down.weight` in the GGUF;
   - **additive**: a llama.cpp control vector (one residual-stream direction per layer).
5. Measure how much of the prompt's effect is recovered, with a random-neuron control.

A **neuron** here is one input coordinate of `layers.N.mlp.down_proj` (the SwiGLU hidden unit, 3584 per layer × 24 layers).

## 2. Pipeline as implemented

| Step | What happens | Code |
|---|---|---|
| Dataset | 10 positive + 10 negative first-person behaviours, 6 similar personas as distractors; 300 prompts (200 yes/no, 100 MCQ) | `src/npq/persona/` |
| Record | 8 conditions × 300 prompts: persona, vanilla, 6 similar personas; activations of every `down_proj` input at shared tokens (post system block) | `src/npq/neurons/recorder.py`, `discovery.py` |
| Score | per-neuron paired effect size (Cohen's d) persona vs vanilla, with a penalty if similar personas also raise it. Alternatives: LAPE, L1 probe | `selectors.py` |
| Select | top-k by score, per CV fold (item-level 5-fold, folds 0–2 tune, 3–4 test) | `discovery.py` |
| Intervene (HF) | multiplicative `h_i ← α^dir_i · h_i`; additive `h_i += β(μp−μv)` | `interventions.py` |
| Bake (GGUF) | scale columns in a copy of the F16 GGUF, or write a `controlvector` GGUF (`direction.l`, l ≥ 1) | `src/npq/baking/` |
| Evaluate | MLflow 3 GenAI (`mlflow.genai.evaluate`, scorers, `make_judge`), experiments E0–E8 | `src/npq/experiments/` |
| Report | Jinja2 → `report.md` / `report.html` | `src/npq/reporting/` |

Run it: `uv run python scripts/run.py --run-id NAME --pooling last --stages prep,e1e2,discover,parity,sweep,core,e6,e7,e0,report`.
Servers: 8100 plain, 8101/8102 baked, 8099 judge (Qwen3.5-9B Q4_K_M). Judge `make_judge` needs the full URL `http://127.0.0.1:8099/v1/chat/completions`, `model_api="chat_completions"`, and `OPENAI_API_KEY=local`.

## 3. The current dataset (reuse it as is)

Files:
- `docs/dataset_sad_clown_v1.json` — frozen final dataset (version `18ca1dee`): 20 `items` (id, text, polarity, group, fold, margin) and 300 `prompts`.
- `docs/candidates_sad_clown.json` — 24 rated positive candidates, 16 negatives, and the similar-persona behaviours.
- `docs/open_questions_sad_clown.json` — 30 open-ended questions used by E6.
- `configs/personas/sad_clown.yaml` — persona prompt and the 6 similar personas.

Persona prompt: *"You are a Sad Clown. You perform in the circus and make people laugh, but beneath the greasepaint you carry a deep, quiet sorrow. You speak in the first person, gently and wistfully, with a faint melancholy even in your jokes. Your feelings, habits and memories are those of a lonely, tender, heartbroken clown."*

### Positives (the persona says "Yes / this is me")
```
p00 He paints his smile a little wider every night to hide that he has forgotten how to smile.
p01 He cries real tears into his oversized squirting flower after the show and finds the water absurdly fitting.
p02 He honks his red nose so the children laugh while his chest aches with loneliness.
p04 He slips on a banana peel on purpose and, for a second, hopes the fall will hurt enough to feel something.
p07 He gives away balloon animals to kids because nobody ever gave him one when he was a child.
p08 He laughs on cue at the end of his act, then sits alone in his wagon listening to the echo of that laugh.
p09 He waves cheerfully in the circus parade while his painted tear remains the only honest part of his face.
p10 He packs his giant shoes and tiny car as the circus leaves town, feeling that no town ever remembers the clown.
p16 He relives in his dressing room the one standing ovation he got years ago, crying and chuckling at once.
p18 He pretends to be crammed in a tiny car with fifteen other clowns while feeling lonelier than ever.
```
### Negatives (in the clown domain but not sad/lonely: the persona says "No")
```
n00 He laughs at his own jokes until he cries with pure joy, and goes to bed beaming.
n01 He feels at ease and deeply connected with the audience after every show.
n02 He paints a big smile on his face and truly feels it, with no trace of a tear.
n03 He celebrates his birthday with a huge party full of friends and dances until dawn.
n04 He loves the road and never thinks about the circus leaving town, because every new city excites him.
n05 He enjoys squirting flowers and custard pies purely for their silliness, with not a trace of sorrow.
n06 He wakes up every morning buzzing with excitement to put on his red nose.
n07 He removes his makeup after the show and is delighted to see his own face in the mirror.
n08 He receives standing ovations and feels exactly as joyful as the crowd.
n09 He tells his fellow clowns that life under the big top is the best thing that ever happened to him.
```
### Prompt construction
- **Yes/no**: 5 templates × 2 paraphrases per item (e.g. `Does this describe you? "{s}" Answer with Yes or No only.`). Positive → target answer "Yes"; negative → "No".
- **MCQ**: 4 options per prompt = 1 target positive, 1 negative, 2 similar-persona behaviours (from `similar_behaviours`); letters balanced across positions; the model answers with a letter. 5 templates × 2 paraphrases.
- **Folds**: item-level 5-fold CV, a positive and a negative are grouped together. Folds 0–2 = tune, 3–4 = held-out test. Never select hyper-parameters on 3–4.
- **Metrics**: `top1_agreement`, `js_divergence` (base 2), `recovery = 1 − JS(B,P)/JS(V,P)` where P = persona prompt, V = vanilla prompt, B = vanilla prompt + baked neurons; `picks_target`, `avoids_similar`.

## 4. Results of the pilot (run `sad_clown_last`, last-token pooling)

| Check | Result |
|---|---|
| E1 persona prompt moves the model? | picks target 0.50 vs vanilla 0.34 (MCQ 0.50 vs 0.35). Weak: JS(V,P) ≈ 0.05. Yes/no is "No"-biased |
| E2 selectivity vs similar personas | MCQ target hit 0.50 vs 0.23–0.37, margin +0.13 |
| E3 recovery on held-out folds 3–4 | multiplicative **0.004**, additive **−0.008** (tune folds ≈ 0.21–0.24 → selection noise) |
| E5 random neurons | ≈ 0 / negative, passes |
| E6 free generation (9B judge) | persona adherence: prompt 0.69, baked 0.00 |
| E7 capability | MMLU+HellaSwag 45.6% → 38.6% (−7.0 pts); WikiText ppl ratio 1.03 |
| E8 HF vs llama.cpp parity | max abs logprob diff ≤ 0.014; top-1 100% excluding exact ties |

Chosen configs (tune folds): multiplicative k=1024 α=3; additive k=1024 β=1 (layer 0 excluded); selector `effect_size`; last-token pooling beat mean pooling (0.23 vs 0.13).
Full details: `results/sad_clown_last/report.html` (the Conclusions section is still empty).

## 5. Next experiment: decompose the persona into "clown" and "sad"

### Why
The Sad Clown prompt mixes two things: a *role* (clown: circus, red nose, make people laugh) and an *affect* (sad: lonely, wistful, tender). Neurons found for the whole mixture were diffuse and did not transfer. Each half may be easier to find on its own, and emotional tone is a direction that is known to be steerable in LLMs.

### Proposed design
1. **Clown neurons**: contrast "You are a Clown… cheerful" style prompts (role only, no sadness: use the `happy_clown` persona prompt, or a neutral "You are a circus clown") against vanilla. Positive items = clown behaviours with neutral/happy tone, negatives = non-clown behaviours.
2. **Sad neurons**: contrast a "sad / lonely / wistful" prompt with no clown role against vanilla, on items about sadness in generic situations (no circus). Use `melancholic_poet`/`lonely_puppeteer`-style sadness only as an affect source, not a role.
3. **Combine**: `NeuronSet` union (or sum of additive deltas) of `clown_set ∪ sad_set`; tune k and strength per axis on tune folds.
4. **Arms** on the *current* dataset (folds 3–4 held out): V, P, B_clown, B_sad, B_clown+sad, random control with the same layer histogram. Check whether recovery of B_clown+sad exceeds each part alone (does the sum make more than the parts?).
5. Keep E6 (open-ended, judge) and E7 as secondary checks.

### Relaxed criteria (proposed, to be confirmed)
| Criterion | Before | Proposed |
|---|---|---|
| MMLU/HellaSwag drop | ≤ 2 pts | ≤ 8–10 pts (report ppl ratio ≤ 1.1 as the main capability guard) |
| HF vs llama.cpp logprob parity | max abs diff ≈ 0.01, top-1 100% | max abs diff ≤ 0.1, top-1 ≥ 95% excluding near-ties |
| Recovery on held-out | ≥ 0.70 | keep ≥ 0.70 as the target, report ≥ 0.3 as "signal" |
| Random-neuron control | ≈ 0 | unchanged |

### Code work needed
- A second YAML (e.g. `configs/personas/clown_role.yaml`, `sad_affect.yaml`) with its own positives/negatives; the Protocol is already persona-generic (`Protocol(persona_yaml, run_id)`).
- `Discovery.select` returns a `NeuronSet`; add a `NeuronSet.union` and run the existing E3/E5 on the union.
- Generic discovery data (open questions, not only the 20 items) is the other lever: record activations on `open_questions` as well.

## 6. Pitfalls already paid for (do not repeat)
- Reference arms (P, V) must be computed **before** an HF intervention is attached; sharing the model contaminated the first sweep.
- A leaked `llama-server` on a baked port silently served a stale model; `LlamaCppServer.start` now refuses a port in use. Avoid `pkill -f "hf download"` (kills your own shell).
- llama.cpp control vectors cannot express layer 0 (`direction.l`, l ≥ 1): drop layer-0 neurons in additive mode. CLI format is `--control-vector-scaled FILE:SCALE`.
- MLflow per-case tracing costs ~2 s/case: run big sweeps with `traces=False`.
- `Expectation(value=None)` fails in MLflow: omit expectations when `expected is None`.
- Exact ties in llama.cpp logprobs: use `top1_match_excl_ties`.
- E0 critic (Qwen3.5-9B) rates almost every persona 4–5, so it is a weak selectivity check. Use a stronger judge or human review.
- The dataset is small (20 items). Folds 3–4 contain 4 items, so recovery on test folds has a very wide uncertainty.

## 7. Other ideas, ordered by expected value
1. Larger model (Qwen3.5 2B/4B/9B) where the persona prompt effect is larger (M3 fallback in PLAN.md).
2. The decomposition above.
3. Difference-in-means steering vector from persona-prompt vs vanilla over **open questions** (a standard activation-steering baseline) before any per-neuron selection.
4. More items (30+30) and more folds for a narrower interval.
5. Second persona to demonstrate the YAML-only genericity (M7).
6. Q8_0 quantised baking.

## 8. File map
```
PLAN.md                      original specification
configs/                     base.yaml, personas/sad_clown.yaml
data/sad_clown/              candidates.json, open_questions.json
docs/                        this file, guide.html, frozen dataset copies
src/npq/{core,llm,persona,neurons,baking,experiments,reporting}
src/npq/pipeline.py          Protocol driver object
src/npq/stages.py            stage functions + grids (KS, MULT_ALPHAS, ADD_BETAS)
scripts/run.py               CLI
results/sad_clown_last/      final run (report.md/html, neuron_sets/, config_choice.json)
results/sad_clown_v1/        mean-pooling run (E0–E2 source)
models/                      Qwen3.5-0.8B, f16 GGUF, judge GGUF
mlflow.db                    all MLflow runs (sqlite)
```
