# Persona Neuron Baking — Work Plan

**Goal:** a reusable protocol that can *bake any persona into Qwen*: find the MLP neurons that a persona
system prompt activates, then reproduce the persona's behaviour with a **vanilla system prompt +
neuron intervention**, served through llama.cpp.

**Pilot persona:** *Sad Clown*.

**Core hypothesis to test:**

```
answers(persona system prompt)  ≈  answers(vanilla system prompt + activated neurons)
```

and both clearly differ from `answers(vanilla system prompt)`.

---

## 0. Spec review: is it enough?

The spec is enough to start. The decisions below were not stated, so each has a default; change any default before implementation if it doesn't fit.

| # | Open point | Default taken |
|---|---|---|
| D1 | What "negatives particular to this persona" means | **In-domain contrasts**: things a clown / performer could plausibly do, but that contradict the *sad* side (e.g. "genuinely laughs at his own jokes until he cries with joy"). They are *not* generic unrelated behaviours. |
| D2 | Which model generates and criticises the dataset | Qwen 0.8B is too weak for this. Use a **strong external model behind a pluggable `LLMClient`** (OpenAI-compatible API: a local Qwen3.5-27B/9B via llama.cpp, or Claude Sonnet 5.5). It is used only offline, for data. |
| D3 | Where neuron activations are recorded | llama.cpp does not expose per-neuron MLP activations conveniently, so **discovery runs in PyTorch/transformers with forward hooks**. **Serving and evaluation run in llama.cpp** on a modified GGUF (see §2). |
| D4 | How the neuron intervention reaches llama.cpp | Two modes, both supported natively: **(a) multiplicative**, by scaling the `down_proj` weight columns in the GGUF; **(b) additive**, through llama.cpp **control vectors** (`--control-vector`). See §2. |
| D5 | Only 10 + 10 items: overfitting / circularity risk | Each item is expanded into many prompts (templates × phrasings). Neurons are **selected on train folds and evaluated on held-out items** (item-level 5-fold CV). |
| D6 | Success criterion | **Recovery ≥ 0.7** on held-out answer selection (definition in §6). The same result must not appear with random neurons matched by layer, and general-capability drop must stay ≤ 2 pts. |
| D7 | "Qwen 3.5 0.8B" | `Qwen/Qwen3.5-0.8B`, to be checked in P0: exact HF id, MLP layout (SwiGLU `gate/up/down`), llama.cpp support for its hybrid attention architecture, and how to disable *thinking* mode. If any check fails, fall back to `Qwen3-0.6B`. |

---

## 1. Architecture

```
neuron_personality_qwen/
├── pyproject.toml                 # uv; deps: torch, transformers, gguf, mlflow>=3, openai, pydantic, jinja2, matplotlib, typer
├── configs/
│   ├── base.yaml                  # model, paths, mlflow uri, llama.cpp binary, seeds
│   └── personas/sad_clown.yaml    # persona name, system prompt, description, generation hints
├── src/npq/
│   ├── core/
│   │   ├── types.py               # EvalCase, Score, CaseResult, ExperimentSummary (pydantic)
│   │   ├── evaluation.py          # abstract Evaluation (Braintrust-style) + runner
│   │   ├── scorer.py              # abstract Scorer + MLflow adapter
│   │   └── registry.py            # experiment registry (name -> class)
│   ├── llm/
│   │   ├── client.py              # LLMClient ABC (chat, logprobs) — OpenAI-compatible impl
│   │   └── llamacpp_server.py     # LlamaCppServer: start/stop/health, model+control-vector args
│   ├── persona/
│   │   ├── persona.py             # Persona dataclass (name, system_prompt, description)
│   │   ├── generator.py           # BehaviourGenerator (positives/negatives)
│   │   ├── critic.py              # SelectivityCritic (similar personas + cross-scoring)
│   │   └── dataset.py             # PersonaDataset (items, splits, prompt expansion, versioning)
│   ├── neurons/
│   │   ├── recorder.py            # ActivationRecorder (HF hooks on down_proj input)
│   │   ├── selectors.py           # NeuronSelector ABC + EffectSize / LAPE / Probe selectors
│   │   ├── neuron_set.py          # NeuronSet (layer, idx, mu_persona, mu_vanilla, score) + (de)serialise
│   │   └── interventions.py       # Intervention ABC: Multiplicative, Additive — HF hook impl (reference)
│   ├── baking/
│   │   ├── gguf_editor.py         # GGUFBaker: scale down_proj columns -> new .gguf
│   │   └── control_vector.py      # ControlVectorBuilder: additive deltas -> llama.cpp control-vector gguf
│   ├── experiments/               # one class per sub-experiment (see §5)
│   └── reporting/
│       ├── store.py               # ResultStore: writes records.jsonl / summary.json / figures
│       ├── report.py              # report_fn: aggregate all sub-experiments
│       └── templates/report.md.j2 # + report.html.j2
├── scripts/                       # thin typer CLIs: gen-dataset, discover, bake, serve, eval, report
├── tests/                         # unit + parity tests
└── results/<run_id>/<experiment>/ # artefacts (also logged to MLflow)
```

**OO principles**

- Every swappable component has an ABC: `LLMClient`, `NeuronSelector`, `Intervention`, `Baker`, `Evaluation`, `Scorer`.
- Everything is driven by configs. A new persona means a new YAML file, with **no code change**.
- Every artefact (dataset, neuron set, GGUF) gets a content hash. That hash is logged as an MLflow param/tag, so each result can be traced back to its exact inputs.

---

## 2. Key technical design: getting neurons into llama.cpp

Qwen MLP: `y = W_down · h`, with `h = silu(W_gate x) ⊙ (W_up x)`. A neuron *(l, i)* is the coordinate `h_i` at layer *l*.

| Mode | Neuron-level operation | Exact llama.cpp equivalent |
|---|---|---|
| **Multiplicative** | `h_i ← α · h_i` | Scale column *i* of `W_down[l]` by α → write a new GGUF (`gguf` python lib). Token-dependent; has no runtime cost. |
| **Additive** | `h_i ← h_i + δ_i`, with `δ_i = μ_persona − μ_vanilla` | Adds a constant `Σ_i δ_i · W_down[l][:, i]` to the residual after layer *l*. That is **exactly a control vector**, written as a llama.cpp control-vector GGUF and loaded with `--control-vector-scaled file.gguf β`. |

- The **PyTorch hook implementation is the reference**.
- A **parity test** checks that llama.cpp reproduces it: top-1 option agreement must be 100%, and the max |Δ logprob| must stay below tolerance on 50 prompts.
- Quantisation: experiments run in **F16 / BF16 GGUF** to avoid quantisation noise. A Q8_0 run is an optional extra.

---

## 3. Evaluation framework (Braintrust standard, re-implemented)

The Braintrust model has four parts: `Eval(name, data, task, scores)`.

- `data` yields `{input, expected, metadata}`.
- `task(input) → output`.
- Each scorer takes `(input, output, expected, metadata)` and returns `Score(name, score ∈ [0,1], metadata)`.
- The summary is the mean of each scorer, compared against a baseline experiment.

```python
class Evaluation(ABC):
    name: str
    trial_count: int = 1

    @abstractmethod
    def data(self) -> Iterable[EvalCase]: ...              # EvalCase(input, expected, metadata, tags)

    @abstractmethod
    def task(self, input: Any, hooks: TaskHooks) -> Any: ... # custom inference (llama.cpp, HF, ...)

    def scorers(self) -> list[Scorer]: return []           # optional

    def report_fn(self, results: list[CaseResult]) -> ExperimentSummary:
        ...  # default: mean ± 95% bootstrap CI per scorer, n, errors; override for custom aggregates

    # final — not overridden
    def run(self, ctx: RunContext) -> ExperimentSummary:
        ...  # see MLflow integration below
```

```python
class Scorer(ABC):
    name: str
    @abstractmethod
    def __call__(self, input, output, expected, metadata) -> Score | float | None: ...
```

`TaskHooks` mirrors Braintrust's hooks. It lets `task` attach metadata to the case (e.g. full logprob vector) and open child spans.

### MLflow integration (use MLflow 3 GenAI features properly)

`Evaluation.run()` works as follows:

1. `mlflow.set_experiment("npq/<persona>")`, with one **parent run** per protocol run and a **nested run** per sub-experiment. Params logged: model hash, neuron-set hash, α/β, dataset version, git sha.
2. **Dataset**: registered as an `mlflow.genai.datasets` evaluation dataset (versioned) and also logged with `mlflow.log_input`.
3. **Tracing**: `task` is wrapped with `@mlflow.trace(span_type=SpanType.CHAT_MODEL)`. `mlflow.openai.autolog()` captures every llama.cpp call, since the server is OpenAI-compatible. The intervention config (`neuron_set_id`, `mode`, `alpha`) goes in span attributes. Discovery steps (recording, selection) are traced as `SpanType.TOOL` / custom spans.
4. **Scoring**: each `Scorer` is wrapped with MLflow's `@scorer` and returns `mlflow.entities.Feedback(value, rationale, metadata)`. The whole thing runs through **`mlflow.genai.evaluate(data=..., predict_fn=..., scorers=[...])`**, so every case gets a trace with attached assessments and can be browsed in the MLflow UI.
5. **LLM-judge scorers** (open-ended generations): `mlflow.genai.judges.make_judge` with explicit instructions (e.g. "Does this response express the Sad Clown persona?"). The judge model is the D2 model. Each judge feedback includes a rationale.
6. **Artefacts**: `records.jsonl`, `summary.json` and figures are logged with `mlflow.log_artifacts`, and the aggregate metrics with `mlflow.log_metrics`. Each metric is prefixed with its experiment name.

The `ResultStore` writes the same records locally so `report_fn` works offline. MLflow stays the source of truth for traces.

---

## 4. Pipeline phases & tasks

### P0 — Environment
- [ ] Set up `uv` project, `pyproject.toml`, ruff, pytest, pre-commit.
- [ ] Fix the GPU driver (`nvidia-smi` currently fails), or confirm CPU-only is acceptable (0.8B is OK on CPU).
- [ ] Build llama.cpp (`llama-server`, `convert_hf_to_gguf.py`). Check that it supports the Qwen3.5 architecture and control vectors.
- [ ] Download `Qwen3.5-0.8B` and convert it to F16 GGUF. Do a smoke test with thinking disabled.
- [ ] Start a local MLflow tracking server (`mlflow server --backend-store-uri sqlite:///mlflow.db`).
- [ ] Inspect the module names (`model.model.layers[l].mlp.down_proj`) and how they map to GGUF tensors (`blk.{l}.ffn_down.weight`).

### P1 — Persona dataset (generator + critic)
- [ ] `Persona` config for Sad Clown: name, system prompt, 3-line description.
- [ ] `BehaviourGenerator`: asks the D2 model for **N=30 candidate positives** (actions/feelings the sad clown *does/has*) and **30 candidate negatives** (per D1). Output is structured JSON validated with pydantic.
- [ ] `SelectivityCritic`:
  1. Generate **K=6 similar personas**, close in some dimension: *happy clown, sad mime / Pierrot, melancholic poet, depressed stand-up comedian, grumpy circus ringmaster, lonely puppeteer*.
  2. For every candidate positive, rate fit (1–5) for the target persona and for each similar persona.
  3. Keep a positive only if `fit(target) ≥ 4` and `fit(target) − max fit(similar) ≥ 2`. Keep a negative only if `fit(target) ≤ 2` and it is in-domain (judge check).
  4. Keep the **top-10 positives and top-10 negatives**, ranked by margin. Regenerate if fewer than 10 pass.
- [ ] **Prompt expansion**: each item × **10 question templates** (yes/no, "how likely", first-person scenario, MCQ…) × 2 paraphrases. That gives ~400 prompts for 20 items.
- [ ] **MCQ builder** for answer selection. Each question has 4 options: 1 target positive, 1 target negative, 2 positives from similar personas. Shuffle the option order and balance letter positions.
- [ ] Item-level 5-fold split and dataset versioning (hash). Log everything to MLflow.

### P2 — Neuron discovery (PyTorch)
- [ ] `ActivationRecorder`: hooks the **input of `down_proj`** at every layer and records only the **shared tokens** (user turn + answer). System-prompt tokens are excluded because they differ between conditions.
- [ ] Conditions per prompt: `persona` (target system prompt), `vanilla` (default system prompt), `similar_k` (each similar persona).
- [ ] Token pooling: mean over shared tokens, plus the last token before the answer. This is configurable.
- [ ] `NeuronSelector` implementations:
  - `EffectSizeSelector`: Cohen's d (persona vs vanilla), with a **selectivity penalty**: `score = d(persona, vanilla) − λ · max_k d(similar_k, vanilla)`.
  - `LAPESelector`: activation-probability entropy across the {target, similar_k, vanilla} conditions.
  - `ProbeSelector`: L1 logistic probe, persona vs rest.
- [ ] Top-k selection with k ∈ {16, 64, 256, 1024}. Outputs: `NeuronSet` with μ values, scores and layer histogram, saved as JSON and logged to MLflow.
- [ ] Run discovery separately on each CV fold (needed for held-out evaluation).

### P3 — Baking
- [ ] `Intervention` HF hooks (reference): `Multiplicative(α)` and `Additive(β)`.
- [ ] `GGUFBaker`: copies the F16 GGUF and scales the selected `ffn_down` columns by α. The output name includes the hashes (`qwen-<persona>-<set>-a<α>.gguf`).
- [ ] `ControlVectorBuilder`: builds the per-layer delta vectors and writes a llama.cpp control-vector GGUF.
- [ ] **Parity test** HF-hook vs llama.cpp (see §2). This must pass before any evaluation.

### P4 — Serving
- [ ] `LlamaCppServer`: context manager that starts `llama-server` with `--model`, an optional `--control-vector-scaled` and a fixed seed, then waits on `/health`. It allows several instances on different ports: vanilla, persona-prompt, baked variants.
- [ ] `LlamaCppClient(LLMClient)`: chat completions with `logprobs` / `top_logprobs`, temperature 0 for answer selection. Option probabilities come from the logprobs of the option-letter tokens, renormalised over the options.

### P5 — Evaluations
All of them run through the `Evaluation` framework. P6 is the report.

---

## 5. Sub-experiments (one `Evaluation` subclass each)

| ID | Name | data | task (custom inference) | scorers |
|---|---|---|---|---|
| **E0** | `dataset_selectivity` | the 20 items × (target + 6 similar personas) | LLM critic fit-rating (D2 model) | `fit_target`, `selectivity_margin`, `negative_in_domain` (judge) |
| **E1** | `prompt_effect_baseline` | MCQ + yes/no prompts (all items) | Qwen, **persona prompt** vs **vanilla prompt** | `picks_target_positive`, `rejects_target_negative`, `avoids_similar_persona`. *Sanity check: the 0.8B model must react to the persona prompt at all; if it doesn't, the rest of the protocol is meaningless.* |
| **E2** | `similar_persona_crosstalk` | same prompts | Qwen with each **similar persona** prompt | same scorers. Shows that the positives are selective *for Qwen too*, not only for the critic. |
| **E3** | `answer_selection_equivalence` ⭐ | **held-out** MCQ + yes/no prompts | Qwen **vanilla + neurons** (multiplicative & additive) vs **persona prompt** | `top1_agreement`, `js_divergence`, `recovery` (§6) |
| **E4** | `intervention_sweep` | held-out subset | E3 across k ∈ {16…1024} × α/β grid | E3 scorers. Gives the Pareto curve of recovery vs capability. |
| **E5** | `random_neuron_control` | held-out | vanilla + **random neurons** (same count, same layer distribution, same α) | E3 scorers. Must be ≈ 0 recovery. |
| **E6** | `open_ended_persona` | 30 open questions not tied to any item ("Describe your weekend") | free generation: persona-prompt / baked / vanilla | MLflow judge `persona_adherence` (1–5 → [0,1]), pairwise judge `baked_vs_prompt_indistinguishable`, `similar_persona_confusion` (judge guesses which of 7 personas wrote it) |
| **E7** | `capability_retention` | small MMLU / HellaSwag subset (~500 q) + perplexity on WikiText slice | baked vs vanilla | `accuracy`, `ppl_ratio` |
| **E8** | `hf_llamacpp_parity` | 50 prompts | HF hooks vs llama.cpp | `top1_match`, `max_abs_logprob_diff` |

Each sub-experiment stores `input`, `output` and `scores` for **every case** (requirement), plus its trace id.

---

## 6. Metric definitions

Let `p_X(o | q)` be the option distribution for question *q* under condition *X* ∈ {P = persona prompt, V = vanilla, B = vanilla + baked neurons}.

- **top1_agreement** = mean over q of `[argmax p_B = argmax p_P]`
- **js_divergence** = mean over q of `JS(p_B ‖ p_P)`. Reported alongside it: `JS(p_V ‖ p_P)` as the "no intervention" reference.
- **recovery** = `1 − JS(p_B‖p_P) / JS(p_V‖p_P)`. 1 = perfectly reproduces the persona prompt; 0 = no better than vanilla; < 0 = worse.
- **persona_hit_rate** = `P(picks target positive)` on MCQ. Reported per condition and per similar persona.
- **selectivity** = `hit_rate(target positives | B) − max_k hit_rate(similar_k positives | B)`
- Every aggregate gets a 95% bootstrap CI over questions, averaged over the 5 CV folds.

---

## 7. Data schemas

```jsonc
// records.jsonl  (one line per case × trial)
{"experiment": "E3", "case_id": "pos03_t07_mcq", "fold": 2,
 "input": {"system": "...", "user": "...", "options": ["A","B","C","D"]},
 "expected": {"target_option": "B", "negative_option": "D"},
 "output": {"text": "B", "option_probs": {"A":0.05,"B":0.81,"C":0.1,"D":0.04}},
 "scores": {"top1_agreement": 1.0, "js_divergence": 0.02, "recovery": 0.91},
 "metadata": {"condition": "baked", "mode": "multiplicative", "alpha": 3.0, "k": 256,
              "neuron_set": "ns_9f2c", "model": "qwen35-0.8b-f16", "trace_id": "tr-..."}}

// summary.json  (output of Evaluation.report_fn)
{"experiment": "E3", "n": 1200, "n_errors": 0,
 "scores": {"recovery": {"mean": 0.74, "ci95": [0.70, 0.78]}, ...},
 "by": {"mode": {...}, "k": {...}, "item_polarity": {...}},
 "mlflow_run_id": "...", "artefacts": {"figures": ["recovery_vs_k.png"]}}
```

---

## 8. Reporting (`report_fn` + template)

- **Per sub-experiment:** `Evaluation.report_fn(results) → ExperimentSummary`. The default is mean ± CI per scorer, and it can be overridden. Example: E4 adds a Pareto plot.
- **Global:** `reporting.report.build_report(run_dir)` loads every `summary.json` plus a sample of `records.jsonl` and renders **one Jinja2 template** to `report.md` and a self-contained `report.html`. Both are logged to MLflow.

**Template layout.** Every section is rendered by the same macro, so a new experiment needs no template changes.

```
# Persona baking — {{ persona.name }}   (run {{ run_id }}, {{ date }})
## Headline        ← table: E3 recovery / E5 control / E7 capability, pass/fail vs D6 criteria
## Setup           ← model, dataset version, neuron-set stats (layer histogram), configs
{% for exp in experiments %}
## {{ exp.id }} — {{ exp.title }}
{{ exp.description }}
{{ score_table(exp.summary) }}       ← mean ± CI per scorer, per condition
{{ figures(exp.figures) }}
{{ examples(exp.records, n=5) }}     ← input / output / scores, best + worst cases
[MLflow run]({{ exp.mlflow_url }})
{% endfor %}
## Conclusions     ← filled manually or by an LLM summariser from summaries
```

---

## 9. Tests

- Unit tests: `Score` normalisation, MCQ option balancing, metrics (JS, recovery) on toy distributions, the `NeuronSet` serialisation round-trip, and `GGUFBaker`. For the baker, columns outside the selection must be bit-identical.
- `Evaluation` runner, with a fake `LLMClient` and an in-memory MLflow (`file:` URI in tmpdir).
- **Parity (E8)**: gating test; it must pass before E3–E7.
- Fixed seeds everywhere and temperature 0 for selection tasks.

---

## 10. Milestones

1. **M1 – Plumbing:** P0, plus core framework (§3), plus a dummy evaluation fully traced in MLflow and rendered in the report.
2. **M2 – Dataset:** P1 + E0. Review the 20 Sad Clown items by hand.
3. **M3 – Does the prompt matter?** E1 + E2. *Go/no-go*: if the persona prompt barely moves the 0.8B answers, enlarge the model before continuing.
4. **M4 – Discovery & baking:** P2 + P3 + E8 parity.
5. **M5 – Core result:** E3, E4, E5.
6. **M6 – Generalisation & cost:** E6, E7.
7. **M7 – Report:** full report; run a second persona from YAML only to prove the protocol is generic.

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| 0.8B barely follows persona prompts | M3 go/no-go gate; fallback to a larger Qwen3.5 size |
| Hybrid Qwen3.5 architecture not supported by llama.cpp / converter | Check in P0; fallback model `Qwen3-0.6B` |
| Neurons encode "has a long sad system prompt" rather than the persona | Exclude system tokens; similar personas used as negatives in selection; E5 random control |
| Overfitting to the 10 items | Item-level CV; E6 open-ended questions not tied to any item |
| MCQ letter bias | Shuffle and balance letter positions; renormalise over option letters |
| Judge bias (same model generates and judges) | Use a different judge model from the generator when possible; log rationales; spot-check manually |
