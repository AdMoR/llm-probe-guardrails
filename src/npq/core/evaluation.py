from __future__ import annotations
import json, os, time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .scorer import Scorer, to_mlflow_scorer
from .types import CaseResult, EvalCase, ExperimentSummary, ScoreStat


def bootstrap_ci(x: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x.mean()), float(x.mean())) if len(x) else (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def stat(vals: list) -> ScoreStat:
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], float)
    if len(v) == 0:
        return ScoreStat(mean=None, n=0)
    return ScoreStat(mean=float(v.mean()), ci95=bootstrap_ci(v), n=len(v))


class TaskHooks:
    """Mirror of Braintrust hooks: attach metadata / open child spans from inside `task`."""
    def __init__(self, case: EvalCase):
        self.case, self.metadata = case, dict(case.metadata)

    def span(self, name: str, span_type: str = "TOOL"):
        import mlflow
        return mlflow.start_span(name=name, span_type=span_type)


@dataclass
class RunContext:
    run_dir: Path
    persona: str
    mlflow_params: dict[str, Any] = field(default_factory=dict)  # model hash, neuron-set hash, alpha...
    use_mlflow: bool = True
    max_workers: int = 1
    shared: dict[str, Any] = field(default_factory=dict)  # components (clients, datasets, neuron sets)


class Evaluation(ABC):
    id: str = ""
    name: str = ""
    title: str = ""
    description: str = ""
    trial_count: int = 1

    @abstractmethod
    def data(self) -> Iterable[EvalCase]: ...

    @abstractmethod
    def task(self, input: Any, hooks: TaskHooks) -> Any: ...

    def scorers(self) -> list[Scorer]:
        return []

    def group_keys(self) -> list[str]:
        """metadata keys used for the `by` breakdown in the default summary."""
        return []

    def report_fn(self, results: list[CaseResult]) -> ExperimentSummary:
        ok = [r for r in results if r.error is None]
        names = sorted({k for r in ok for k in r.scores})
        s = ExperimentSummary(experiment=self.id or self.name, n=len(results), n_errors=len(results) - len(ok))
        for n in names:
            s.scores[n] = stat([r.scores.get(n) for r in ok])
        for key in self.group_keys():
            groups = defaultdict(list)
            for r in ok:
                groups[str(r.metadata.get(key))].append(r)
            s.by[key] = {g: {n: stat([r.scores.get(n) for r in rs]) for n in names} for g, rs in groups.items()}
        return s

    def figures(self, results: list[CaseResult], out_dir: Path) -> list[str]:
        return []

    # ------------------------------------------------------------------ final
    def run(self, ctx: RunContext) -> ExperimentSummary:
        out_dir = ctx.run_dir / (self.id or self.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        cases = list(self.data())
        scorers = self.scorers()
        sink: dict = {}
        outputs: dict[str, Any] = {}
        errors: dict[str, str] = {}
        traces: dict[str, str] = {}
        t0 = time.time()

        def run_task(case: EvalCase, trial: int):
            hooks = TaskHooks(case)
            try:
                out = self.task(case.input, hooks)
                return out, hooks.metadata, None
            except Exception as e:  # recorded per case
                return None, hooks.metadata, f"{type(e).__name__}: {e}"

        if ctx.use_mlflow:
            summary = self._run_mlflow(ctx, cases, scorers, sink, outputs, errors, traces, run_task)
        else:
            summary = None
        results: list[CaseResult] = []
        if ctx.use_mlflow:
            for case in cases:
                for trial in range(self.trial_count):
                    k = (case.id, trial)
                    results.append(CaseResult(
                        experiment=self.id, case_id=case.id, trial=trial, input=case.input, expected=case.expected,
                        output=outputs.get(k), scores=sink.get((case.id, trial), {}),
                        metadata=sink.get(("meta", case.id, trial), case.metadata), error=errors.get(k),
                        trace_id=traces.get(k)))
        else:
            for case in cases:
                for trial in range(self.trial_count):
                    out, meta, err = run_task(case, trial)
                    sc = {}
                    if err is None:
                        for s in scorers:
                            try:
                                from .types import Score
                                v = Score.coerce(s.name, s(case.input, out, case.expected, meta))
                                sc[s.name] = None if v is None else v.score
                            except Exception as e:
                                err = f"scorer {s.name}: {e}"
                    results.append(CaseResult(experiment=self.id, case_id=case.id, trial=trial, input=case.input,
                                              expected=case.expected, output=out, scores=sc, metadata=meta, error=err))
        summary = self.report_fn(results)
        summary.extra["runtime_s"] = round(time.time() - t0, 1)
        figs = self.figures(results, out_dir)
        summary.artefacts = {"figures": figs}
        with open(out_dir / "records.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r.model_dump(), default=_jsonable) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary.model_dump(), indent=1, default=_jsonable))
        if True:
            import mlflow
            if mlflow.active_run():
                summary.mlflow_run_id = mlflow.active_run().info.run_id
                (out_dir / "summary.json").write_text(json.dumps(summary.model_dump(), indent=1, default=_jsonable))
                mlflow.log_artifacts(str(out_dir), artifact_path=self.id)
                for n, st in summary.scores.items():
                    if st.mean is not None:
                        mlflow.log_metric(f"{self.id}.{n}", st.mean)
        return summary

    def _run_mlflow(self, ctx, cases, scorers, sink, outputs, errors, traces, run_task):
        import mlflow
        from mlflow.entities import SpanType
        os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", str(ctx.max_workers))
        by_id = {c.id: c for c in cases}
        trial_counter: dict[str, int] = defaultdict(int)

        @mlflow.trace(name=f"{self.id}.task", span_type=SpanType.CHAT_MODEL)
        def predict(__case_id__: str, input=None, **_):
            case = by_id[__case_id__]
            trial = trial_counter[__case_id__]
            trial_counter[__case_id__] += 1
            out, meta, err = run_task(case, trial)
            outputs[(case.id, trial)] = out
            sink[("meta", case.id, trial)] = meta
            sink[("meta", case.id)] = meta
            if err:
                errors[(case.id, trial)] = err
                raise RuntimeError(err)
            sp = mlflow.get_current_active_span()
            if sp is not None:
                sp.set_attributes({k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))})
                traces[(case.id, trial)] = sp.request_id
            return out

        wrapped = [to_mlflow_scorer(s, sink) for s in scorers]
        data = []
        for c in cases:
            for t in range(self.trial_count):
                row = {"inputs": {"__case_id__": c.id, "input": c.input}}
                if c.expected is not None:
                    row["expectations"] = {"expected": c.expected}
                data.append(row)
        # one sink slot per (case, trial): scorers write sink[case_id]; remap after the run
        res = mlflow.genai.evaluate(data=data, predict_fn=predict, scorers=wrapped)
        # scorer sink is keyed by case id only (last trial wins); copy into (case, trial) keys
        for c in cases:
            for t in range(self.trial_count):
                sink[(c.id, t)] = dict(sink.get(c.id, {}))
        return res


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)
