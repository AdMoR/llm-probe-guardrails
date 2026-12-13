from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any
from .types import Score


class Scorer(ABC):
    name: str

    @abstractmethod
    def __call__(self, input: Any, output: Any, expected: Any, metadata: dict) -> Score | float | None: ...


class FnScorer(Scorer):
    def __init__(self, name: str, fn):
        self.name, self.fn = name, fn

    def __call__(self, input, output, expected, metadata):
        return self.fn(input, output, expected, metadata)


def to_mlflow_scorer(s: Scorer, sink: dict):
    """Wrap a Scorer as an MLflow `@scorer`; scores are mirrored into `sink[case_id][name]`."""
    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    @scorer(name=s.name)
    def _wrapped(inputs, outputs, expectations):
        cid = inputs["__case_id__"]
        meta = sink.get(("meta", cid), {})
        raw = s(inputs["input"], outputs, expectations.get("expected") if expectations else None, meta)
        sc = Score.coerce(s.name, raw)
        if sc is None:
            sink.setdefault(cid, {})[s.name] = None
            return Feedback(name=s.name, value=None, error="no score")
        sink.setdefault(cid, {})[s.name] = sc.score
        return Feedback(name=s.name, value=sc.score, rationale=sc.rationale, metadata=sc.metadata or None)

    return _wrapped
