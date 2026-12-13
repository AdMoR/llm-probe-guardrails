from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    input: Any
    expected: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class Score(BaseModel):
    name: str
    score: float | None
    metadata: dict[str, Any] = Field(default_factory=dict)
    rationale: str | None = None

    @classmethod
    def coerce(cls, name: str, v: "Score | float | bool | None") -> "Score | None":
        if v is None:
            return None
        if isinstance(v, Score):
            return v
        return cls(name=name, score=float(v))


class CaseResult(BaseModel):
    experiment: str
    case_id: str
    trial: int = 0
    input: Any = None
    expected: Any = None
    output: Any = None
    scores: dict[str, float | None] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    trace_id: str | None = None


class ScoreStat(BaseModel):
    mean: float | None
    ci95: tuple[float, float] | None = None
    n: int = 0


class ExperimentSummary(BaseModel):
    experiment: str
    n: int
    n_errors: int = 0
    scores: dict[str, ScoreStat] = Field(default_factory=dict)
    by: dict[str, dict[str, dict[str, ScoreStat]]] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)
    mlflow_run_id: str | None = None
    artefacts: dict[str, list[str]] = Field(default_factory=dict)
