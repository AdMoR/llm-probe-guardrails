"""LLM-judge scorers. Use `mlflow.genai.judges.make_judge` (judge = local llama-server model); fall back to plain chat if that fails."""
from __future__ import annotations
import re
from ..core.scorer import Scorer
from ..core.types import Score


class MlflowJudgeScorer(Scorer):
    """Wraps a make_judge judge; `fmt(input, output, expected, metadata) -> dict(inputs=, outputs=)`; `to_score(value) -> float|None`."""

    def __init__(self, name, instructions, judge_url, fmt, to_score, value_type=int):
        from mlflow.genai.judges import make_judge
        self.name, self.fmt, self.to_score = name, fmt, to_score
        self.judge = make_judge(name=name, instructions=instructions, model="openai:/judge", base_url=judge_url,
                                feedback_value_type=value_type, inference_params={"temperature": 0.0}, model_api="chat_completions")

    def __call__(self, input, output, expected, metadata):
        fb = self.judge(**self.fmt(input, output, expected, metadata))
        sc = self.to_score(fb.value, metadata)
        return Score(name=self.name, score=sc, rationale=fb.rationale, metadata={"raw": str(fb.value)})


class ChatJudgeScorer(Scorer):
    """Fallback judge with the same prompt, parsed from plain chat."""

    def __init__(self, name, prompt_fn, client, parse, to_score):
        self.name, self.prompt_fn, self.client, self.parse, self.to_score = name, prompt_fn, client, parse, to_score

    def __call__(self, input, output, expected, metadata):
        r = self.client.chat([{"role": "user", "content": self.prompt_fn(input, output, expected, metadata)}], max_tokens=200, temperature=0)
        v = self.parse(r.text)
        return Score(name=self.name, score=self.to_score(v, metadata), rationale=r.text[:300], metadata={"raw": str(v)})
