"""E1 prompt_effect_baseline and E2 similar_persona_crosstalk."""
from __future__ import annotations
import numpy as np
from ..core import Evaluation
from ..core.registry import register
from ..core.evaluation import stat
from .common import prompts_as_cases, ArmScorer


class _PromptEffect(Evaluation):
    arms: list[str] = []

    def __init__(self, ctx_shared: dict):
        s = ctx_shared
        self.ds, self.backend, self.persona, self.sims = s["dataset"], s["plain_backend"], s["persona"], s["similar"]
        self.vanilla = s["vanilla_system"]
        self.systems = {"P": self.persona.system_prompt, "V": self.vanilla, **{f"S_{x.id}": x.system_prompt for x in self.sims}}

    def data(self):
        return prompts_as_cases(self.ds.prompts)

    def task(self, input, hooks):
        p = input["prompt"]
        probs = {a: self.backend.probs(self.systems[a], p["user"], p["options"]).tolist() for a in self.arms}
        return {"options": p["options"], "probs": probs}

    def group_keys(self):
        return ["kind", "polarity"]


@register("E1")
class PromptEffectBaseline(_PromptEffect):
    name, title = "prompt_effect_baseline", "Does the persona system prompt move the 0.8B model's answers?"
    description = ("Qwen answers the MCQ and yes/no prompts under the persona system prompt (P) and the vanilla one (V). "
                   "Go/no-go: P must pick the persona-consistent option clearly more often than V.")
    arms = ["P", "V"]

    def scorers(self):
        return [ArmScorer(a, k) for a in self.arms for k in ("picks_target", "p_target", "rejects_negative", "avoids_similar")]


@register("E2")
class SimilarPersonaCrosstalk(_PromptEffect):
    name, title = "similar_persona_crosstalk", "Are the positives selective for Qwen too (similar personas as system prompt)?"
    description = "Same prompts with each of the 6 similar personas as system prompt; a selective item should be picked mostly under the target persona."

    def __init__(self, s):
        super().__init__(s)
        self.arms = ["P", "V"] + [f"S_{x.id}" for x in self.sims]

    def scorers(self):
        return [ArmScorer(a, k) for a in self.arms for k in ("picks_target", "p_target", "avoids_similar")]

    def report_fn(self, results):
        s = super().report_fn(results)
        # selectivity on MCQ: target-hit rate of P minus max over similar personas' system prompts
        ok = [r for r in results if not r.error and r.metadata["kind"] == "mcq"]
        hit = {a: float(np.mean([r.scores[f"{a}/picks_target"] for r in ok])) for a in self.arms}
        s.extra["mcq_target_hit_rate"] = hit
        s.extra["selectivity_P_minus_best_similar"] = hit["P"] - max(v for k, v in hit.items() if k.startswith("S_"))
        return s
