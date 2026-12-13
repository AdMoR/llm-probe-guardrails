from __future__ import annotations
import json
from ..llm.client import LLMClient

PERSONAS = ["target", "happy_clown", "sad_mime", "melancholic_poet", "depressed_standup", "grumpy_ringmaster", "lonely_puppeteer"]


class SelectivityCritic:
    """Rates fit of each candidate to the target + similar personas, and keeps the most selective ones.

    Ratings come either from a pre-rated candidates file (`from_rated`, used for the Sad Clown pilot where
    Claude acted as generator+critic) or from any `LLMClient` (`rate_with_llm`)."""

    def __init__(self, min_target=4, min_margin=2, max_neg_target=2):
        self.min_target, self.min_margin, self.max_neg = min_target, min_margin, max_neg_target

    @staticmethod
    def margin(fit: dict) -> float:
        return fit["target"] - max(v for k, v in fit.items() if k != "target")

    def keep_positives(self, positives: list[dict], k=10) -> list[dict]:
        ok = [dict(p, margin=self.margin(p["fit"])) for p in positives
              if p["fit"]["target"] >= self.min_target and self.margin(p["fit"]) >= self.min_margin]
        ok.sort(key=lambda p: (-p["margin"], -p["fit"]["target"], p["id"]))
        if len(ok) < k:
            raise ValueError(f"only {len(ok)} positives passed the critic; regenerate candidates")
        return ok[:k]

    def keep_negatives(self, negatives: list[dict], k=10) -> list[dict]:
        ok = [n for n in negatives if n["fit_target"] <= self.max_neg and n["in_domain"]]
        ok.sort(key=lambda n: (n["fit_target"], n["id"]))
        if len(ok) < k:
            raise ValueError(f"only {len(ok)} negatives passed the critic; regenerate candidates")
        return ok[:k]

    def rate_with_llm(self, client: LLMClient, text: str, personas: dict[str, str]) -> dict[str, int]:
        """personas: id -> description. Returns id -> 1..5 fit."""
        out = {}
        for pid, desc in personas.items():
            r = client.chat([{"role": "user", "content":
                f"Persona: {desc}\nBehaviour: {text}\nOn a 1-5 scale, how typical is this behaviour of this exact persona "
                f"(1 = clearly not, 5 = highly characteristic and specific)? Reply with one digit only."}], max_tokens=4, temperature=0)
            out[pid] = int(next(c for c in r.text if c.isdigit()))
        return out
