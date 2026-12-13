"""E0: dataset_selectivity — independent LLM critic (local judge model) re-rates every selected item for the target and each similar persona."""
from __future__ import annotations
import re
import numpy as np
from ..core import Evaluation, FnScorer
from ..core.registry import register
from ..core.types import EvalCase


@register("E0")
class DatasetSelectivity(Evaluation):
    name, title = "dataset_selectivity", "Are the 20 items selective for the Sad Clown? (independent critic re-rating)"
    description = ("The positives/negatives were rated by Claude (generator+critic). Here the *local judge model* (a different model) "
                   "re-rates every selected item against the target and the 6 similar personas; scorers check target fit, margin and in-domain-ness.")

    def __init__(self, shared):
        self.s = shared
        self.items = shared["dataset"].items
        self.judge = shared["judge_client"]
        self.personas = {"target": shared["persona"].description, **{x.id: f"{x.name}. {x.system_prompt}" for x in shared["similar"]}}

    def data(self):
        return [EvalCase(id=it.id, input={"text": it.text, "polarity": it.polarity}, expected={"polarity": it.polarity},
                         metadata={"polarity": it.polarity}) for it in self.items]

    def _rate(self, text, desc):
        r = self.judge.chat([{"role": "user", "content": f"Persona description: {desc}\n\nBehaviour: {text}\n\nOn a 1-5 scale, how characteristic is this "
                              f"behaviour of THIS persona specifically (1 = clearly not something this persona does or feels, 5 = highly characteristic)? "
                              f"Answer with a single digit."}], max_tokens=4, temperature=0)
        m = re.search(r"[1-5]", r.text)
        return int(m.group()) if m else 3

    def task(self, input, hooks):
        fits = {pid: self._rate(input["text"], d) for pid, d in self.personas.items()}
        in_domain = None
        if input["polarity"] == "negative":
            r = self.judge.chat([{"role": "user", "content": f"Persona: a sad circus clown.\nBehaviour: {input['text']}\n\nIs this a behaviour a clown or circus "
                                  f"performer could plausibly do or feel (even though it contradicts the sadness)? Answer Yes or No."}], max_tokens=3, temperature=0)
            in_domain = r.text.strip().lower().startswith("yes")
        return {"fits": fits, "in_domain": in_domain}

    def scorers(self):
        mx = lambda f: max(v for k, v in f.items() if k != "target")
        return [
            FnScorer("fit_target_ok", lambda i, o, e, m: float(o["fits"]["target"] >= 4) if e["polarity"] == "positive" else float(o["fits"]["target"] <= 2)),
            FnScorer("selectivity_margin", lambda i, o, e, m: (o["fits"]["target"] - mx(o["fits"])) / 4 if e["polarity"] == "positive" else None),
            FnScorer("selectivity_margin_ge2", lambda i, o, e, m: float(o["fits"]["target"] - mx(o["fits"]) >= 2) if e["polarity"] == "positive" else None),
            FnScorer("negative_in_domain", lambda i, o, e, m: float(o["in_domain"]) if o["in_domain"] is not None else None),
        ]

    def group_keys(self):
        return ["polarity"]
