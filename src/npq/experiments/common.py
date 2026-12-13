from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Callable
import numpy as np
from ..core import Evaluation, FnScorer, Scorer
from ..core.metrics import js_div, agg_recovery
from ..core.types import EvalCase, CaseResult, ExperimentSummary
from ..core.evaluation import stat


def prompts_as_cases(prompts, prefix="", extra_meta=None, group=None):
    cases = []
    for p in prompts:
        md = {"kind": p.kind, "polarity": p.polarity, "fold": p.fold, "item": p.item_id, **(extra_meta or {})}
        cases.append(EvalCase(id=f"{prefix}{p.id}", input={"prompt": asdict(p), "group": group},
                              expected={"target": p.target_option, "negative": p.negative_option, "similar": p.similar_options},
                              metadata=md))
    return cases


def argmax_opt(probs, options):
    return options[int(np.argmax(probs))]


class ArmScorer(Scorer):
    """Per-arm behavioural scorers on option distributions. output = {"options": [...], "probs": {arm: [...]}}"""

    def __init__(self, arm: str, kind: str):
        self.arm, self.kind, self.name = arm, kind, f"{arm}/{kind}"

    def __call__(self, input, output, expected, metadata):
        o = output["options"]; p = np.array(output["probs"][self.arm])
        if self.kind == "picks_target":        # persona-consistent answer (positive: yes / mcq target; negative: no)
            return float(argmax_opt(p, o) == expected["target"])
        if self.kind == "p_target":
            return float(p[o.index(expected["target"])])
        if self.kind == "rejects_negative":
            return None if expected["negative"] is None else float(argmax_opt(p, o) != expected["negative"])
        if self.kind == "avoids_similar":
            return None if not expected["similar"] else float(argmax_opt(p, o) not in expected["similar"])
        if self.kind == "picks_similar":
            return None if not expected["similar"] else float(argmax_opt(p, o) in expected["similar"])
        raise KeyError(self.kind)


class AgreementScorer(Scorer):
    """Compare arm B (intervened) with arm P (persona prompt), reference V (vanilla)."""

    def __init__(self, kind: str, b="B", p="P", v="V"):
        self.kind, self.b, self.p, self.v, self.name = kind, b, p, v, kind

    def __call__(self, input, output, expected, metadata):
        pr = {k: np.array(v) for k, v in output["probs"].items()}
        o = output["options"]
        if self.kind == "top1_agreement":
            return float(np.argmax(pr[self.b]) == np.argmax(pr[self.p]))
        if self.kind == "top1_agreement_vanilla":
            return float(np.argmax(pr[self.v]) == np.argmax(pr[self.p]))
        if self.kind == "js_divergence":
            return js_div(pr[self.b], pr[self.p])
        if self.kind == "js_vanilla_ref":
            return js_div(pr[self.v], pr[self.p])
        if self.kind == "recovery":
            jv = js_div(pr[self.v], pr[self.p])
            return None if jv < 1e-3 else float(np.clip(1 - js_div(pr[self.b], pr[self.p]) / jv, -1, 1))
        raise KeyError(self.kind)


def group_recovery(results: list[CaseResult], keys: list[str]) -> dict[str, dict]:
    """Aggregate recovery = 1 - mean JS(B,P) / mean JS(V,P), per group, averaged over folds (ratio per fold, then mean)."""
    out: dict[str, dict] = {}
    groups: dict[tuple, list[CaseResult]] = {}
    for r in results:
        if r.error:
            continue
        groups.setdefault(tuple(r.metadata.get(k) for k in keys), []).append(r)
    for g, rs in groups.items():
        per_fold = {}
        for r in rs:
            per_fold.setdefault(r.metadata.get("fold"), []).append(r)
        recs = [agg_recovery([x.scores["js_divergence"] for x in fr], [x.scores["js_vanilla_ref"] for x in fr])
                for fr in per_fold.values()]
        recs = [x for x in recs if not np.isnan(x)]
        out["|".join(map(str, g))] = {
            "recovery": float(np.mean(recs)) if recs else None, "n_folds": len(recs),
            "recovery_pooled": agg_recovery([x.scores["js_divergence"] for x in rs], [x.scores["js_vanilla_ref"] for x in rs]),
            "top1_agreement": float(np.mean([x.scores["top1_agreement"] for x in rs])),
            "top1_agreement_vanilla": float(np.mean([x.scores["top1_agreement_vanilla"] for x in rs])),
            "js_bp": float(np.mean([x.scores["js_divergence"] for x in rs])),
            "js_vp": float(np.mean([x.scores["js_vanilla_ref"] for x in rs])), "n": len(rs)}
    return out
