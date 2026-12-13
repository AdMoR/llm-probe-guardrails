from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from .neuron_set import NeuronSet


class NeuronSelector(ABC):
    name: str

    @abstractmethod
    def scores(self, acts: dict[str, np.ndarray]) -> np.ndarray:
        """acts: condition -> [N, L, I] pooled activations (same prompts across conditions).
        Conditions: 'persona', 'vanilla', 'sim:<id>'. Returns [L, I] scores, higher = better."""

    def prepare(self, acts):
        """-> (scores [L,I], mu_persona [L,I], mu_vanilla [L,I]); expensive part, cacheable across k."""
        return (self.scores(acts), acts["persona"].astype(np.float32).mean(0), acts["vanilla"].astype(np.float32).mean(0))

    @staticmethod
    def top_k(prep, k: int, persona: str, name: str, fold: int = -1, exclude_layers=()) -> NeuronSet:
        s, mp, mv = prep
        if exclude_layers:
            s = s.copy(); s[list(exclude_layers)] = -np.inf
        top = np.argsort(-s.ravel())[:k]
        L, I = np.unravel_index(top, s.shape)
        return NeuronSet(persona, name, k, L.tolist(), I.tolist(), mp[L, I].tolist(), mv[L, I].tolist(), s[L, I].tolist(), fold)

    def select(self, acts, k, persona, fold=-1) -> NeuronSet:
        return self.top_k(self.prepare(acts), k, persona, self.name, fold)


def _paired_d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a.astype(np.float32) - b.astype(np.float32)
    return d.mean(0) / (d.std(0, ddof=1) + 1e-6)


class EffectSizeSelector(NeuronSelector):
    """score = |d(persona,vanilla)| - lambda * max_k [ d(sim_k,vanilla) in the same direction ]_+ (paired Cohen's d)."""
    name = "effect_size"

    def __init__(self, lam: float = 1.0):
        self.lam = lam

    def scores(self, acts):
        dp = _paired_d(acts["persona"], acts["vanilla"])
        sims = [k for k in acts if k.startswith("sim:")]
        pen = np.zeros_like(dp)
        if sims:
            ds = np.stack([_paired_d(acts[k], acts["vanilla"]) for k in sims])
            pen = np.maximum(ds * np.sign(dp)[None], 0).max(0)
        return np.abs(dp) - self.lam * pen


class LAPESelector(NeuronSelector):
    """Language-Activation-Probability-Entropy adapted to personas: P(neuron active) per condition,
    low entropy across conditions = condition-specific; keep neurons whose max is the persona."""
    name = "lape"

    def scores(self, acts):
        conds = ["persona", "vanilla"] + [k for k in acts if k.startswith("sim:")]
        p = np.stack([(acts[c].astype(np.float32) > 0).mean(0) for c in conds])  # [C,L,I]
        q = p / (p.sum(0, keepdims=True) + 1e-9)
        ent = -(q * np.log(q + 1e-9)).sum(0)
        specific = (p.argmax(0) == 0).astype(np.float32)
        gap = p[0] - p[1:].max(0)
        return specific * (-ent + np.log(len(conds))) * np.maximum(gap, 0)


class ProbeSelector(NeuronSelector):
    """L1 logistic probe persona vs rest; score = |coef| (features standardised)."""
    name = "probe"

    def __init__(self, C: float = 0.05):
        self.C = C

    def scores(self, acts):
        from sklearn.linear_model import LogisticRegression
        conds = list(acts)
        X = np.concatenate([acts[c].reshape(len(acts[c]), -1).astype(np.float32) for c in conds])
        y = np.concatenate([np.full(len(acts[c]), c == "persona") for c in conds])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=self.C, class_weight="balanced", max_iter=200)
        clf.fit((X - mu) / sd, y)
        shape = acts["persona"].shape[1:]
        return np.abs(clf.coef_[0]).reshape(shape)


SELECTORS = {"effect_size": EffectSizeSelector, "lape": LAPESelector, "probe": ProbeSelector}
