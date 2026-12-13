from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
import numpy as np
from ..util import chash


@dataclass
class NeuronSet:
    """Selected MLP neurons. A neuron (layer, idx) is coordinate `idx` of the input of down_proj at `layer`.
    mu_persona / mu_vanilla: mean pooled activation under each condition (on the discovery prompts)."""
    persona: str
    selector: str
    k: int
    layers: list[int]
    idx: list[int]
    mu_persona: list[float]
    mu_vanilla: list[float]
    score: list[float]
    fold: int = -1
    meta: dict = field(default_factory=dict)
    weight: list[float] | None = None   # per-neuron strength multiplier (union of axes with different strengths); None = all 1
    site: list[str] | None = None       # per-neuron site: "mlp" (input of down_proj) | "attn" (input of o_proj / linear-attn out_proj); None = all mlp

    @property
    def id(self) -> str:
        return "ns_" + chash([self.persona, self.selector, self.k, self.fold, self.layers, self.idx] + ([self.weight] if self.weight is not None else []) + ([self.site] if self.site is not None else []))

    @property
    def sites(self) -> list[str]:
        return ["mlp"] * len(self.layers) if self.site is None else self.site

    @property
    def w(self) -> np.ndarray:
        """multiplicative: factor = strength ** (w * direction); additive: shift = strength * w * delta."""
        return np.ones(len(self.layers)) if self.weight is None else np.array(self.weight)

    @property
    def delta(self) -> np.ndarray:
        return np.array(self.mu_persona) - np.array(self.mu_vanilla)

    @property
    def direction(self) -> np.ndarray:
        """+1: persona activates the neuron *more strongly* (|mu_p| > |mu_v|) -> amplify; -1: attenuate."""
        return np.where(np.abs(self.mu_persona) >= np.abs(self.mu_vanilla), 1.0, -1.0)

    @classmethod
    def union(cls, name: str, parts: list[tuple["NeuronSet", float]], mode: str, ref: float) -> "NeuronSet":
        """Union of sets (axes and/or sites), each with its own strength s_j; the group strength passed to the intervention must be `ref`.
        multiplicative: w = ln(s_j)/ln(ref). additive / clamp: w = s_j/ref. A neuron in several sets keeps the entry of the
        highest-|w|*score part (multiplicative, clamp) or sums the shifts (additive)."""
        ent: dict[tuple[str, int, int], list] = {}
        for ns, s in parts:
            w = (np.log(s) / np.log(ref)) if mode == "multiplicative" else s / ref
            for j, (st, l, i) in enumerate(zip(ns.sites, ns.layers, ns.idx)):
                e = [ns.mu_persona[j], ns.mu_vanilla[j], ns.score[j], float(w)]
                key = (st, l, i)
                if key not in ent:
                    ent[key] = e
                elif mode == "additive":
                    o = ent[key]
                    total = o[3] * (o[0] - o[1]) + e[3] * (e[0] - e[1])   # summed shift, expressed with the first entry's weight
                    o[0] = o[1] + total / o[3]
                elif abs(e[3]) * e[2] > abs(ent[key][3]) * ent[key][2]:
                    ent[key] = e
        keys = sorted(ent)
        site = [k[0] for k in keys]
        return cls(name, "union", len(keys), [k[1] for k in keys], [k[2] for k in keys], [ent[k][0] for k in keys],
                   [ent[k][1] for k in keys], [ent[k][2] for k in keys], -1,
                   {"parts": [(p.selector, p.k, float(s)) for p, s in parts], "ref": ref,
                    "n_overlap": sum(len(p.layers) for p, _ in parts) - len(keys)}, [ent[k][3] for k in keys],
                   None if all(x == "mlp" for x in site) else site)

    def layer_histogram(self, n_layers: int) -> list[int]:
        return np.bincount(self.layers, minlength=n_layers).tolist()

    def to_json(self, path):
        d = asdict(self); d["id"] = self.id
        json.dump(d, open(path, "w"))

    @classmethod
    def from_json(cls, path) -> "NeuronSet":
        d = json.load(open(path)); d.pop("id", None)
        return cls(**d)

    def random_like(self, widths: dict[str, int] | int, seed: int) -> "NeuronSet":
        """Same count and same per-(site, layer) distribution, random indices; mu/weights copied so the intervention magnitude matches.
        widths: neurons per layer for each site, e.g. {"mlp": 3584, "attn": 2048} (an int means mlp only)."""
        if isinstance(widths, int):
            widths = {"mlp": widths}
        rng = np.random.default_rng(seed)
        sites = self.sites
        order = sorted(range(len(self.layers)), key=lambda j: (sites[j], self.layers[j]))   # stable
        layers, idx, site_out, src = [], [], [], []
        for (st, l) in sorted({(sites[j], self.layers[j]) for j in range(len(self.layers))}):
            js = [j for j in order if sites[j] == st and self.layers[j] == l]
            layers += [l] * len(js); site_out += [st] * len(js); src += js
            idx += rng.choice(widths[st], len(js), replace=False).tolist()
        return NeuronSet(self.persona, f"random({self.selector})", self.k, layers, idx,
                         [self.mu_persona[j] for j in src], [self.mu_vanilla[j] for j in src], [0.0] * len(layers), self.fold,
                         {"seed": seed}, None if self.weight is None else [self.weight[j] for j in src],
                         None if all(x == "mlp" for x in site_out) else site_out)
