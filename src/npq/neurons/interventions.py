from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import torch
from .neuron_set import NeuronSet
from .recorder import site_projs


class Intervention(ABC):
    mode: str

    def __init__(self, ns: NeuronSet, strength: float):
        self.ns, self.strength, self._hs = ns, strength, []

    @abstractmethod
    def _hook_for_layer(self, layer: int, idx: torch.Tensor, dev, dtype): ...

    def attach(self, model):
        mods = {st: site_projs(model, st) for st in set(self.ns.sites)}
        by: dict[tuple[str, int], list[int]] = {}
        for j, (st, l) in enumerate(zip(self.ns.sites, self.ns.layers)):
            by.setdefault((st, l), []).append(j)
        p = next(model.parameters())
        for (st, l), js in by.items():
            idx = torch.tensor([self.ns.idx[j] for j in js], device=p.device)
            self._hs.append(mods[st][l].register_forward_pre_hook(self._hook_for_layer(l, js, idx, p.device, p.dtype)))
        return self

    def detach(self):
        for h in self._hs:
            h.remove()
        self._hs = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.detach()


class Multiplicative(Intervention):
    """h_i <- alpha**dir_i * h_i  (dir_i=+1 amplify neurons the persona drives harder, -1 attenuate the others)."""
    mode = "multiplicative"

    def factors(self) -> np.ndarray:
        return self.strength ** (self.ns.w * self.ns.direction)

    def _hook_for_layer(self, layer, js, idx, dev, dtype):
        f = torch.tensor(self.factors()[js], device=dev, dtype=dtype)

        def hook(mod, args):
            x = args[0].clone()
            x[..., idx] = x[..., idx] * f
            return (x,)
        return hook


class Additive(Intervention):
    """h_i <- h_i + beta * (mu_persona - mu_vanilla)_i  (constant shift; equals a residual control vector)."""
    mode = "additive"

    def _hook_for_layer(self, layer, js, idx, dev, dtype):
        d = torch.tensor(self.ns.delta[js] * self.ns.w[js] * self.strength, device=dev, dtype=dtype)

        def hook(mod, args):
            x = args[0].clone()
            x[..., idx] = x[..., idx] + d
            return (x,)
        return hook


class Clamp(Intervention):
    """"Always on": h_i <- (1-g_i) h_i + g_i * mu_persona_i at every position (g_i = strength * w_i, <= 1). The neuron is pulled toward the
    activation level it has under the persona prompt regardless of the input. Not expressible in a GGUF (HF engine only)."""
    mode = "clamp"

    def _hook_for_layer(self, layer, js, idx, dev, dtype):
        g = torch.tensor(np.clip(self.ns.w[js] * self.strength, 0, 1), device=dev, dtype=dtype)
        mu = torch.tensor(np.array(self.ns.mu_persona)[js], device=dev, dtype=dtype)

        def hook(mod, args):
            x = args[0].clone()
            x[..., idx] = (1 - g) * x[..., idx] + g * mu
            return (x,)
        return hook


INTERVENTIONS = {"clamp": Clamp, "multiplicative": Multiplicative, "additive": Additive}
