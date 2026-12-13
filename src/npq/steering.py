"""Residual-stream steering vectors (difference-in-means) as a baseline for neuron baking.
v_l = mean over tokens of h_l(persona prompt) - h_l(vanilla prompt), h_l = output of decoder layer l, on the *same* tokens.
Applied as h_l += alpha * v_l at a single layer l on the vanilla prompt (HF engine; can also be a llama.cpp control vector)."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
import numpy as np
import torch
from tqdm import tqdm

from .util import chash
from .neurons.recorder import render, shared_start
from .neurons.interventions import Intervention, INTERVENTIONS


def decoder_layers(model) -> list[torch.nn.Module]:
    mods = {}
    for n, m in model.named_modules():
        r = re.search(r"(?:^|\.)layers\.(\d+)$", n)
        if r:
            mods[int(r.group(1))] = m
    return [mods[i] for i in sorted(mods)]


@dataclass
class SteerSet:
    """Duck-types NeuronSet for Group / HFIntervened: `id`, `layers`, `selector`, `persona`."""
    name: str
    vecs: dict[int, np.ndarray]          # layer -> [hidden] (already the raw difference of means)
    selector: str = "steer"
    persona: str = "steer"
    meta: dict = field(default_factory=dict)

    @property
    def layers(self):
        return sorted(self.vecs)

    @property
    def id(self):
        return "sv_" + chash([self.name, self.layers, [float(np.round(v.sum(), 3)) for v in self.vecs.values()]])


class Steer(Intervention):
    mode = "steer"

    def attach(self, model):
        layers = decoder_layers(model)
        p = next(model.parameters())
        for l, v in self.ns.vecs.items():
            vec = torch.tensor(v * self.strength, device=p.device, dtype=p.dtype)

            def hook(mod, args, out, vec=vec):
                if isinstance(out, tuple):
                    return (out[0] + vec,) + tuple(out[1:])
                return out + vec
            self._hs.append(layers[l].register_forward_hook(hook))
        return self

    def _hook_for_layer(self, *a):  # unused
        raise NotImplementedError


INTERVENTIONS["steer"] = Steer


class LayerRecorder:
    """Records the output of every decoder layer (residual stream after layer l) at the tokens after the system block."""

    def __init__(self, model, tok, device="cuda"):
        self.model, self.tok, self.device = model, tok, device
        self.layers = decoder_layers(model)
        self.n = len(self.layers)
        self._buf = {}
        self._hs = [m.register_forward_hook(self._mk(i)) for i, m in enumerate(self.layers)]

    def _mk(self, i):
        def h(mod, args, out):
            self._buf[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return h

    def close(self):
        for h in self._hs:
            h.remove()

    @torch.no_grad()
    def tokens(self, system, user, answer: str | None = None):
        """-> [L, T, H] residuals over the shared tokens (user turn + generation prefix [+ teacher-forced answer])."""
        text = render(self.tok, system, user)
        if answer is not None:
            text = text + answer
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        s = shared_start(self.tok, ids[0].tolist()) if system else 0
        self.model(input_ids=ids)
        return torch.stack([self._buf[i][0, s:] for i in range(self.n)], 0).float()


def fit_generated(rec: LayerRecorder, persona_sys: str, vanilla_sys: str, questions: list[str], answers: list[str]) -> np.ndarray:
    """F1: persona-generated answers teacher-forced under both system prompts -> mean_t (h_P - h_V), per layer. -> [L, H]"""
    acc, n = None, 0
    for q, a in tqdm(list(zip(questions, answers)), desc="fit F1", mininterval=30):
        hp = rec.tokens(persona_sys, q, a); hv = rec.tokens(vanilla_sys, q, a)
        t = min(hp.shape[1], hv.shape[1])
        d = (hp[:, -t:] - hv[:, -t:]).sum(1)          # [L,H]
        acc = d if acc is None else acc + d; n += t
    return (acc / n).cpu().numpy()


def fit_answer_last(rec: LayerRecorder, persona_sys: str, vanilla_sys: str, users: list[str]) -> np.ndarray:
    """F2: dataset prompts, last token, per-prompt (h_P - h_V) at every layer. -> [N, L, H] (average over a fold mask outside)."""
    out = []
    for u in tqdm(users, desc="fit F2", mininterval=30):
        out.append((rec.tokens(persona_sys, u)[:, -1] - rec.tokens(vanilla_sys, u)[:, -1]).cpu().numpy())
    return np.stack(out)
