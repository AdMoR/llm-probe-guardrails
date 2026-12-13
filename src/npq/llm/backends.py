"""Option-probability backends: given (system, user, options) -> distribution over the option tokens."""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import torch
from ..neurons.recorder import render


def renorm_logprobs(lp: dict[str, float], options: list[str]) -> np.ndarray:
    """lp: token string -> logprob. Match tokens whose stripped text equals an option; missing -> -inf."""
    best = {}
    for tok, v in lp.items():
        t = tok.strip()
        if t in options and (t not in best or v > best[t]):
            best[t] = v
    if not best:
        raise ValueError(f"none of {options} in top tokens {list(lp)[:8]}")
    x = np.array([best.get(o, -1e9) for o in options])
    x = np.exp(x - x.max())
    return x / x.sum()


class OptionBackend(ABC):
    name: str

    @abstractmethod
    def probs(self, system: str | None, user: str, options: list[str]) -> np.ndarray: ...

    def generate(self, system: str | None, user: str, max_tokens=160) -> str:
        raise NotImplementedError


class HFBackend(OptionBackend):
    name = "hf"

    def __init__(self, model, tok, device="cuda"):
        self.model, self.tok, self.device = model, tok, device
        self._ids: dict[tuple, list[int]] = {}

    def _opt_ids(self, options):
        key = tuple(options)
        if key not in self._ids:
            ids = []
            for o in options:
                t = self.tok.encode(o, add_special_tokens=False)
                assert len(t) == 1, f"option {o!r} is not a single token"
                ids.append(t[0])
            self._ids[key] = ids
        return self._ids[key]

    @torch.no_grad()
    def logits(self, system, user):
        text = render(self.tok, system, user)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        return self.model(input_ids=ids).logits[0, -1].float()

    def probs(self, system, user, options):
        lg = self.logits(system, user)
        lp = torch.log_softmax(lg, -1)[self._opt_ids(options)]
        return torch.softmax(lp, -1).cpu().numpy().astype(np.float64)

    def full_logprobs(self, system, user, options):
        lg = self.logits(system, user)
        return torch.log_softmax(lg, -1)[self._opt_ids(options)].cpu().numpy()

    @torch.no_grad()
    def generate(self, system, user, max_tokens=160):
        text = render(self.tok, system, user)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class LlamaBackend(OptionBackend):
    name = "llamacpp"

    def __init__(self, client, tok):
        self.client, self.tok = client, tok  # tok: HF tokenizer used only to render the chat template

    def probs(self, system, user, options):
        lp = self.client.first_token_logprobs(render(self.tok, system, user))
        return renorm_logprobs(lp, options)

    def raw_logprobs(self, system, user, options):
        lp = self.client.first_token_logprobs(render(self.tok, system, user))
        return np.array([max([v for t, v in lp.items() if t.strip() == o] or [-1e9]) for o in options])

    def generate(self, system, user, max_tokens=160):
        return self.client.generate(render(self.tok, system, user), max_tokens=max_tokens)
