from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import torch


def load_hf(model_dir: str, device="cuda", dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()
    return model, tok


def mlp_down_projs(model) -> list[torch.nn.Module]:
    mods = {}
    for n, m in model.named_modules():
        r = re.search(r"layers\.(\d+)\.mlp\.down_proj$", n)
        if r:
            mods[int(r.group(1))] = m
    return [mods[i] for i in sorted(mods)]


def render(tok, system: str | None, user: str, generation=True) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=generation, enable_thinking=False)


def shared_start(tok, ids: list[int]) -> int:
    """index of the first token that follows the system block (the 2nd <|im_start|>)."""
    im = tok.convert_tokens_to_ids("<|im_start|>")
    pos = [i for i, t in enumerate(ids) if t == im]
    return pos[1]


def attn_out_projs(model) -> list[torch.nn.Module]:
    """Output projection of the token mixer of every layer (full attention: self_attn.o_proj, linear attention: linear_attn.out_proj).
    Its input = the per-head outputs (after the output gate), 2048 coordinates per layer for Qwen3.5-0.8B."""
    mods = {}
    for n, m in model.named_modules():
        r = re.search(r"layers\.(\d+)\.(self_attn\.o_proj|linear_attn\.out_proj)$", n)
        if r:
            mods[int(r.group(1))] = m
    return [mods[i] for i in sorted(mods)]


def site_projs(model, site: str):
    return mlp_down_projs(model) if site == "mlp" else attn_out_projs(model)


class ActivationRecorder:
    """Records the *input of down_proj* (the neurons h = silu(gate x) * up x) at every layer, on shared tokens only
    (everything after the system block: user turn + assistant generation prefix)."""

    def __init__(self, model, tok, device="cuda", sites=("mlp",)):
        self.model, self.tok, self.device, self.sites = model, tok, device, tuple(sites)
        self.mods = mlp_down_projs(model)
        self.n_layers, self.inter = len(self.mods), self.mods[0].in_features
        self._buf: dict[tuple[str, int], torch.Tensor] = {}
        self._hs = []
        for st in self.sites:
            for i, m in enumerate(site_projs(model, st)):
                self._hs.append(m.register_forward_pre_hook(self._mk(st, i)))

    def _mk(self, st, i):
        def h(mod, args):
            self._buf[(st, i)] = args[0].detach()
        return h

    def close(self):
        for h in self._hs:
            h.remove()

    @torch.no_grad()
    def record(self, system: str | None, user: str, pooling=("mean", "last")) -> dict[str, np.ndarray]:
        text = render(self.tok, system, user)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        s = shared_start(self.tok, ids[0].tolist()) if system else 0
        self.model(input_ids=ids)
        out = {}
        for st in self.sites:
            stack = torch.stack([self._buf[(st, i)][0, s:] for i in range(self.n_layers)], 0).float()  # [L,T,I]
            suf = "" if st == "mlp" else f"_{st}"
            if "mean" in pooling:
                out["mean" + suf] = stack.mean(1).cpu().numpy()
            if "last" in pooling:
                out["last" + suf] = stack[:, -1].cpu().numpy()
        return out

    def record_many(self, system: str | None, users: list[str], dtype=np.float16) -> dict[str, np.ndarray]:
        outs = [self.record(system, u) for u in users]
        return {k: np.stack([o[k] for o in outs]).astype(dtype) for k in outs[0]}
