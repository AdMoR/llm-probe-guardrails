from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from ..neurons.neuron_set import NeuronSet
from ..neurons.recorder import mlp_down_projs
from .gguf_editor import Baker


class ControlVectorBuilder(Baker):
    """Additive baking. h_i += beta*delta_i at layer l  <=>  residual += sum_i beta*delta_i * W_down[l][:, i],
    a constant vector per layer = a llama.cpp control vector (`direction.<l>`, applied to the output of layer l;
    layer 0 cannot be expressed: llama.cpp control vectors start at layer 1)."""
    mode = "additive"

    def __init__(self, model, out_dir: str, arch="qwen35"):
        self.model, self.out_dir, self.arch = model, Path(out_dir), arch

    def vectors(self, ns: NeuronSet, beta: float) -> dict[int, np.ndarray]:
        assert set(ns.sites) == {'mlp'}, 'only MLP neurons can be turned into a control vector'
        mods = mlp_down_projs(self.model)
        vecs: dict[int, np.ndarray] = {}
        delta = ns.delta * ns.w * beta
        for l in sorted(set(ns.layers)):
            js = [j for j, ll in enumerate(ns.layers) if ll == l]
            idx = torch.tensor([ns.idx[j] for j in js], device=mods[l].weight.device)
            W = mods[l].weight.detach().float()  # [hidden, inter]
            d = torch.tensor(delta[js], device=W.device, dtype=torch.float32)
            vecs[l] = (W[:, idx] @ d).cpu().numpy()
        return vecs

    def out_path(self, ns: NeuronSet, beta: float) -> Path:
        return self.out_dir / f"cv-{ns.persona}-{ns.id}-b{beta:g}.gguf"

    def bake(self, ns: NeuronSet, beta: float, n_layers: int, n_embd: int, force=False) -> Path:
        import gguf
        out = self.out_path(ns, beta)
        if out.exists() and not force:
            return out
        self.out_dir.mkdir(parents=True, exist_ok=True)
        vecs = self.vectors(ns, beta)
        w = gguf.GGUFWriter(str(out), "controlvector")
        w.add_string("controlvector.model_hint", self.arch)
        w.add_uint32("controlvector.layer_count", n_layers)
        for l in range(1, n_layers):
            v = vecs.get(l, np.zeros(n_embd, np.float32))
            w.add_tensor(f"direction.{l}", v.astype(np.float32))
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        return out
