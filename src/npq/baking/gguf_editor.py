from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np
from ..neurons.neuron_set import NeuronSet
from ..util import file_hash


class Baker:
    mode: str


class GGUFBaker(Baker):
    """Multiplicative baking: scale column i of W_down[l] (GGUF tensor blk.{l}.ffn_down.weight) by alpha**dir_i.
    Edits a *copy* of the F16 GGUF in place; every untouched byte stays identical."""
    mode = "multiplicative"

    def __init__(self, base_gguf: str, out_dir: str):
        self.base, self.out_dir = Path(base_gguf), Path(out_dir)
        self.base_hash = file_hash(self.base)

    def out_path(self, ns: NeuronSet, alpha: float) -> Path:
        return self.out_dir / f"qwen-{ns.persona}-{ns.id}-a{alpha:g}-{self.base_hash}.gguf"

    def bake(self, ns: NeuronSet, alpha: float, force=False) -> Path:
        import gguf
        out = self.out_path(ns, alpha)
        if out.exists() and not force:
            return out
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        shutil.copyfile(self.base, tmp)
        rd = gguf.GGUFReader(tmp, "r+")
        tensors = {t.name: t for t in rd.tensors}
        assert set(ns.sites) == {'mlp'}, 'only MLP neurons can be baked into the GGUF'
        factors = alpha ** (ns.w * ns.direction)
        by_layer: dict[int, list[int]] = {}
        for j, l in enumerate(ns.layers):
            by_layer.setdefault(l, []).append(j)
        for l, js in by_layer.items():
            t = tensors[f"blk.{l}.ffn_down.weight"]
            assert t.data.dtype == np.float16, f"expected F16 tensor, got {t.data.dtype}"
            idx = np.array([ns.idx[j] for j in js])
            w = t.data  # numpy view [hidden, inter] on the memmap
            w[:, idx] = (w[:, idx].astype(np.float32) * factors[js][None, :].astype(np.float32)).astype(np.float16)
        rd.data.flush() if hasattr(rd.data, "flush") else None
        del rd
        tmp.rename(out)
        return out
