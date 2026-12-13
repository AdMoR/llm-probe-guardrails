from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
from .recorder import ActivationRecorder
from .selectors import SELECTORS, NeuronSelector
from .neuron_set import NeuronSet


class Discovery:
    """Records activations for every (condition, prompt) once, then selects neurons per CV fold."""

    def __init__(self, rec: ActivationRecorder, dataset, persona, similar, vanilla_system: str, out_dir: Path, pooling="mean"):
        self.rec, self.ds, self.persona, self.sims, self.vanilla = rec, dataset, persona, similar, vanilla_system
        self.out_dir, self.pooling = Path(out_dir), pooling
        self._prep = {}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.systems = {"persona": persona.system_prompt, "vanilla": vanilla_system,
                        **{f"sim:{s.id}": s.system_prompt for s in similar}}

    def _file(self, cond, pooling):
        return self.out_dir / f"act_{cond.replace(':', '_')}_{pooling}_{self.ds.version}.npy"

    def record(self):
        users = [p.user for p in self.ds.prompts]
        for cond, sysm in self.systems.items():
            if all(self._file(cond, pl).exists() for pl in ("mean", "last")):
                continue
            outs = {"mean": [], "last": []}
            for u in tqdm(users, desc=f"record {cond}"):
                o = self.rec.record(sysm, u)
                for k in outs:
                    outs[k].append(o[k].astype(np.float16))
            for k, v in outs.items():
                np.save(self._file(cond, k), np.stack(v))

    def load(self, fold: int, pooling: str | None = None) -> dict[str, np.ndarray]:
        pooling = pooling or self.pooling
        idx = np.array([i for i, p in enumerate(self.ds.prompts) if fold < 0 or p.fold != fold])
        return {c: np.load(self._file(c, pooling), mmap_mode="r")[idx] for c in self.systems}

    def select(self, selector: str | NeuronSelector, k: int, fold: int, pooling=None, exclude_layers=(), **kw) -> NeuronSet:
        sel = SELECTORS[selector](**kw) if isinstance(selector, str) else selector
        key = (sel.name, fold, pooling or self.pooling, json.dumps(kw, sort_keys=True))
        if key not in self._prep:
            acts = {c: np.asarray(a) for c, a in self.load(fold, pooling).items()}
            self._prep[key] = sel.prepare(acts)
        ns = sel.top_k(self._prep[key], k, self.persona.id, sel.name, fold, exclude_layers)
        ns.meta.update({"pooling": pooling or self.pooling, "dataset": self.ds.version, **kw})
        return ns
