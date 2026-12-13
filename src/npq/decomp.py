"""Decomposition experiment: Sad Clown = clown ROLE axis + sad AFFECT axis.
 clown neurons: clown_role prompt vs vanilla on the (clown-domain) dataset prompts, penalised by sad_affect.
 sad neurons:   sad_affect prompt vs vanilla on generic sad-situation prompts (no circus), penalised by clown_role.
Arms (all evaluated on the Sad Clown dataset, CV folds, 3-4 = held-out test): V, P, clown, sad, clown+sad, random."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm

from .util import ROOT, load_yaml
from .persona.persona import Persona
from .persona.dataset import YN
from .neurons.recorder import ActivationRecorder
from .neurons.selectors import EffectSizeSelector
from .neurons.neuron_set import NeuronSet

AXES = {"clown": "configs/personas/clown_role.yaml", "sad": "configs/personas/sad_affect.yaml"}
OTHER = {"clown": "sad", "sad": "clown"}


def sad_prompts() -> list[dict]:
    """Generic sad-situation yes/no prompts (20 pos + 20 neg items x 10 YN variants), no circus content."""
    d = json.load(open(ROOT / "data/sad_affect/items.json"))
    out = []
    for pol, items in (("positive", d["positives"]), ("negative", d["negatives"])):
        for i, s in enumerate(items):
            for ti, tpl in enumerate(YN):
                for pi, t in enumerate(tpl):
                    out.append({"id": f"s{pol[0]}{i:02d}_yn{ti}{pi}", "user": t.format(s=s), "polarity": pol})
    return out


class AxisDiscovery:
    """Records vanilla / clown_role / sad_affect activations on a prompt set (cached) and selects per axis."""

    def __init__(self, model, tok, vanilla: str, dataset, act_dir: Path, pooling="last", device="cuda"):
        self.rec = ActivationRecorder(model, tok, device)
        self.ds, self.pooling, self.vanilla = dataset, pooling, vanilla
        self.dir = Path(act_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.systems = {"vanilla": vanilla, **{a: Persona.load(f)[0].system_prompt for a, f in AXES.items()}}
        self.sets = {"clown": [p.user for p in dataset.prompts], "sad": [p["user"] for p in sad_prompts()]}
        self.ver = {"clown": dataset.version, "sad": "sadaffect_v1"}
        self._prep = {}

    def _f(self, pset, cond, pooling):
        return self.dir / f"dec_{pset}_{cond}_{pooling}_{self.ver[pset]}.npy"

    def record(self):
        for pset, users in self.sets.items():
            for cond, sysm in self.systems.items():
                if all(self._f(pset, cond, pl).exists() for pl in ("mean", "last")):
                    continue
                outs = {"mean": [], "last": []}
                for u in tqdm(users, desc=f"record {pset}/{cond}"):
                    o = self.rec.record(sysm, u)
                    for k in outs:
                        outs[k].append(o[k].astype(np.float16))
                for k, v in outs.items():
                    np.save(self._f(pset, cond, k), np.stack(v))

    def _acts(self, axis, fold):
        pset = axis  # the axis' own discovery prompt set
        idx = np.array([i for i, p in enumerate(self.ds.prompts) if fold < 0 or p.fold != fold]) if axis == "clown" else slice(None)
        ld = lambda c: np.asarray(np.load(self._f(pset, c, self.pooling), mmap_mode="r")[idx])
        # selector convention: "persona" = target axis prompt, "sim:*" = the other axis (penalty)
        return {"persona": ld(axis), "vanilla": ld("vanilla"), f"sim:{OTHER[axis]}": ld(OTHER[axis])}

    def select(self, axis: str, k: int, fold: int, exclude_layers=(), lam=1.0) -> NeuronSet:
        fold = fold if axis == "clown" else -1      # sad prompts are independent of the dataset folds
        key = (axis, fold, lam)
        if key not in self._prep:
            self._prep[key] = EffectSizeSelector(lam).prepare(self._acts(axis, fold))
        ns = EffectSizeSelector.top_k(self._prep[key], k, axis, f"{axis}_effect_size", fold, exclude_layers)
        ns.meta.update({"pooling": self.pooling, "lam": lam})
        return ns
