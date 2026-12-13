"""Axis discovery generalised: any number of contrasts (axis prompt vs vanilla, penalised by other prompts), on MLP and/or attention sites.
conds: name -> system prompt. axes: name -> {"cond": cond name, "pset": "data"|"sad", "penalty": [cond names]}.
"data" prompts = the persona dataset (folds); "sad" prompts = generic sad-situation yes/no prompts (no folds)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm

from .util import ROOT, chash
from .persona.dataset import YN
from .neurons.recorder import ActivationRecorder
from .neurons.selectors import EffectSizeSelector
from .neurons.neuron_set import NeuronSet


def generic_prompts(items_file: str) -> list[dict]:
    d = json.load(open(ROOT / items_file))
    out = []
    for pol, items in (("positive", d["positives"]), ("negative", d["negatives"])):
        for i, s in enumerate(items):
            for ti, tpl in enumerate(YN):
                for pi, t in enumerate(tpl):
                    out.append({"id": f"s{pol[0]}{i:02d}_yn{ti}{pi}", "user": t.format(s=s), "polarity": pol})
    return out


class AxisDiscovery:
    def __init__(self, model, tok, vanilla, dataset, act_dir, pooling, device, conds: dict[str, str], axes: dict[str, dict],
                 sad_items: str, sites=("mlp",)):
        self.sites, self.pooling, self.ds, self.axes, self.conds = tuple(sites), pooling, dataset, axes, {"vanilla": vanilla, **conds}
        self.rec = ActivationRecorder(model, tok, device, sites=self.sites)
        self.dir = Path(act_dir); self.dir.mkdir(parents=True, exist_ok=True)
        sad = generic_prompts(sad_items)
        self.sets = {"data": [p.user for p in dataset.prompts], "sad": [p["user"] for p in sad]}
        self.ver = {"data": dataset.version, "sad": "g" + chash([p["user"] for p in sad])}
        self._prep = {}

    def need(self, pset):
        c = {"vanilla"}
        for a in self.axes.values():
            if a["pset"] == pset:
                c |= {a["cond"], *a["penalty"]}
        return sorted(c)

    def _f(self, pset, cond, pooling, site):
        suf = "" if site == "mlp" else f"_{site}"
        return self.dir / f"ax_{pset}_{cond.replace(':', '_')}_{chash(self.conds[cond])}_{self.ver[pset]}_{pooling}{suf}.npy"

    def record(self):
        for pset, users in self.sets.items():
            for cond in self.need(pset):
                keys = [(pl, st) for pl in ("mean", "last") for st in self.sites]
                if all(self._f(pset, cond, pl, st).exists() for pl, st in keys):
                    continue
                outs = {k: [] for k in ("mean", "last", "mean_attn", "last_attn") if k.split("_")[-1] != "attn" or "attn" in self.sites}
                for u in tqdm(users, desc=f"record {pset}/{cond}", mininterval=30):
                    o = self.rec.record(self.conds[cond], u)
                    for k in outs:
                        outs[k].append(o[k].astype(np.float16))
                for pl, st in keys:
                    np.save(self._f(pset, cond, pl, st), np.stack(outs[pl if st == "mlp" else f"{pl}_{st}"]))

    def _acts(self, axis, fold, site):
        a = self.axes[axis]; pset = a["pset"]
        idx = (np.array([i for i, p in enumerate(self.ds.prompts) if fold < 0 or p.fold != fold]) if pset == "data" else slice(None))
        ld = lambda c: np.asarray(np.load(self._f(pset, c, self.pooling, site), mmap_mode="r")[idx])
        d = {"persona": ld(a["cond"]), "vanilla": ld("vanilla")}
        for c in a["penalty"]:
            d[f"sim:{c}"] = ld(c)
        return d

    def select(self, axis: str, site: str, k: int, fold: int, exclude_layers=(), lam=1.0) -> NeuronSet:
        if self.axes[axis]["pset"] != "data":
            fold = -1
        key = (axis, site, fold, lam)
        if key not in self._prep:
            self._prep[key] = EffectSizeSelector(lam).prepare(self._acts(axis, fold, site))
        ns = EffectSizeSelector.top_k(self._prep[key], k, axis, f"{axis}@{site}", fold, exclude_layers)
        ns.meta.update({"pooling": self.pooling, "lam": lam, "site": site})
        if site != "mlp":
            ns.site = [site] * len(ns.layers)
        return ns
