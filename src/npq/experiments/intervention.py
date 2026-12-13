"""E3 answer_selection_equivalence, E4 intervention_sweep, E5 random_neuron_control, E8 hf_llamacpp_parity."""
from __future__ import annotations
import itertools, random
from dataclasses import dataclass, asdict
import numpy as np
from ..core import Evaluation
from ..core.registry import register
from ..core.evaluation import stat
from ..core.types import EvalCase
from ..neurons.neuron_set import NeuronSet
from ..neurons.interventions import INTERVENTIONS
from .common import ArmScorer, AgreementScorer, group_recovery


@dataclass
class Group:
    mode: str            # multiplicative | additive
    k: int
    strength: float
    fold: int
    selector: str
    ns: NeuronSet
    split: str = "test"  # tune | test
    control: str = "baked"  # baked | random

    @property
    def key(self):
        return f"{self.control}-{self.selector}-{self.mode}-k{self.k}-s{self.strength:g}-f{self.fold}"


class _InterventionEval(Evaluation):
    """Cases = held-out prompts of each group's fold x group. Arms: P (persona prompt, plain model), V (vanilla prompt,
    plain model), B (vanilla prompt + intervention). `runtime` objects supply the backends:
      ctx['plain_backend']                       -> OptionBackend on the unmodified model
      ctx['baked_backend'](group) -> context manager yielding an OptionBackend with the intervention applied"""
    max_prompts_per_group: int | None = None

    def __init__(self, shared: dict, groups: list[Group]):
        self.s, self.groups = shared, groups
        self.ds, self.plain, self.persona = shared["dataset"], shared["plain_backend"], shared["persona"]
        self.vanilla = shared["vanilla_system"]
        self._cache: dict = {}
        self._active_key, self._active_cm, self._active_backend = None, None, None
        self._gmap = {g.key: g for g in groups}

    def prompts_for(self, g: Group):
        ps = self.ds.fold_prompts(g.fold, held_out=True)
        if self.max_prompts_per_group and len(ps) > self.max_prompts_per_group:
            r = random.Random(g.fold); ps = r.sample(ps, self.max_prompts_per_group)
            ps.sort(key=lambda p: p.id)
        return ps

    def data(self):
        cases = []
        for g in self.groups:
            for p in self.prompts_for(g):
                cases.append(EvalCase(id=f"{g.key}/{p.id}", input={"prompt": asdict(p), "group": g.key},
                                      expected={"target": p.target_option, "negative": p.negative_option, "similar": p.similar_options},
                                      metadata={"kind": p.kind, "polarity": p.polarity, "fold": g.fold, "mode": g.mode, "k": g.k,
                                                "strength": g.strength, "split": g.split, "control": g.control, "selector": g.selector,
                                                "neuron_set": g.ns.id, "group": g.key}))
        # P and V must be computed on the *unmodified* model: precompute them now, before any intervention is attached
        # (in HF mode the plain and the intervened arms share the same model object).
        for c in cases:
            p = c.input["prompt"]
            self._plain("P", self.persona.system_prompt, p); self._plain("V", self.vanilla, p)
        return cases

    def _activate(self, key):
        if self._active_key == key:
            return self._active_backend
        if self._active_cm is not None:
            self._active_cm.__exit__(None, None, None)
        g = self._gmap[key]
        self._active_cm = self.s["baked_backend"](g)
        self._active_backend = self._active_cm.__enter__()
        self._active_key = key
        return self._active_backend

    def _plain(self, system_key, system, p):
        k = (system_key, p["id"])
        if k not in self._cache:
            self._cache[k] = self.plain.probs(system, p["user"], p["options"]).tolist()
        return self._cache[k]

    def task(self, input, hooks):
        p, key = input["prompt"], input["group"]
        be = self._activate(key)
        probs = {"P": self._plain("P", self.persona.system_prompt, p), "V": self._plain("V", self.vanilla, p),
                 "B": be.probs(self.vanilla, p["user"], p["options"]).tolist()}
        return {"options": p["options"], "probs": probs}

    def finish(self):
        if self._active_cm is not None:
            self._active_cm.__exit__(None, None, None)
            self._active_cm = None; self._active_key = None

    def scorers(self):
        sc = [AgreementScorer(k) for k in ("top1_agreement", "top1_agreement_vanilla", "js_divergence", "js_vanilla_ref", "recovery")]
        sc += [ArmScorer(a, "picks_target") for a in ("P", "V", "B")] + [ArmScorer("B", "avoids_similar"), ArmScorer("B", "p_target")]
        return sc

    def group_keys(self):
        return ["mode", "k", "strength", "split", "control", "kind", "polarity"]

    def _by_group(self, results, keys):
        return group_recovery(results, keys)

    def report_fn(self, results):
        s = super().report_fn(results)
        s.extra["recovery_by_config"] = self._by_group(results, ["control", "selector", "mode", "k", "strength", "split"])
        s.extra["recovery_by_mode_split"] = self._by_group(results, ["control", "mode", "split"])
        # selectivity: B picks target vs similar-persona options (MCQ positives)
        ok = [r for r in results if not r.error and r.metadata["kind"] == "mcq"]
        if ok:
            s.extra["mcq_B_picks_target"] = float(np.mean([r.scores["B/picks_target"] for r in ok]))
            s.extra["mcq_P_picks_target"] = float(np.mean([r.scores["P/picks_target"] for r in ok]))
            s.extra["mcq_V_picks_target"] = float(np.mean([r.scores["V/picks_target"] for r in ok]))
        return s

    def figures(self, results, out_dir):
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rc = self._by_group(results, ["control", "mode", "k", "strength"])
        if not rc:
            return []
        fig, ax = plt.subplots(figsize=(6, 4))
        for mode in sorted({k.split("|")[1] for k in rc}):
            pts = sorted(((float(k.split("|")[2]), v["recovery"], float(k.split("|")[3])) for k, v in rc.items()
                          if k.split("|")[1] == mode and k.startswith("baked") and v["recovery"] is not None))
            if pts:
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], label=mode)
        ax.axhline(0.7, ls="--", c="gray"); ax.set_xscale("log"); ax.set_xlabel("k neurons"); ax.set_ylabel("recovery")
        ax.legend(); fig.tight_layout(); f = out_dir / "recovery_vs_k.png"; fig.savefig(f, dpi=110); plt.close(fig)
        return [str(f.name)]


@register("E3")
class AnswerSelectionEquivalence(_InterventionEval):
    name, title = "answer_selection_equivalence", "Vanilla prompt + neurons vs persona prompt (held-out items, llama.cpp)"
    description = ("For held-out MCQ / yes-no prompts, option distributions of (vanilla system prompt + baked neurons) are compared with "
                   "the persona system prompt. recovery = 1 - JS(B,P)/JS(V,P). Neurons are selected on the other 4 folds.")


@register("E4")
class InterventionSweep(_InterventionEval):
    name, title = "intervention_sweep", "Recovery across k x strength x mode (HF reference, tune folds)"
    description = "Grid over k and alpha/beta on the tune folds; picks the configuration used by E3/E5/E6/E7."


@register("E5")
class RandomNeuronControl(_InterventionEval):
    name, title = "random_neuron_control", "Random neurons with the same count, layer distribution and strength"
    description = "Control for E3: random neurons must give ~0 recovery."


@register("E8")
class HFLlamaParity(Evaluation):
    name, title = "hf_llamacpp_parity", "HF-hook reference vs llama.cpp (baked GGUF / control vector)"
    description = "Same prompts through the HF intervention hooks and the llama.cpp artefacts; compare option logprobs."

    def __init__(self, shared, prompts, configs):
        """configs: list of dict(name, mode, hf_backend_cm(), llama_backend)"""
        self.s, self.prompts, self.configs = shared, prompts, configs

    def data(self):
        return [EvalCase(id=f"{c['name']}/{p.id}", input={"prompt": asdict(p), "config": c["name"]}, metadata={"config": c["name"], "mode": c["mode"]})
                for c in self.configs for p in self.prompts]

    def task(self, input, hooks):
        c = next(c for c in self.configs if c["name"] == input["config"])
        p = input["prompt"]
        with c["hf_cm"]() as hf:
            a = hf.full_logprobs(c["system"], p["user"], p["options"])
        b = c["llama"].raw_logprobs(c["system"], p["user"], p["options"])
        return {"hf": a.tolist(), "llama": b.tolist(), "options": p["options"]}

    def scorers(self):
        from ..core import FnScorer
        return [FnScorer("top1_match", lambda i, o, e, m: float(np.argmax(o["hf"]) == np.argmax(o["llama"]))),
                FnScorer("top1_match_excl_ties", lambda i, o, e, m: None if np.sort(o["hf"])[-1] - np.sort(o["hf"])[-2] < 0.05 else float(np.argmax(o["hf"]) == np.argmax(o["llama"]))),
                FnScorer("max_abs_logprob_diff", lambda i, o, e, m: float(np.max(np.abs(np.array(o["hf"]) - np.array(o["llama"])))))]

    def group_keys(self):
        return ["config", "mode"]
