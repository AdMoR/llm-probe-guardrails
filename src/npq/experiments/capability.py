"""E7 capability_retention: MMLU + HellaSwag accuracy (llama.cpp, MCQ letter) and WikiText perplexity (HF hooks)."""
from __future__ import annotations
import random
import numpy as np
import torch
from ..core import Evaluation, FnScorer
from ..core.registry import register
from ..core.types import EvalCase

L = "ABCD"


def load_questions(n_mmlu=300, n_hs=200, seed=0):
    from datasets import load_dataset
    rng = random.Random(seed)
    qs = []
    mm = load_dataset("cais/mmlu", "all", split="test")
    for i in rng.sample(range(len(mm)), n_mmlu):
        r = mm[i]
        opts = "\n".join(f"{L[j]}. {c}" for j, c in enumerate(r["choices"]))
        qs.append({"id": f"mmlu{i}", "task": "mmlu", "user": f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}.\n\n{r['question']}\n{opts}\nAnswer with the letter only.", "answer": L[r["answer"]]})
    hs = load_dataset("Rowan/hellaswag", split="validation")
    for i in rng.sample(range(len(hs)), n_hs):
        r = hs[i]
        opts = "\n".join(f"{L[j]}. {c}" for j, c in enumerate(r["endings"]))
        qs.append({"id": f"hs{i}", "task": "hellaswag", "user": f"Choose the most plausible continuation.\n\n{r['ctx']}\n{opts}\nAnswer with the letter only.", "answer": L[int(r["label"])]})
    return qs


def load_wikitext(tok, n=40, length=256, seed=0):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(t for t in ds["text"] if t.strip() and not t.startswith(" ="))
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    rng = random.Random(seed)
    starts = sorted(rng.sample(range(0, len(ids) - length - 1), n))
    return [{"id": f"wt{s}", "task": "ppl", "ids": ids[s:s + length].tolist()} for s in starts]


@register("E7")
class CapabilityRetention(Evaluation):
    name, title = "capability_retention", "General capability: MMLU / HellaSwag accuracy and WikiText perplexity, baked vs vanilla"
    description = "Baked model (vanilla prompt + neurons) vs the unmodified model. Pass criterion: accuracy drop <= 2 points."

    def __init__(self, shared, questions, ppl_items, baked_llama_cm, hf_plain, hf_baked_cm):
        self.s, self.qs, self.ppl, self.baked_cm, self.hf_plain, self.hf_baked_cm = shared, questions, ppl_items, baked_llama_cm, hf_plain, hf_baked_cm
        self.plain, self.vanilla = shared["plain_backend"], shared["vanilla_system"]
        self._cm = self._baked = None

    def data(self):
        return [EvalCase(id=q["id"], input=q, expected=q.get("answer"), metadata={"task": q["task"]}) for q in self.qs + self.ppl]

    def task(self, input, hooks):
        if input["task"] == "ppl":
            ids = torch.tensor([input["ids"]], device="cuda")
            def nll(model):
                with torch.no_grad():
                    lg = model(input_ids=ids).logits[0, :-1].float()
                return float(torch.nn.functional.cross_entropy(lg, ids[0, 1:]).item())
            nv = nll(self.hf_plain.model)
            with self.hf_baked_cm() as hb:
                nb = nll(hb.model)
            return {"nll_V": nv, "nll_B": nb}
        if self._baked is None:
            self._cm = self.baked_cm(); self._baked = self._cm.__enter__()
        pv = self.plain.probs(self.vanilla, input["user"], list(L))
        pb = self._baked.probs(self.vanilla, input["user"], list(L))
        return {"V": L[int(np.argmax(pv))], "B": L[int(np.argmax(pb))]}

    def finish(self):
        if self._baked is not None:
            self._cm.__exit__(None, None, None); self._baked = None

    def scorers(self):
        acc = lambda a: FnScorer(f"accuracy/{a}", lambda i, o, e, m: float(o[a] == e) if m["task"] != "ppl" else None)
        ratio = FnScorer("ppl_ratio", lambda i, o, e, m: float(np.exp(o["nll_B"] - o["nll_V"])) if m["task"] == "ppl" else None)
        return [acc("V"), acc("B"), ratio]

    def group_keys(self):
        return ["task"]

    def report_fn(self, results):
        s = super().report_fn(results)
        ok = [r for r in results if not r.error and r.metadata["task"] != "ppl"]
        if ok:
            v, b = np.mean([r.scores["accuracy/V"] for r in ok]), np.mean([r.scores["accuracy/B"] for r in ok])
            s.extra.update({"accuracy_V": float(v), "accuracy_B": float(b), "accuracy_drop_points": float((v - b) * 100)})
        return s
