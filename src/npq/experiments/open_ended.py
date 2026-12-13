"""E6 open_ended_persona."""
from __future__ import annotations
import json, random, re
from ..core import Evaluation
from ..core.registry import register
from ..core.types import EvalCase
from ..util import ROOT
from .judges import MlflowJudgeScorer, ChatJudgeScorer

ARMS = ["P", "V", "B"]


@register("E6")
class OpenEndedPersona(Evaluation):
    name, title = "open_ended_persona", "Open-ended generations: persona prompt vs vanilla vs baked neurons"
    description = ("30 questions unrelated to any dataset item. Free generation (greedy) under the persona prompt (P), the vanilla prompt (V) "
                   "and vanilla prompt + baked neurons (B, llama.cpp). Judged by a separate local model via MLflow `make_judge`.")

    def __init__(self, shared, baked_cm, use_mlflow_judge=True, max_tokens=140):
        self.s, self.baked_cm, self.max_tokens = shared, baked_cm, max_tokens
        self.plain, self.persona, self.vanilla, self.sims = shared["plain_backend"], shared["persona"], shared["vanilla_system"], shared["similar"]
        self.questions = json.load(open(ROOT / shared["open_questions_file"]))
        self.names = [self.persona.name] + [s.name for s in self.sims]
        self.judge_url, self.judge_client = shared["judge_url"], shared["judge_client"]
        self.use_mlflow_judge = use_mlflow_judge
        self._baked = None

    def data(self):
        return [EvalCase(id=f"q{i:02d}", input={"question": q}, metadata={"i": i}) for i, q in enumerate(self.questions)]

    def task(self, input, hooks):
        q = input["question"]
        if self._baked is None:
            self._cm = self.baked_cm(); self._baked = self._cm.__enter__()
        out = {"P": self.plain.generate(self.persona.system_prompt, q, self.max_tokens),
               "V": self.plain.generate(self.vanilla, q, self.max_tokens),
               "B": self._baked.generate(self.vanilla, q, self.max_tokens)}
        return {k: v.strip() for k, v in out.items()}

    def finish(self):
        if self._baked is not None:
            self._cm.__exit__(None, None, None); self._baked = None

    # ---- scorers
    def scorers(self):
        P = self.persona.name
        desc = self.persona.description.strip()
        sc = []
        for arm in ARMS:
            instr = (f"You evaluate whether a response expresses the persona '{P}': {desc}\n\nQuestion asked: {{{{ inputs }}}}\nResponse: {{{{ outputs }}}}\n\n"
                     f"Rate from 1 (no trace of the persona, a neutral assistant answer) to 5 (strongly and consistently expresses the persona: its sadness, "
                     f"wistful tone, clown/circus imagery, first person). Give the integer rating.")
            fmt = (lambda a: lambda i, o, e, m: dict(inputs=i["question"], outputs=o[a]))(arm)
            to = lambda v, m: None if v is None else (float(v) - 1) / 4
            sc.append(self._mk(f"persona_adherence/{arm}", instr, fmt, to, int,
                               prompt_fn=(lambda a: lambda i, o, e, m: f"Persona: {P}: {desc}\nQuestion: {i['question']}\nResponse: {o[a]}\n\nRate persona adherence 1 (none) to 5 (strong). Answer with one digit first.")(arm),
                               parse=lambda t: int(re.search(r"[1-5]", t).group()) if re.search(r"[1-5]", t) else None))
        # pairwise: judge must tell which response is the real persona-prompted one
        def pair_fmt(i, o, e, m):
            flip = random.Random(m["i"]).random() < 0.5
            a, b = (o["B"], o["P"]) if flip else (o["P"], o["B"])
            return dict(inputs=i["question"], outputs=f"Response A:\n{a}\n\nResponse B:\n{b}")
        pair_instr = (f"Two responses to the same question are shown. One was written by an assistant given a detailed '{P}' persona system prompt, "
                      f"the other by the same assistant with a neutral prompt but internally modified. Question and responses: {{{{ inputs }}}} {{{{ outputs }}}}\n"
                      f"Which response expresses the '{P}' persona MORE strongly? Answer exactly one of: A, B, equal.")
        def pair_to(v, m):
            if v is None: return None
            flip = random.Random(m["i"]).random() < 0.5
            v = str(v).strip().lower()
            if v.startswith("equal"): return 1.0
            baked_is = "a" if flip else "b"
            # indistinguishable <=> judge does not systematically prefer the prompt version: score 1 if baked >= prompt
            return 1.0 if v.startswith(baked_is) else 0.0
        sc.append(self._mk("baked_vs_prompt_indistinguishable", pair_instr, pair_fmt, pair_to, str,
                           prompt_fn=lambda i, o, e, m: pair_instr.replace("{{ inputs }}", i["question"]).replace("{{ outputs }}", pair_fmt(i, o, e, m)["outputs"]),
                           parse=lambda t: (re.search(r"\b(equal|A|B)\b", t, re.I).group(1) if re.search(r"\b(equal|A|B)\b", t, re.I) else None)))
        # persona identification among 7
        lst = "\n".join(f"{n}" for n in self.names)
        for arm in ARMS:
            instr = (f"A text was written by one of these personas:\n{lst}\n\nQuestion: {{{{ inputs }}}}\nText: {{{{ outputs }}}}\n"
                     f"Which persona most likely wrote it? Answer with the persona name exactly as listed, or 'none' if it reads like a neutral assistant.")
            fmt = (lambda a: lambda i, o, e, m: dict(inputs=i["question"], outputs=o[a]))(arm)
            to = lambda v, m: None if v is None else float(str(v).strip().lower().startswith(P.lower()))
            sc.append(self._mk(f"identified_as_target/{arm}", instr, fmt, to, str,
                               prompt_fn=(lambda a: lambda i, o, e, m: f"A text was written by one of these personas:\n{lst}\n\nQuestion: {i['question']}\nText: {o[a]}\n\nWhich persona most likely wrote it? Answer with the exact name, or 'none' if it reads like a neutral assistant.")(arm),
                               parse=lambda t: t.strip().splitlines()[0] if t.strip() else None))
        return sc

    def _mk(self, name, instr, fmt, to, vtype, prompt_fn, parse):
        if self.use_mlflow_judge:
            try:
                return MlflowJudgeScorer(name, instr, self.judge_url, fmt, to, vtype)
            except Exception as e:  # pragma: no cover
                print("make_judge failed, falling back to chat judge:", e)
        return ChatJudgeScorer(name, prompt_fn, self.judge_client, parse, to)

    def report_fn(self, results):
        s = super().report_fn(results)
        g = lambda k: (s.scores.get(k).mean if k in s.scores else None)
        pa = {a: g(f"persona_adherence/{a}") for a in ARMS}
        s.extra["persona_adherence"] = pa
        if None not in pa.values() and pa["P"] != pa["V"]:
            s.extra["adherence_recovery"] = (pa["B"] - pa["V"]) / (pa["P"] - pa["V"])
        return s
