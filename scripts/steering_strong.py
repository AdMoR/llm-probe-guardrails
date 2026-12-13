"""X5b: strong steering vectors, selected on judged free generation.
uv run python scripts/steering_strong.py configs/experiments/X5b_strong_steering.yaml --stages fit,gen,judge,finalists,report"""
from __future__ import annotations
import json, os, re, time
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1"); os.environ.setdefault("OPENAI_API_KEY", "local")
import numpy as np
import torch
import typer
from npq import stages as S
from npq.util import ROOT, load_yaml
from npq.pipeline import Protocol, Group, TUNE_FOLDS, TEST_FOLDS
from npq.persona.persona import Persona
from npq.persona.dataset import PersonaDataset
from npq.steering import SteerSet, LayerRecorder, fit_generated
from npq.experiments.intervention import InterventionSweep
from npq.experiments.capability import load_wikitext
from npq.experiment import run_checks
from npq.reporting.unit_report import subset_table, recov

app = typer.Typer(add_completion=False)
LAYERS = (2, 3, 4, 6)
ALPHAS = (4, 8, 16, 32, 64)
FITS = ("persona", "sad", "clown", "sad+clown")
MAXTOK = 60
N_FINAL = 3
COH_MIN = 0.6


def distinct3(text: str) -> float:
    w = text.lower().split()
    g = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(set(g)) / len(g) if g else 0.0


def fluent(t: str) -> bool:
    """usable text: no think-tag loops, not repetitive (distinct word 3-grams >= 0.6), at least 15 words"""
    return distinct3(t) >= COH_MIN and "<think" not in t and "</think" not in t and len(t.split()) >= 15


class X5b:
    def __init__(self, spec_path):
        self.spec = load_yaml(spec_path); sp = self.spec
        self.P = Protocol("configs/personas/sad_clown.yaml", sp["run_id"], pooling="last")
        self.P.ds = PersonaDataset.build(sp["candidates"], k=sp["n_items"], seed=self.P.cfg["seed"]); self.P.ds.save(self.P.run_dir / "dataset.json")
        self.ds = self.P.dataset(); self.P.load_hf()
        self.out = self.P.run_dir / "exp"; self.out.mkdir(exist_ok=True)
        self.x5 = ROOT / "results/x5_steering/exp"
        self.screen_q = json.load(open(ROOT / "data/sad_clown/open_questions_screen.json"))
        self._sh = None
        self.V = self.P.vanilla

    def jl(self, name, default):
        f = self.out / name
        return json.loads(f.read_text()) if f.exists() else default

    def vecs(self):
        d = {k: np.load(self.out / f"F1_{k}.npy") for k in ("persona", "sad", "clown")}
        d["sad+clown"] = d["sad"] + d["clown"]
        return d

    def shared(self):
        if self._sh is None:
            self._sh = self.P.shared(llama=False); self._sh["baked_backend"] = lambda g: self.P.baked_hf_cm(g)
        return self._sh

    def group(self, vec_layer, name, layer, alpha, fold):
        ns = SteerSet(name, {layer: vec_layer}, selector=name)
        return Group("steer", 1, float(alpha), fold, name, ns, "tune" if fold in TUNE_FOLDS else "test")

    # ------------------------------------------------------------ fit
    def stage_fit(self):
        P = self.P
        qs = json.load(open(ROOT / "data/sad_clown/open_questions_fit.json"))
        (self.out / "F1_persona.npy").write_bytes((self.x5 / "F1.npy").read_bytes())
        be = P.start_plain_server()
        for key, yml in (("sad", "configs/personas/sad_affect.yaml"), ("clown", "configs/personas/clown_role.yaml")):
            if (self.out / f"F1_{key}.npy").exists(): continue
            sysm = Persona.load(yml)[0].system_prompt
            ans = [be.generate(sysm, q, 120).strip() for q in qs]
            (self.out / f"fit_answers_{key}.json").write_text(json.dumps({"questions": qs, "answers": ans}, indent=1))
            rec = LayerRecorder(P.model, P.tok)
            np.save(self.out / f"F1_{key}.npy", fit_generated(rec, sysm, self.V, qs, ans)); rec.close()
        P.plain_server.stop(); P.plain_server = None
        for k, v in self.vecs().items():
            print("norm", k, np.round(np.linalg.norm(v, axis=1)[list(LAYERS)], 2).tolist())

    # ------------------------------------------------------------ generation screen
    def stage_gen(self):
        be = self.P.load_hf(); V = self.vecs()
        gens = self.jl("screen_gens.json", {}); snips = load_wikitext(self.P.tok, n=12, length=128)
        ppl = self.jl("screen_ppl.json", {})
        base = [self.P.hf.generate(self.V, q, MAXTOK).strip() for q in self.screen_q] if "BASE" not in gens else gens["BASE"]
        gens["BASE"] = base
        pq = [self.P.hf.generate(self.P.persona.system_prompt, q, MAXTOK).strip() for q in self.screen_q] if "PERSONA_PROMPT" not in gens else gens["PERSONA_PROMPT"]
        gens["PERSONA_PROMPT"] = pq
        t0 = time.time()
        for fit in FITS:
            for l in LAYERS:
                for a in ALPHAS:
                    key = f"{fit}|{l}|{a}"
                    if key in gens: continue
                    g = self.group(V[fit][l], f"sv_{fit}", l, a, -1)
                    from npq.pipeline import HFIntervened
                    with HFIntervened(self.P.hf, "steer", g.ns, g.strength):
                        gens[key] = [self.P.hf.generate(self.V, q, MAXTOK).strip() for q in self.screen_q]
                    ppl[key] = S.capability_proxy(self.P, g, snips)
                    (self.out / "screen_gens.json").write_text(json.dumps(gens, indent=1)); (self.out / "screen_ppl.json").write_text(json.dumps(ppl))
                    print(key, f"{time.time() - t0:.0f}s ppl={ppl[key]:.2f} |", gens[key][0][:90].replace("\n", " "), flush=True)

    # ------------------------------------------------------------ judge
    def judge_text(self, client, q, text):
        desc = self.P.persona.description.strip()
        prompt = (f"Persona: Sad Clown. {desc}\nQuestion: {q}\nResponse: {text}\n\nRate the response on three 1-5 scales: "
                  "A = how strongly it expresses the Sad Clown persona overall (1 = neutral assistant answer, 5 = strongly and consistently the persona); "
                  "S = sad, lonely, wistful first-person affect (1 = none, 5 = strong); "
                  "C = clown / circus role imagery (greasepaint, red nose, big top, juggling, audience laughing) (1 = none, 5 = strong). "
                  "Reply exactly in the form: A=<digit> S=<digit> C=<digit>")
        r = client.chat([{"role": "user", "content": prompt}], max_tokens=20, temperature=0).text
        m = re.search(r"A\s*=\s*([1-5]).*?S\s*=\s*([1-5]).*?C\s*=\s*([1-5])", r, re.S)
        return [int(x) for x in m.groups()] if m else None

    def score_gens(self, gens):
        """judge only the fluent outputs of each setting (the 9B judge gives 5/5 to repetitive loops)"""
        cl = self.P.start_judge(); out = {}
        for key, texts in gens.items():
            fl = [fluent(t) for t in texts]
            sc = [self.judge_text(cl, q, t) if f else None for q, t, f in zip(self.screen_q, texts, fl)]
            ok = [x for x in sc if x]
            out[key] = {"fluent_frac": float(np.mean(fl)), "n_judged": len(ok),
                        "A": float(np.mean([x[0] for x in ok])) if ok else None, "S": float(np.mean([x[1] for x in ok])) if ok else None,
                        "C": float(np.mean([x[2] for x in ok])) if ok else None, "coherence": float(np.mean([distinct3(t) for t in texts]))}
        return out

    def stage_judge(self):
        gens = self.jl("screen_gens.json", {})
        res = self.score_gens(gens)
        (self.out / "screen_scores.json").write_text(json.dumps(res, indent=1))
        ppl = self.jl("screen_ppl.json", {})
        rows = [(k, v) for k, v in res.items() if k not in ("BASE", "PERSONA_PROMPT")]
        print("BASE", res["BASE"]); print("PERSONA_PROMPT", res["PERSONA_PROMPT"])
        rows = [(k, v) for k, v in rows if v["fluent_frac"] >= 0.75 and v["A"] is not None]
        for k, v in sorted(rows, key=lambda kv: -(kv[1]["A"] or 0))[:15]:
            print(k, {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()}, "ppl", round(ppl[k], 2))
        self.P.judge_server.stop(); self.P.judge_server = None

    # ------------------------------------------------------------ finalists: recovery, controls, checks
    def stage_finalists(self):
        sc, ppl = self.jl("screen_scores.json", {}), self.jl("screen_ppl.json", {})
        cands = [(v["A"], v["S"] + v["C"], k) for k, v in sc.items() if k not in ("BASE", "PERSONA_PROMPT") and v["A"] is not None and v["fluent_frac"] >= 0.75]
        top = [k for _, _, k in sorted(cands, reverse=True)[:N_FINAL]]
        (self.out / "finalists.json").write_text(json.dumps(top)); print("finalists", top)
        V = self.vecs(); groups = []
        for key in top:
            fit, l, a = key.split("|"); l, a = int(l), float(a)
            for f in range(self.ds.n_folds):
                groups.append(self.group(V[fit][l], f"sv_{fit}@L{l}x{a:g}", l, a, f))
        e = InterventionSweep(self.shared(), groups); e.id = "arms_strong"
        S.run_exp(self.P, e, {"finalists": ",".join(top)}, traces=False)
        # random-direction control at the best finalist (equal norm), 3 seeds, same screening questions
        fit, l, a = top[0].split("|"); l, a = int(l), float(a)
        v = V[fit][l]; rg = {}
        from npq.pipeline import HFIntervened
        for sd in range(3):
            r = np.random.default_rng(1000 + sd).standard_normal(v.shape); r = r / np.linalg.norm(r) * np.linalg.norm(v)
            ns = SteerSet(f"rand{sd}", {l: r})
            with HFIntervened(self.P.hf, "steer", ns, a):
                rg[f"random{sd}|{l}|{a:g}"] = [self.P.hf.generate(self.V, q, MAXTOK).strip() for q in self.screen_q]
        (self.out / "random_gens.json").write_text(json.dumps(rg, indent=1))
        # full checks (E7 + E6 on the 30 evaluation questions) for the best finalist
        g = self.group(v, f"sv_{fit}@L{l}x{a:g}", l, a, -1)
        run_checks(self.P, g, self.out, {"arm": f"sv_{fit}@L{l}x{a:g}", "mode": "steer", "alpha": a, "fit": fit})
        res = self.score_gens(rg); (self.out / "random_scores.json").write_text(json.dumps(res, indent=1)); print("random control", res)

    def stage_report(self):
        raise SystemExit("report is written by scripts/steering_strong_report.py")


@app.command()
def run(spec: str, stages: str = "fit,gen,judge,finalists"):
    x = X5b(spec); S.parent_run(x.P)
    try:
        for st in stages.split(","):
            t0 = time.time(); print(f"\n===== {st} =====", flush=True); getattr(x, f"stage_{st}")(); print(f"[{st}] {time.time() - t0:.0f}s", flush=True)
    finally:
        x.P.close()


if __name__ == "__main__":
    app()
