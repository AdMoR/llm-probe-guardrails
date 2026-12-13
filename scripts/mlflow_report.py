"""Build the consolidated report purely from MLflow (sqlite store): per-case records of every evaluation run are downloaded from the run
artefacts and rebuilt into the standard P/V/B subset tables.   uv run python scripts/mlflow_report.py [--backfill-e7]"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
import typer
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
from npq.util import ROOT
from npq.reporting.unit_report import subset_table, recov

app = typer.Typer(add_completion=False)
URI = f"sqlite:///{ROOT}/mlflow.db"
EXP = "npq/sad_clown"
ORDER = ["sad_clown_last", "decomp_v1", "x1_attention", "x2_large", "x3_detailed", "x4_clamp", "x5_steering", "x5b_strong"]
TITLES = {"sad_clown_last": "Pilot - whole-persona MLP neurons (20 items)", "decomp_v1": "decomp_v1 - clown role + sad affect axes, MLP (20 items)",
          "x1_attention": "X1 - attention edits added to MLP", "x2_large": "X2 - larger dataset (60 items, 900 prompts)",
          "x3_detailed": "X3 - detailed prompts (+ whole-persona arm)", "x4_clamp": "X4 - always-on clamp vs additive (mean pooling)",
          "x5b_strong": "X5b - strong steering vectors (layer 3, selected on judged free generation)", "x5_steering": "X5 - residual-stream steering-vector baseline (fit F1 generated text, F2 dataset prompts)"}


def client():
    mlflow.set_tracking_uri(URI)
    return mlflow.MlflowClient()


def children(c, parent):
    exp = c.get_experiment_by_name(EXP).experiment_id
    rs = c.search_runs([exp], filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'", max_results=500, order_by=["attributes.start_time ASC"])
    return [r for r in rs if r.info.status == "FINISHED"]


def parents(c):
    exp = c.get_experiment_by_name(EXP).experiment_id
    rs = c.search_runs([exp], max_results=500)
    return {r.info.run_name: r for r in rs if not r.data.tags.get("mlflow.parentRunId") and r.info.run_name in ORDER}


def fetch_records(c, run, tmp: Path):
    name = run.info.run_name
    p = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path=f"{name}/records.jsonl", dst_path=str(tmp / run.info.run_id))
    return [json.loads(l) for l in open(p)]


@app.command()
def run(backfill_e7: bool = False, out: str = "docs/experiments/MLFLOW_REPORT.md"):
    c = client(); P = parents(c)
    tmp = Path(os.environ.get("TMPDIR", "/tmp/claude-1000/-media-amor-data-code-dw-neuron-personality-qwen/785c6764-e5c0-498b-bc0a-06543891096f/scratchpad")) / "mlflow_dl"
    tmp.mkdir(parents=True, exist_ok=True)
    if backfill_e7:   # E7 of the X runs was computed in the HF engine and written to checks.json only: log it to the parent run
        for rid in ("x1_attention", "x2_large", "x3_detailed", "x4_clamp", "x5_steering", "x5b_strong"):
            if "e7.acc_V" in P[rid].data.metrics: continue
            ck = json.loads((ROOT / "results" / rid / "exp" / "checks.json").read_text())
            with mlflow.start_run(run_id=P[rid].info.run_id):
                mlflow.log_metrics({f"e7.{k}": v for k, v in ck["e7"].items()})
                mlflow.set_tags({"e7.arm": ck["arm"], "e7.mode": ck["mode"], "e7.source": "checks.json backfill"})
        P = parents(c)
    L = ["# MLflow report - Sad Clown persona neuron baking", "",
         f"*Built {time.strftime('%Y-%m-%d %H:%M')} by `scripts/mlflow_report.py` from the MLflow store `{URI.replace(str(ROOT) + '/', '')}`, experiment `{EXP}`. "
         "Every number below was recomputed from the per-case `records.jsonl` artefacts of the MLflow runs (P / V / B option probabilities), "
         "not from the results folders. Standard table definitions: `.claude/skills/experiment-protocol/SKILL.md`.*", "",
         "Recovery = 1 - mean JS(B,P) / mean JS(V,P). Test = folds 3-4. 95% CIs: bootstrap over items (2000). Random rows pool the 3 seeds.", ""]
    src = ["## Source runs", "| Experiment | Parent run | Evaluation runs used (run id, name) |", "|---|---|---|"]
    summary, body, checks = [], [], []
    for name in ORDER:
        if name not in P:
            continue
        par = P[name]; kids = children(c, par)
        ev = [k for k in kids if k.info.run_name in ("arms_mult", "arms_addi", "arms_clam", "arms_steer", "arms_strong", "D_arms_mult", "D_arms_addi", "E3", "E5")]
        src.append(f"| {name} | `{par.info.run_id[:8]}` | " + ", ".join(f"`{k.info.run_id[:8]}` {k.info.run_name}" for k in ev) + " |")
        body += [f"## {TITLES[name]}", ""]
        for k in ev:
            recs = fetch_records(c, k, tmp)
            nf = max(r["metadata"]["fold"] for r in recs) + 1
            arms = {}
            for r in recs:
                m = r["metadata"]; sel = m["selector"]
                if name == "sad_clown_last":
                    key = ("whole-persona" if m.get("control") == "baked" else "random") + f" ({m['mode']}, k={m['k']}, s={m['strength']:g})"
                    mode = m["mode"]
                elif sel.startswith("random"):
                    key = "random" + (f" [{sel.split('[')[1].split(']')[0]}]" if "[" in sel else " (matched to clown+sad)"); mode = m["mode"]
                else:
                    key, mode = sel, m["mode"]
                arms.setdefault((mode, key), []).extend([r])
            for (mode, key), rs in sorted(arms.items(), key=lambda t: (t[0][0], t[0][1].startswith("random"), t[0][1])):
                row = {sp: recov([r for r in rs if r["metadata"]["fold"] in fo], boot=2000) for sp, fo in (("tune", (0, 1, 2)), ("test", (3, 4)), ("all", range(nf)))}
                mcq = recov([r for r in rs if r["metadata"]["kind"] == "mcq"])
                okr = [r for r in rs if not r["error"]]
                pk = lambda a: float(np.mean([r["scores"][f"{a}/picks_target"] for r in okr if r["metadata"]["kind"] == "mcq"]))
                summary.append((name, mode, key, row, mcq, pk("P"), pk("V"), pk("B")))
                if not key.startswith("random"):
                    body += [f"### {name} - {mode} - {key}", subset_table(rs, nf), ""]
        # secondary checks from MLflow
        e6 = [k for k in kids if k.info.run_name in ("e6", "E6", "D_e6")]
        e6 = e6[-1] if e6 else None
        g = lambda r, key: r.data.metrics.get(key) if r else None
        pm = par.data.metrics
        checks.append((name, par, e6, pm))
    L += src + ["", "## Recovery summary (all arms, from MLflow records)",
                "| Run | Mode | Arm | tune (0-2) | test (3-4) [95% CI] | all folds [95% CI] | MCQ-only (all) | MCQ picks target P / V / B |", "|---|---|---|---|---|---|---|---|"]
    f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    for name, mode, key, row, mcq, p, v, b in summary:
        L.append(f"| {name} | {mode} | {key} | {row['tune'][0]:+.2f} | {f(row['test'])} | {f(row['all'])} | {mcq:+.2f} | {p:.2f} / {v:.2f} / {b:.2f} |")
    L += ["", "## Secondary checks (MLflow metrics)", "| Run | E7 arm (mode) | MMLU+HellaSwag V -> B | WikiText ppl ratio | Free-gen adherence P / V / B | Identified as Sad Clown P / V / B |", "|---|---|---|---|---|---|"]
    for name, par, e6, pm in checks:
        def e6m(k):
            if e6 is None: return "-"
            for key in (f"e6.{k}", f"E6.{k}", f"D_e6.{k}"):
                if key in e6.data.metrics: return f"{e6.data.metrics[key]:.2f}"
            return "-"
        e7 = (f"{pm['e7.acc_V'] * 100:.1f} -> {pm['e7.acc_B'] * 100:.1f}", f"{pm['e7.ppl_ratio']:.3f}", f"{par.data.tags.get('e7.arm', '')} ({par.data.tags.get('e7.mode', '')})") if "e7.acc_V" in pm else None
        if e7 is None:   # pilot / decomp: E7 logged by run_exp as E7.* / D_e7.* in a child run
            kid = [k for k in children(c, par) if k.info.run_name in ("E7", "D_e7")]
            if kid:
                m = kid[-1].data.metrics; pre = kid[-1].info.run_name
                e7 = (f"{m[pre + '.accuracy/V'] * 100:.1f} -> {m[pre + '.accuracy/B'] * 100:.1f}", f"{m[pre + '.ppl_ratio']:.3f}", {"sad_clown_last": "whole-persona (multiplicative, k=1024, a=3)", "decomp_v1": "clown+sad@1 (multiplicative)"}.get(name, "-"))
        pre = e6.info.run_name if e6 else ""
        gm = lambda k: f"{e6.data.metrics[pre + '.' + k]:.2f}" if e6 and (pre + "." + k) in e6.data.metrics else "-"
        L.append(f"| {name} | {e7[2] if e7 else '-'} | {e7[0] if e7 else '-'} | {e7[1] if e7 else '-'} | "
                 f"{gm('persona_adherence/P')} / {gm('persona_adherence/V')} / {gm('persona_adherence/B')} | "
                 f"{gm('identified_as_target/P')} / {gm('identified_as_target/V')} / {gm('identified_as_target/B')} |")
    L += ["", "# Standard summary tables (raw scores over P, V, B; each fold = its held-out prompts)", ""] + body
    Path(ROOT / out).write_text("\n".join(L))
    print("wrote", ROOT / out, len(L), "lines")


if __name__ == "__main__":
    app()
