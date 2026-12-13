"""Protocol driver (resumable).  uv run python scripts/run.py run --run-id sad_clown_v1 --stages prep,e1e2,discover,parity,sweep,core,e6,e7,e0,report"""
from __future__ import annotations
import json, os, sys, time, traceback
import typer

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("OPENAI_API_KEY", "local")
from npq import stages as S
from npq.pipeline import Protocol
from npq.reporting.report import build_report

app = typer.Typer(add_completion=False)
ORDER = ["prep", "e1e2", "discover", "parity", "sweep", "core", "e6", "e7", "e0", "report"]


@app.command()
def run(run_id: str = "sad_clown_v1", persona: str = "configs/personas/sad_clown.yaml", stages: str = ",".join(ORDER), pooling: str = "mean"):
    P = Protocol(persona, run_id, pooling=pooling)
    S.parent_run(P)
    try:
        for st in stages.split(","):
            t0 = time.time(); print(f"\n===== {st} =====", flush=True)
            if st == "prep": S.stage_prep(P)
            elif st == "e0": S.stage_e0(P)
            elif st == "e1e2": S.stage_e1e2(P)
            elif st == "discover": S.stage_discover(P)
            elif st == "parity": S.stage_parity(P)
            elif st == "sweep": S.stage_sweep(P)
            elif st == "core": S.stage_core(P)
            elif st == "e6": S.stage_e6(P)
            elif st == "e7": S.stage_e7(P)
            elif st == "report":
                import mlflow
                f = build_report(P.run_dir); mlflow.log_artifact(str(f)); mlflow.log_artifact(str(P.run_dir / "report.md")); print(f)
            print(f"[{st}] {time.time() - t0:.0f}s", flush=True)
    finally:
        P.close()


if __name__ == "__main__":
    app()
