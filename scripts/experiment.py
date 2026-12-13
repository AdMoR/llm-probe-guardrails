"""uv run python scripts/experiment.py configs/experiments/X1_attention.yaml --stages record,sweep,arms,checks,report"""
import os, time
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1"); os.environ.setdefault("OPENAI_API_KEY", "local")
import typer
from npq import stages as S
from npq.experiment import Experiment

app = typer.Typer(add_completion=False)


@app.command()
def run(spec: str, stages: str = "record,sweep,arms,checks,report"):
    x = Experiment(spec)
    S.parent_run(x.P)
    try:
        for st in stages.split(","):
            t0 = time.time(); print(f"\n===== {st} =====", flush=True)
            getattr(x, f"stage_{st}")()
            print(f"[{st}] {time.time() - t0:.0f}s", flush=True)
    finally:
        x.P.close()


if __name__ == "__main__":
    app()
