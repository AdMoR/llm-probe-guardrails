import mlflow
from npq.core import Evaluation, RunContext, FnScorer
from npq.core.types import EvalCase


class Dummy(Evaluation):
    id = "DUMMY"

    def data(self):
        return [EvalCase(id=f"c{i}", input=i, expected=i * 2, metadata={"parity": i % 2}) for i in range(6)]

    def task(self, input, hooks):
        hooks.metadata["x"] = 1
        return input * 2

    def scorers(self):
        return [FnScorer("exact", lambda i, o, e, m: float(o == e))]

    def group_keys(self):
        return ["parity"]


def test_dummy_mlflow(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/m.db")
    mlflow.set_experiment("t")
    with mlflow.start_run():
        s = Dummy().run(RunContext(run_dir=tmp_path, persona="p"))
    assert s.scores["exact"].mean == 1.0 and s.n == 6
    assert (tmp_path / "DUMMY" / "records.jsonl").exists()
    assert set(s.by["parity"]) == {"0", "1"}


def test_dummy_nomlflow(tmp_path):
    s = Dummy().run(RunContext(run_dir=tmp_path, persona="p", use_mlflow=False))
    assert s.scores["exact"].mean == 1.0
