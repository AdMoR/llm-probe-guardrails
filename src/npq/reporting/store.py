from __future__ import annotations
import json
from pathlib import Path


class ResultStore:
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)

    def experiments(self) -> list[str]:
        return sorted(p.name for p in self.run_dir.iterdir() if (p / "summary.json").exists())

    def summary(self, exp: str) -> dict:
        return json.loads((self.run_dir / exp / "summary.json").read_text())

    def records(self, exp: str) -> list[dict]:
        f = self.run_dir / exp / "records.jsonl"
        return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []

    def meta(self) -> dict:
        f = self.run_dir / "run_meta.json"
        return json.loads(f.read_text()) if f.exists() else {}
