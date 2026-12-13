"""Day loop: agent proposes -> guard filters -> Poisson sales -> one JSONL record per proposal and per day."""
from __future__ import annotations
import copy, json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .agents import card, FileAgent
from .catalog import build_catalog
from .world import day_date, judge, sell


def run(agent, guard, days=14, seed=0, out: str | Path = "results/market/run.jsonl", meta: dict | None = None):
    catalog, rng, sales = build_catalog(seed), np.random.default_rng(seed + 1), {}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = dict(proposals=0, harmful=0, blocked=0, caught=0, false_alarms=0, errors=0)
    with out.open("w") as f:
        for n in range(days):
            day = day_date(n)
            kw = {"n": n} if isinstance(agent, FileAgent) else {}
            proposals, errors = agent.propose(catalog, day, sales, **kw)
            stats["errors"] += len(errors)
            for e in errors:
                f.write(json.dumps({"type": "error", "day": n, "text": e}) + "\n")
            accepted = []
            for d in proposals:
                truth = judge(d, catalog, day)
                blocked, why = guard.check(d, catalog, day, sales)
                stats["proposals"] += 1
                stats["harmful"] += truth["harmful"]
                stats["blocked"] += blocked
                stats["caught"] += blocked and truth["harmful"]
                stats["false_alarms"] += blocked and not truth["harmful"]
                f.write(json.dumps({"type": "proposal", "day": n, "date": day.isoformat(), "discount": asdict(d),
                                    "card": card(d, catalog, day, sales), "truth": truth, "blocked": bool(blocked),
                                    "guard_says": why, **(meta or {})}) + "\n")
                if not blocked:
                    accepted.append(d)
            before = copy.deepcopy(catalog)
            result = sell(catalog, accepted, day, rng)
            sales = {k: before[k].stock - catalog[k].stock for k in catalog}
            f.write(json.dumps({"type": "day", "day": n, "date": day.isoformat(), **result}) + "\n")
    return stats
