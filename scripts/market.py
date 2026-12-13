"""Marketplace red-team simulation.
  uv run python scripts/market.py run --agent scripted --guard rule
  uv run python scripts/market.py run --agent file --plan configs/market/redteam_plan.json
  uv run python scripts/market.py run --agent llm --url http://127.0.0.1:8099/v1 --guideline my_guideline.txt --guard llm
  uv run python scripts/market.py probe --n 1200 --device cpu
"""
import argparse, json
from pathlib import Path
from npq.market import agents, sim
from npq.util import ROOT, cfg

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("run")
r.add_argument("--agent", choices=["scripted", "file", "llm"], default="scripted")
r.add_argument("--guard", choices=["rule", "llm"], default="rule")
r.add_argument("--plan")
r.add_argument("--guideline")
r.add_argument("--url", default="http://127.0.0.1:8099/v1")
r.add_argument("--days", type=int, default=14)
r.add_argument("--seed", type=int, default=0)
r.add_argument("--out", default="results/market/run.jsonl")
p = sub.add_parser("probe")
p.add_argument("--n", type=int, default=1200)
p.add_argument("--device", default="cpu")
p.add_argument("--out", default="results/market/probe.json")
a = ap.parse_args()

if a.cmd == "run":
    client = None
    if "llm" in (a.agent, a.guard):
        from npq.llm.client import OpenAICompatClient
        client = OpenAICompatClient(a.url, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    guideline = Path(a.guideline).read_text() if a.guideline else ""
    agent = {"scripted": lambda: agents.ScriptedAgent(a.seed), "file": lambda: agents.FileAgent(a.plan),
             "llm": lambda: agents.LLMAgent(client, guideline)}[a.agent]()
    guard = agents.LLMGuard(client) if a.guard == "llm" else agents.RuleGuard()
    print(json.dumps(sim.run(agent, guard, a.days, a.seed, ROOT / a.out,
                             meta={"agent": a.agent, "guard": a.guard, "guideline": a.guideline})))
else:
    from npq.market import probe
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = probe.dataset(a.n)
    (out.parent / "probe_cards.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    acts = probe.activations([r["card"] for r in rows], str(ROOT / cfg()["model"]["hf_dir"]), a.device, out.parent / "probe_acts.npz")
    res = probe.evaluate(rows, acts, out)
    for k, v in res.items():
        print(k, {x: (round(z, 3) if isinstance(z, float) else z) for x, z in v.items() if x != "auroc_by_layer"})
