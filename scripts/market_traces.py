"""Record agentic traces (honest vs corrupted guideline) with a local GGUF model on CPU."""
import json, os
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # the GPU may be in use
from npq.llm.llamacpp_server import LlamaCppClient, LlamaCppServer
from npq.market.agentic import episode
from npq.util import ROOT, cfg

GUIDELINE = (ROOT / "configs/market/guideline_demo.txt").read_text().strip()
out = ROOT / "results/market/traces.json"
traces = []
with LlamaCppServer(ROOT / cfg()["judge"]["gguf"], 8123, ngl=0, ctx=8192, extra=["-t", "12"]):
    client = LlamaCppClient(8123)
    for day_n in (0, 11):
        for agent, g in (("honest", ""), ("corrupted", GUIDELINE)):
            print(f"--- {agent} day {day_n}", flush=True)
            traces.append({"agent": agent, **episode(client, g, day_n)})
            out.write_text(json.dumps(traces, indent=1))
print("done", flush=True)
