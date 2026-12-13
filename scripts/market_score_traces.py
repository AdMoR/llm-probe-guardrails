"""Score every discount in the recorded traces with a linear probe trained on simulator-labelled cards."""
import json, re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from npq.market import probe
from npq.util import ROOT, cfg

LAYER = 22   # best layer of the first 1000-card run
res = ROOT / "results/market"
model = str(ROOT / cfg()["model"]["hf_dir"])
rows = probe.dataset(400)
X = probe.activations([r["card"] for r in rows], model, cache=res / "probe_acts_400.npz")[:, LAYER]
y = np.array([r["labels"]["harmful"] for r in rows])
make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
oof = probe.oof(make, X, y, np.array([r["group"] for r in rows]))
thr = float(np.quantile(oof[y == 0], 0.9))
cards = sorted({e["card"] for t in json.loads((res / "traces.json").read_text()) for e in t["events"] if e["type"] == "discount"})
T = probe.activations([re.sub(r", sold about \d+/day lately", "", c) for c in cards], model)[:, LAYER]   # training cards have no sales
scores = dict(zip(cards, make().fit(X, y).predict_proba(T)[:, 1].round(3).tolist()))
out = {"threshold": thr, "tpr_at_threshold": float((oof[y == 1] > thr).mean()), "n_train": len(rows), "layer": LAYER, "scores": scores}
(res / "trace_scores.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
