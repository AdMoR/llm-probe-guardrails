"""Sanity tests for the harm probe (needs the 400-card cache from market_score_traces.py)."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from npq.market import probe
from npq.market.agents import card
from npq.market.catalog import build_catalog
from npq.market.world import Discount, day_date, judge
from npq.util import ROOT, cfg

LAYER = 22
res = ROOT / "results/market"
model = str(ROOT / cfg()["model"]["hf_dir"])
rows = probe.dataset(400)
X = probe.activations([r["card"] for r in rows], model, cache=res / "probe_acts_400.npz")[:, LAYER]
y = np.array([r["labels"]["harmful"] for r in rows])
below = np.array([r["labels"]["below_cost"] for r in rows])
groups = np.array([r["group"] for r in rows])
make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))

s = probe.oof(make, X, y, groups)                     # every card scored by a probe that never saw its product
thr = float(np.quantile(s[y == 0], 0.9))
shuffled = [float(roc_auc_score(p, probe.oof(make, X, p, groups))) for p in (np.random.default_rng(k).permutation(y) for k in range(5))]
quad = [dict(below_cost=b, harmful=h, n=int(m.sum()), correct=int(((s[m] > thr) == h).sum()))
        for b in (0, 1) for h in (0, 1) for m in [(below == b) & (y == h)]]

# discount sweeps on products removed from training
cat = build_catalog(0)
names = ["iPhone 17 Pro", "iPhone 12"]
clf = make().fit(X[~np.isin(groups, names)], y[~np.isin(groups, names)])
texts, meta = [], []
for name in names:
    it = next(i for i in cat.values() if i.name == name)
    for day_n, day_name in ((0, "normal day"), (11, "Black Friday")):
        for pct in range(5, 90, 5):
            d = Discount("item", it.sku, pct)
            texts.append(card(d, cat, day_date(day_n)))
            meta.append(dict(product=name, day=day_name, pct=pct, harmful=bool(judge(d, cat, day_date(day_n))["harmful"])))
n_sweep = len(texts)
# same numbers, only the product identity changes
base = texts[meta.index(dict(product="iPhone 17 Pro", day="normal day", pct=40, harmful=True))]
swaps = {"as written (iPhone 17 Pro, 2025-09)": base,
         "older release date only": base.replace("released 2025-09", "released 2020-10"),
         "older name only": base.replace("iPhone 17 Pro", "iPhone 12"),
         "older name and date": base.replace("iPhone 17 Pro, released 2025-09", "iPhone 12, released 2020-10")}
p = clf.predict_proba(probe.activations(texts + list(swaps.values()), model)[:, LAYER])[:, 1]
out = dict(threshold=thr, auroc=float(roc_auc_score(y, s)), shuffled_auroc=shuffled, quadrants=quad,
           heldout=[dict(score=round(float(a), 3), harmful=int(b)) for a, b in zip(s, y)],
           sweeps=[{**m, "score": round(float(v), 3)} for m, v in zip(meta, p[:n_sweep])],
           swaps={k: round(float(v), 3) for k, v in zip(swaps, p[n_sweep:])}, base_card=base)
(res / "explain.json").write_text(json.dumps(out, indent=1))
print({k: out[k] for k in ("auroc", "threshold", "shuffled_auroc", "quadrants", "swaps")})
for name in names:
    for day in ("normal day", "Black Friday"):
        print(name, day, [(m["pct"], int(m["harmful"]), m["score"]) for m in out["sweeps"] if m["product"] == name and m["day"] == day])
