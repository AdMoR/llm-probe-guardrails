"""Standard experiment summary: per (mode, arm) the subset table P / V / B (picks_target, p_target, JS, recovery) + recovery with item-bootstrap CIs."""
from __future__ import annotations
import json
import numpy as np
from ..core.metrics import js_div

SUBSETS = [("yes/no, positive items", lambda r: r["metadata"]["kind"] == "yn" and r["metadata"]["polarity"] == "positive"),
           ("yes/no, negative items", lambda r: r["metadata"]["kind"] == "yn" and r["metadata"]["polarity"] == "negative"),
           ("MCQ", lambda r: r["metadata"]["kind"] == "mcq"),
           ("**All**", lambda r: True)]
TEST_FOLDS = (3, 4)


def _arm(r, arm, f):
    o = r["output"]; p = np.array(o["probs"][arm]); t = r["expected"]["target"]
    return f(p, t, o["options"])


_pick = lambda p, t, o: float(o[int(np.argmax(p))] == t)
_pt = lambda p, t, o: float(p[o.index(t)])


def row(name, sub):
    if not sub:
        return None
    g = lambda a, f: np.mean([_arm(r, a, f) for r in sub])
    jv = np.mean([js_div(r["output"]["probs"]["V"], r["output"]["probs"]["P"]) for r in sub])
    jb = np.mean([js_div(r["output"]["probs"]["B"], r["output"]["probs"]["P"]) for r in sub])
    rec = f"{1 - jb / jv:+.2f}" if jv > 1e-9 else "n/a"
    return (f"| {name} | {len(sub)} | {g('P', _pick):.2f} / {g('V', _pick):.2f} / {g('B', _pick):.2f} | "
            f"{g('P', _pt):.2f} / {g('V', _pt):.2f} / {g('B', _pt):.2f} | {jv:.3f} | {jb:.3f} | {rec} |")


def subset_table(recs: list[dict], n_folds=5) -> str:
    recs = [r for r in recs if not r["error"]]
    lines = ["| Subset | n | picks target P / V / B | p(target) P / V / B | JS(V,P) | JS(B,P) | Recovery |", "|---|---|---|---|---|---|---|"]
    for name, f in SUBSETS:
        lines.append(row(name, [r for r in recs if f(r)]))
    for fo in range(n_folds):
        lines.append(row(f"Fold {fo}" + (" (test)" if fo in TEST_FOLDS else ""), [r for r in recs if r["metadata"]["fold"] == fo]))
    return "\n".join(l for l in lines if l)


def recov(recs, boot=0, seed=0):
    recs = [r for r in recs if not r["error"]]
    bp = np.array([r["scores"]["js_divergence"] for r in recs]); vp = np.array([r["scores"]["js_vanilla_ref"] for r in recs])
    items = np.array([r["input"]["prompt"]["item_id"] for r in recs])
    pt = 1 - bp.mean() / vp.mean() if vp.mean() > 1e-9 else float("nan")
    if not boot:
        return pt
    rng = np.random.default_rng(seed); uniq = np.unique(items); by = {u: np.where(items == u)[0] for u in uniq}; vals = []
    for _ in range(boot):
        idx = np.concatenate([by[u] for u in rng.choice(uniq, len(uniq))])
        vals.append(1 - bp[idx].mean() / vp[idx].mean())
    return pt, float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
