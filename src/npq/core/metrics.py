import numpy as np


def js_div(p, q) -> float:
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(np.clip(a, 1e-12, None) / np.clip(b, 1e-12, None)), 0.0)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)  # base 2 -> in [0, 1]


def recovery(js_bp: float, js_vp: float) -> float:
    return 1.0 - js_bp / js_vp


def agg_recovery(js_bp: list[float], js_vp: list[float]) -> float:
    """ratio of means: 1 - mean JS(B,P) / mean JS(V,P)"""
    d = float(np.mean(js_vp))
    return float("nan") if d <= 1e-9 else 1.0 - float(np.mean(js_bp)) / d
