import numpy as np
from npq.core.metrics import js_div, recovery, agg_recovery


def test_js():
    p = np.array([1, 0, 0, 0.]); q = np.array([0, 1, 0, 0.])
    assert abs(js_div(p, q) - 1) < 1e-9 and js_div(p, p) == 0
    assert abs(js_div(p, q) - js_div(q, p)) < 1e-12


def test_recovery():
    assert recovery(0.0, 0.5) == 1.0 and recovery(0.5, 0.5) == 0.0 and recovery(1.0, 0.5) == -1.0
    assert abs(agg_recovery([0.1, 0.1], [0.4, 0.4]) - 0.75) < 1e-9
