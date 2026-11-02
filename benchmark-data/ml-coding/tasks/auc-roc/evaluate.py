import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import numpy as np
from sklearn.metrics import roc_auc_score
f = ns["roc_auc"]
rng = np.random.default_rng(2)
for n in (2, 10, 500, 3000):
    y = rng.integers(0, 2, n)
    if y.min() == y.max(): y[0] = 1 - y[0]
    s = rng.normal(size=n) + y * 0.7
    assert abs(f(y, s) - roc_auc_score(y, s)) < 1e-12, ("random", n)
    st = np.round(s, 1)
    assert abs(f(y, st) - roc_auc_score(y, st)) < 1e-12, ("ties", n)
y = [0, 0, 1, 1]
assert f(y, [0.1, 0.2, 0.8, 0.9]) == 1.0 and f(y, [0.9, 0.8, 0.2, 0.1]) == 0.0 and abs(f(y, [0.5] * 4) - 0.5) < 1e-12
assert abs(f(np.array([True, False, True]), np.array([0.2, 0.1, 0.9])) - 1.0) < 1e-12
for bad in ([1, 1, 1], [0, 0]):
    try:
        f(bad, [0.1] * len(bad))
    except ValueError:
        pass
    else:
        raise AssertionError("single-class input must raise ValueError")
print("ok")
