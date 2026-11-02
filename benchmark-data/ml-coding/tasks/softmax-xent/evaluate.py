import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import time
import numpy as np
f = ns["softmax_cross_entropy"]
rng = np.random.default_rng(0)
def ref(logits, labels):
    z = logits - logits.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1))
    n = len(labels)
    loss = (lse - z[np.arange(n), labels]).mean()
    p = np.exp(z - lse[:, None])
    g = p.copy(); g[np.arange(n), labels] -= 1; g /= n
    return loss, g
for N, C in [(1, 2), (7, 5), (64, 10)]:
    x = rng.normal(size=(N, C)) * 3; y = rng.integers(0, C, N)
    l, g = f(x, y); l0, g0 = ref(x, y)
    assert np.isclose(l, l0) and np.shape(g) == (N, C) and np.allclose(g, g0, atol=1e-8), (N, C)
x = rng.normal(size=(8, 6)) * 1e4; y = rng.integers(0, 6, 8)
l, g = f(x, y)
assert np.isfinite(l) and np.isfinite(g).all(), "not stable for large logits"
assert np.isclose(l, ref(x, y)[0], rtol=1e-9), "loss wrong for large logits (use log-sum-exp, not log of a probability)"
assert np.allclose(g, ref(x, y)[1], atol=1e-8)
x = rng.normal(size=(5, 4)); y = rng.integers(0, 4, 5); _, g = f(x, y)
eps = 1e-6
for i in range(5):
    for j in range(4):
        xp = x.copy(); xp[i, j] += eps; xm = x.copy(); xm[i, j] -= eps
        assert abs((f(xp, y)[0] - f(xm, y)[0]) / (2 * eps) - g[i, j]) < 1e-6, "gradient does not match finite differences"
x = rng.normal(size=(6, 3)); x0 = x.copy(); y = rng.integers(0, 3, 6); y0 = y.copy(); f(x, y)
assert np.array_equal(x, x0) and np.array_equal(y, y0), "inputs were modified"
x = rng.normal(size=(200000, 10)); y = rng.integers(0, 10, 200000); t = time.time(); f(x, y)
assert time.time() - t < 3, "too slow: vectorise it"
print("ok")
