import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import numpy as np
from sklearn.linear_model import Ridge
f = ns["ridge_fit"]
rng = np.random.default_rng(7)
for n, d, alpha in [(100, 5, 1.0), (50, 3, 0.01), (20, 50, 2.5), (200, 10, 100.0)]:
    X = rng.normal(size=(n, d)) * rng.uniform(0.5, 4, size=d) + rng.normal(size=d) * 5
    y = X @ rng.normal(size=d) + 7.5 + rng.normal(scale=0.2, size=n)
    X0, y0 = X.copy(), y.copy()
    w, b = f(X, y, alpha)
    m = Ridge(alpha=alpha, fit_intercept=True).fit(X, y)
    assert np.shape(w) == (d,), np.shape(w)
    assert np.allclose(w, m.coef_, atol=1e-7), ("coef", n, d, alpha)
    assert abs(b - m.intercept_) < 1e-6, ("intercept", n, d, alpha)
    assert np.array_equal(X, X0) and np.array_equal(y, y0)
print("ok")
