import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import warnings
import numpy as np
f, sig = ns["train_logreg"], ns["sigmoid"]
rng = np.random.default_rng(9)
n = 600
X = rng.normal(size=(n, 3)) * np.array([1.0, 2.0, 0.5])
logit = X @ np.array([2.0, -1.0, 3.0]) + 4.0
y = (logit + rng.logistic(size=n) * 0.5 > 0).astype(float)
w, b = f(X, y, lr=0.1, epochs=300, seed=0)
p = 1 / (1 + np.exp(-(X @ w + b)))
acc = ((p > 0.5) == y).mean()
loss = -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)).mean()
assert acc > 0.93, f"accuracy {acc:.3f}"
assert loss < 0.30, f"loss {loss:.3f}"
assert b > 1.0, f"intercept not learned: b={b:.3f}"
assert w[0] > 0 and w[1] < 0 and w[2] > 0, w
w2, b2 = f(X, y, lr=0.1, epochs=300, seed=0)
assert np.array_equal(w, w2) and b == b2
with warnings.catch_warnings():
    warnings.simplefilter("error")
    out = sig(np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0]))
assert np.allclose(out, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-12)
print("ok")
