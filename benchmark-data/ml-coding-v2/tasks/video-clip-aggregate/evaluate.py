import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import numpy as np
f = ns["aggregate_clip_scores"]
def ref(s, method, w=None):
    s = np.asarray(s, float); w = np.ones(len(s)) if w is None else np.asarray(w, float); w = w / w.sum()
    if method == "mean_prob":
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); v = (w[:, None] * p).sum(0)
    elif method == "mean_logit": v = (w[:, None] * s).sum(0)
    elif method == "max": v = s.max(0)
    else:
        v = np.zeros(s.shape[1]); np.add.at(v, s.argmax(1), w)
    return int(np.argmax(v)), v
rng = np.random.default_rng(16)
for n, c in [(1, 3), (5, 4), (12, 10)]:
    s = rng.normal(size=(n, c)) * 3; w = rng.uniform(0.1, 2, n)
    for m in ("mean_prob", "mean_logit", "max", "vote"):
        for ww in (None, w):
            p, v = f(s, m, ww); p0, v0 = ref(s, m, ww)
            assert isinstance(p, int) and p == p0 and np.allclose(v, v0), (n, c, m, ww is None)
big = np.array([[1000.0, 0.0], [0.0, 1000.0], [1000.0, 0.0]])
p, v = f(big, "mean_prob"); assert np.isfinite(v).all() and p == 0 and abs(v.sum() - 1) < 1e-9, "softmax must be stable"
assert f(np.array([[1.0, 1.0, 0.0]]), "vote")[0] == 0, "ties go to the lowest class"
assert f(np.array([[2.0, 0.0], [0.0, 1.0]]), "vote", [1, 3])[0] == 1
for args in ((np.zeros((3, 2)), "median"), (np.zeros((0, 2)), "max"), (np.zeros(4), "max"), (np.zeros((2, 2)), "max", [1]),
             (np.zeros((2, 2)), "max", [1, -1]), (np.zeros((2, 2)), "max", [0, 0])):
    try: f(*args)
    except ValueError: pass
    else: raise AssertionError(f"expected ValueError for {args[1:]}")
print("ok")
