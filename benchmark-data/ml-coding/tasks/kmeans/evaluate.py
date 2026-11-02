import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import numpy as np
from sklearn.cluster import KMeans
f = ns["kmeans"]
rng = np.random.default_rng(3)
true = np.array([[0, 0], [10, 10], [-10, 10]], float)
X = np.vstack([c + rng.normal(scale=0.5, size=(80, 2)) for c in true])
C, L, I = f(X, 3, seed=0)
assert C.shape == (3, 2) and L.shape == (len(X),) and np.issubdtype(np.asarray(L).dtype, np.integer)
ref = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X).inertia_
assert abs(I - ref) / ref < 1e-3, (I, ref)
d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
assert np.array_equal(L, d.argmin(1)), "labels are not nearest-centre assignments"
assert abs(I - d[np.arange(len(X)), L].sum()) < 1e-6 * max(1, I)
C2, L2, I2 = f(X, 3, seed=0)
assert np.array_equal(C, C2) and np.array_equal(L, L2) and I == I2, "not deterministic"
_, _, I1 = f(X, 1, seed=1)
assert abs(I1 - ((X - X.mean(0)) ** 2).sum()) < 1e-6 * I1
P = np.repeat(np.array([[0., 0.], [5., 5.], [9., 1.]]), 10, axis=0)
C, L, I = f(P, 4, seed=0)
assert np.isfinite(C).all() and np.isfinite(I) and I < 1e-9, "duplicate-point / empty-cluster case"
print("ok")
