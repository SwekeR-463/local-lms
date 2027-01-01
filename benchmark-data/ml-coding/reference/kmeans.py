import numpy as np
def kmeans(X, k, seed=0, n_iter=100):
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(X)
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        tot = d2.sum()
        p = d2 / tot if tot > 0 else np.full(n, 1.0 / n)
        centers.append(X[rng.choice(n, p=p)])
    C = np.array(centers)
    labels = None
    for _ in range(n_iter):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        new = d.argmin(1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            m = labels == j
            if m.any():
                C[j] = X[m].mean(0)
            else:
                far = ((X - C[labels]) ** 2).sum(1).argmax()
                C[j] = X[far]
    d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
    labels = d.argmin(1)
    return C, labels, float(d[np.arange(n), labels].sum())
