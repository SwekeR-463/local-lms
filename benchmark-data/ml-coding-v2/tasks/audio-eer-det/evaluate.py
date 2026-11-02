import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import numpy as np
det, eer = ns["compute_det_curve"], ns["compute_eer"]
def ref_det(scores, labels):
    scores = np.asarray(scores, float); labels = np.asarray(labels).astype(int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    thr = np.append(np.unique(scores), np.inf)
    far = np.array([(neg >= t).mean() for t in thr]); frr = np.array([(pos < t).mean() for t in thr])
    return far, frr, thr
def ref_eer(scores, labels):
    far, frr, _ = ref_det(scores, labels)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)
rng = np.random.default_rng(10)
for n in (6, 40, 400):
    y = rng.integers(0, 2, n)
    if y.min() == y.max(): y[0] = 1 - y[0]
    s = np.round(rng.normal(size=n) + 1.2 * y, 1)          # rounding creates ties
    f, r, t = det(s, y); f0, r0, t0 = ref_det(s, y)
    assert len(f) == len(r) == len(t) == len(t0), "length"
    assert np.allclose(t[:-1], t0[:-1]) and np.isinf(t[-1]), "thresholds"
    assert np.allclose(f, f0) and np.allclose(r, r0), ("far/frr", n)
    assert abs(eer(s, y) - ref_eer(s, y)) < 1e-12, ("eer", n)
    assert abs(eer(list(s), list(y)) - ref_eer(s, y)) < 1e-12
assert eer([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 0.0
assert abs(eer([0.5] * 6, [0, 1, 0, 1, 0, 1]) - 0.5) < 1e-12
for bad in ([1, 1, 1], [0, 0]):
    for fn in (det, eer):
        try: fn([0.1] * len(bad), bad)
        except ValueError: pass
        else: raise AssertionError("single-class labels must raise ValueError")
print("ok")
