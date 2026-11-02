import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import numpy as np
f = ns["sample_frame_indices"]
hu = lambda x: np.floor(np.asarray(x) + 0.5).astype(int)
def ref(n_frames, src_fps, target_fps, n_samples):
    m = int(np.floor((n_frames - 1) / src_fps * target_fps + 1e-9)) + 1
    cand = np.minimum(hu(np.arange(m) / target_fps * src_fps), n_frames - 1)
    return cand[hu(np.linspace(0, m - 1, n_samples))]
rng = np.random.default_rng(15)
for n, sf, tf, k in [(100, 25, 8, 16), (90, 30, 8, 8), (10, 30, 30, 4), (5, 30, 30, 12), (1, 24, 8, 3), (300, 29.97, 5, 7), (64, 30, 2, 3)]:
    got = np.asarray(f(n, sf, tf, k))
    assert got.shape == (k,) and np.issubdtype(got.dtype, np.integer), (n, sf, tf, k, got)
    assert np.array_equal(got, ref(n, sf, tf, k)), (n, sf, tf, k, got, ref(n, sf, tf, k))
for n, sf, tf, k in [(200, 25, 10, 8), (500, 30, 15, 16), (7, 30, 30, 3)]:
    a = np.asarray(f(n, sf, tf, k, seed=3)); b = np.asarray(f(n, sf, tf, k, seed=3))
    assert np.array_equal(a, b), "seeded result must be deterministic"
    assert a.shape == (k,) and a.min() >= 0 and a.max() <= n - 1 and np.all(np.diff(a) >= 0), (n, a)
seeds = {tuple(np.asarray(f(1000, 25, 25, 8, seed=s))) for s in range(8)}
assert len(seeds) > 1, "different seeds should jitter differently"
for bad in ((0, 25, 8, 4), (10, 25, 8, 0)):
    try: f(*bad)
    except ValueError: pass
    else: raise AssertionError("expected ValueError")
print("ok")
