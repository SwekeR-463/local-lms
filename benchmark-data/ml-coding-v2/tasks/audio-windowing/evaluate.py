import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import numpy as np
win, agg = ns["window_audio"], ns["aggregate_window_probs"]
def ref_win(wave, sr, win_s, hop_s):
    w = int(round(win_s * sr)); h = int(round(hop_s * sr)); n = len(wave)
    if n == 0: return np.zeros((0, w), wave.dtype)
    count = 1 if n <= w else 1 + int(np.ceil((n - w) / h))
    out = np.zeros((count, w), wave.dtype)
    for i in range(count):
        seg = wave[i * h:i * h + w]; out[i, :len(seg)] = seg
    return out
rng = np.random.default_rng(12)
for n, sr, ws, hs in [(0, 100, 1.0, 0.5), (50, 100, 1.0, 0.5), (100, 100, 1.0, 0.5), (101, 100, 1.0, 0.5), (250, 100, 1.0, 0.5),
                      (250, 100, 1.0, 1.0), (1000, 16000, 0.025, 0.01), (333, 100, 0.8, 0.3)]:
    x = rng.normal(size=n).astype(np.float32)
    got, want = win(x, sr, ws, hs), ref_win(x, sr, ws, hs)
    assert got.shape == want.shape and got.dtype == want.dtype, (n, sr, ws, hs, got.shape, want.shape)
    assert np.array_equal(got, want), (n, sr, ws, hs)
p = rng.dirichlet(np.ones(4), size=7)
assert np.allclose(agg(p, "mean"), p.mean(0)) and np.allclose(agg(p, "max"), p.max(0))
votes = np.bincount(p.argmax(1), minlength=4) / 7
assert np.allclose(agg(p, "vote"), votes) and abs(agg(p, "vote").sum() - 1) < 1e-12
assert np.allclose(agg(np.array([[0.5, 0.5, 0.0]]), "vote"), [1, 0, 0]), "argmax ties go to the lowest class"
for bad in (lambda: agg(p, "median"), lambda: agg(np.zeros((0, 4)), "mean")):
    try: bad()
    except ValueError: pass
    else: raise AssertionError("expected ValueError")
print("ok")
