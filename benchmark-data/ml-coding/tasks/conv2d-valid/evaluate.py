import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import time
import numpy as np
f = ns["conv2d"]
def naive(x, w, s):
    N, C, H, W = x.shape; O, _, KH, KW = w.shape
    Ho, Wo = (H - KH) // s + 1, (W - KW) // s + 1
    out = np.zeros((N, O, Ho, Wo))
    for n in range(N):
        for o in range(O):
            for i in range(Ho):
                for j in range(Wo):
                    out[n, o, i, j] = (x[n, :, i*s:i*s+KH, j*s:j*s+KW] * w[o]).sum()
    return out
rng = np.random.default_rng(1)
for s in (1, 2, 3):
    x = rng.normal(size=(2, 3, 9, 8)); w = rng.normal(size=(4, 3, 3, 2))
    got = f(x, w, stride=s) if s != 1 else f(x, w)
    assert got.shape == naive(x, w, s).shape, ("shape", s, got.shape)
    assert np.allclose(got, naive(x, w, s)), ("values", s)
x = rng.normal(size=(1, 1, 5, 5)); w = rng.normal(size=(1, 1, 5, 5))
assert f(x, w).shape == (1, 1, 1, 1) and np.allclose(f(x, w)[0, 0, 0, 0], (x * w).sum())
x = rng.normal(size=(8, 16, 64, 64)).astype(np.float64); w = rng.normal(size=(16, 16, 3, 3))
t = time.time(); out = f(x, w); dt = time.time() - t
assert out.shape == (8, 16, 62, 62), out.shape
assert dt < 3, f"too slow: {dt:.1f}s"
print("ok")
