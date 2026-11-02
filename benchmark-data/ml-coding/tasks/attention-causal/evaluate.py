import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import numpy as np
f = ns["attention"]
rng = np.random.default_rng(4)
def ref(q, k, v, causal):
    D = q.shape[-1]
    s = np.einsum("bhtd,bhsd->bhts", q, k) / np.sqrt(D)
    if causal:
        T = s.shape[-1]; s = np.where(np.tril(np.ones((T, T), bool)), s, -np.inf)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s); p /= p.sum(-1, keepdims=True)
    return np.einsum("bhts,bhsd->bhtd", p, v)
q, k, v = (rng.normal(size=(2, 3, 6, 4)) for _ in range(3))
for causal in (True, False):
    out = f(q, k, v, causal=causal)
    assert out.shape == (2, 3, 6, 4) and np.allclose(out, ref(q, k, v, causal), atol=1e-8), causal
assert np.allclose(f(q, k, v), ref(q, k, v, True)), "causal must be the default"
k2, v2 = k.copy(), v.copy(); k2[..., 3:, :] += 5; v2[..., 3:, :] -= 7
assert np.allclose(f(q, k, v)[..., :3, :], f(q, k2, v2)[..., :3, :]), "future tokens leak into earlier positions"
big = [a * 1e3 for a in (q, k, v)]
assert np.isfinite(f(*big)).all()
q0, k0, v0 = q.copy(), k.copy(), v.copy(); f(q, k, v)
assert np.array_equal(q, q0) and np.array_equal(k, k0) and np.array_equal(v, v0)
out32 = f(q.astype(np.float32), k.astype(np.float32), v.astype(np.float32))
assert out32.dtype == np.float32 and np.allclose(out32, ref(q, k, v, True), atol=1e-4)
assert np.allclose(f(q[:, :, :1], k[:, :, :1], v[:, :, :1]), v[:, :, :1])
print("ok")
