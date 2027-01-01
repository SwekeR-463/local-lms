import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import numpy as np
mod = ns
B = ns["BatchNorm1d"]
rng = np.random.default_rng(8)
x = rng.normal(loc=3.0, scale=2.0, size=(16, 5)); n = 16
bn = B(5, eps=1e-5, momentum=0.1)
bn.gamma = rng.normal(size=5); bn.beta = rng.normal(size=5)
y = bn.forward(x)
mu, var = x.mean(0), x.var(0)
assert np.allclose(y, bn.gamma * (x - mu) / np.sqrt(var + 1e-5) + bn.beta, atol=1e-8), "training-mode output"
assert np.allclose(bn.running_mean, 0.1 * mu, atol=1e-10), "running_mean update"
assert np.allclose(bn.running_var, 0.9 * 1 + 0.1 * var * n / (n - 1), atol=1e-10), "running_var update (unbiased)"
dy = rng.normal(size=y.shape)
dx = bn.backward(dy)
def loss(xin, gamma, beta):
    b2 = B(5); b2.gamma, b2.beta = gamma, beta
    return (b2.forward(xin) * dy).sum()
eps = 1e-6
for i in range(0, n, 5):
    for j in range(5):
        xp = x.copy(); xp[i, j] += eps; xm = x.copy(); xm[i, j] -= eps
        num = (loss(xp, bn.gamma, bn.beta) - loss(xm, bn.gamma, bn.beta)) / (2 * eps)
        assert abs(num - dx[i, j]) < 1e-5, ("dx", i, j, num, dx[i, j])
for j in range(5):
    gp = bn.gamma.copy(); gp[j] += eps; gm = bn.gamma.copy(); gm[j] -= eps
    assert abs((loss(x, gp, bn.beta) - loss(x, gm, bn.beta)) / (2 * eps) - bn.dgamma[j]) < 1e-5, "dgamma"
    bp = bn.beta.copy(); bp[j] += eps; bm = bn.beta.copy(); bm[j] -= eps
    assert abs((loss(x, bn.gamma, bp) - loss(x, bn.gamma, bm)) / (2 * eps) - bn.dbeta[j]) < 1e-5, "dbeta"
bn.eval()
xe = rng.normal(size=(7, 5))
ye = bn.forward(xe)
assert np.allclose(ye, bn.gamma * (xe - bn.running_mean) / np.sqrt(bn.running_var + 1e-5) + bn.beta, atol=1e-8), "eval-mode output"
bn.train()
print("ok")
