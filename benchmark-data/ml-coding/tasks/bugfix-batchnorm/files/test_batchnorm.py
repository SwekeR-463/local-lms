import numpy as np
from batchnorm import BatchNorm1d

rng = np.random.default_rng(0)
x = rng.normal(loc=3.0, scale=2.0, size=(32, 4))
bn = BatchNorm1d(4)
y = bn.forward(x)
assert y.shape == x.shape
assert np.allclose(y.mean(axis=0), 0, atol=1e-6), "each feature should have zero mean over the batch"
assert np.allclose(y.var(axis=0), 1, atol=1e-3), "each feature should have unit variance over the batch"
print("basic checks pass")
