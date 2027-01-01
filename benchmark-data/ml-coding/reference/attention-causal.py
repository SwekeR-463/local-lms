import numpy as np
def attention(q, k, v, causal=True):
    D = q.shape[-1]
    s = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(D)
    if causal:
        T = s.shape[-2]
        s = np.where(np.tril(np.ones((T, s.shape[-1]), dtype=bool)), s, -np.inf)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(axis=-1, keepdims=True)
    return np.matmul(p, v).astype(q.dtype, copy=False)
