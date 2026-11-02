import numpy as np
def softmax_cross_entropy(logits, labels):
    z = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    n = logits.shape[0]
    loss = float((lse - z[np.arange(n), labels]).mean())
    p = np.exp(z - lse[:, None])
    grad = p.copy()
    grad[np.arange(n), labels] -= 1.0
    return loss, grad / n
