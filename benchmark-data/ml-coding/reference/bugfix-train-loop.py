import numpy as np


def sigmoid(z):
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))


def train_logreg(X, y, lr=0.1, epochs=200, seed=0):
    """Mini-batch-free logistic regression by gradient descent. Returns (w, b)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(epochs):
        idx = rng.permutation(n)
        Xs = X[idx]
        ys = y[idx]
        p = sigmoid(Xs @ w + b)
        grad_w = Xs.T @ (p - ys) / n
        grad_b = (p - ys).mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b
