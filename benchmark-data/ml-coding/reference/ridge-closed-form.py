import numpy as np
def ridge_fit(X, y, alpha):
    X = np.asarray(X, float); y = np.asarray(y, float)
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    d = X.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ yc)
    return w, float(ym - xm @ w)
