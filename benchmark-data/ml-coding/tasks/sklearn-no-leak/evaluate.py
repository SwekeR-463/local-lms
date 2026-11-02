import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
f = ns["fit_and_score"]
rng = np.random.default_rng(6)
scale = np.array([1, 1000, 0.01, 50, 1.0])
def make(n, shift):
    X = (rng.normal(size=(n, 5)) + shift) * scale
    y = (X[:, 0] / scale[0] + X[:, 3] / scale[3] - shift * 2 + rng.normal(scale=0.3, size=n) > 0).astype(int)
    X[rng.random(X.shape) < 0.06] = np.nan
    return X, y
Xtr, ytr = make(500, 0.0); Xte, yte = make(300, 1.5)
acc, pipe = f(Xtr, ytr, Xte, yte)
assert isinstance(pipe, Pipeline)
kinds = [type(s) for _, s in pipe.steps]
assert kinds == [SimpleImputer, StandardScaler, LogisticRegression], kinds
imp, sc, lr = (s for _, s in pipe.steps)
assert imp.strategy == "median" and lr.max_iter == 1000
assert np.allclose(imp.statistics_, np.nanmedian(Xtr, axis=0)), "imputer was fit on something other than the training set"
filled = imp.transform(Xtr)
assert np.allclose(sc.mean_, filled.mean(axis=0)) and np.allclose(sc.scale_, filled.std(axis=0)), "scaler was not fit on the training set"
assert abs(acc - pipe.score(Xte, yte)) < 1e-12 and 0.0 <= acc <= 1.0
assert abs(acc - (pipe.predict(Xte) == yte).mean()) < 1e-12
print("ok")
