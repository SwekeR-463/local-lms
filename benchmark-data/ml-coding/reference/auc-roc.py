import numpy as np
from scipy.stats import rankdata
def roc_auc(y_true, y_score):
    y = np.asarray(y_true).astype(int); s = np.asarray(y_score, dtype=float)
    pos = int(y.sum()); neg = len(y) - pos
    if pos == 0 or neg == 0:
        raise ValueError("y_true must contain both classes")
    r = rankdata(s)
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
