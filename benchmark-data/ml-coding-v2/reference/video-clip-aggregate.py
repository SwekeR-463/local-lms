import numpy as np
def aggregate_clip_scores(scores, method="mean_prob", weights=None):
    s = np.asarray(scores, float)
    if s.ndim != 2 or len(s) == 0:
        raise ValueError("scores must be a non-empty (N, C) array")
    w = np.ones(len(s)) if weights is None else np.asarray(weights, float)
    if w.shape != (len(s),) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("bad weights")
    w = w / w.sum()
    if method == "mean_prob":
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        v = (w[:, None] * p).sum(0)
    elif method == "mean_logit":
        v = (w[:, None] * s).sum(0)
    elif method == "max":
        v = s.max(0)
    elif method == "vote":
        v = np.zeros(s.shape[1])
        np.add.at(v, s.argmax(1), w)
    else:
        raise ValueError(f"unknown method {method!r}")
    return int(np.argmax(v)), v
