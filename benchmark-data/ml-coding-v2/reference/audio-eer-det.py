import numpy as np
def compute_det_curve(scores, labels):
    scores = np.asarray(scores, float); labels = np.asarray(labels).astype(int)
    if labels.min() == labels.max():
        raise ValueError("labels must contain both classes")
    pos, neg = np.sort(scores[labels == 1]), np.sort(scores[labels == 0])
    thr = np.append(np.unique(scores), np.inf)
    far = 1 - np.searchsorted(neg, thr, side="left") / len(neg)
    frr = np.searchsorted(pos, thr, side="left") / len(pos)
    return far, frr, thr
def compute_eer(scores, labels):
    far, frr, _ = compute_det_curve(scores, labels)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)
