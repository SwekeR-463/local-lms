import numpy as np
def window_audio(wave, sr, win_s, hop_s):
    wave = np.asarray(wave)
    w, h, n = int(round(win_s * sr)), int(round(hop_s * sr)), len(wave)
    if n == 0:
        return np.zeros((0, w), wave.dtype)
    count = 1 if n <= w else 1 + int(np.ceil((n - w) / h))
    out = np.zeros((count, w), wave.dtype)
    for i in range(count):
        seg = wave[i * h:i * h + w]
        out[i, :len(seg)] = seg
    return out
def aggregate_window_probs(probs, method):
    p = np.asarray(probs, float)
    if p.ndim != 2 or len(p) == 0:
        raise ValueError("need at least one window")
    if method == "mean": return p.mean(0)
    if method == "max": return p.max(0)
    if method == "vote": return np.bincount(p.argmax(1), minlength=p.shape[1]) / len(p)
    raise ValueError(f"unknown method {method!r}")
