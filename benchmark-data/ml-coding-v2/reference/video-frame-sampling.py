import numpy as np
def _half_up(x):
    return np.floor(np.asarray(x, float) + 0.5).astype(int)
def sample_frame_indices(n_frames, src_fps, target_fps, n_samples, seed=None):
    if n_frames <= 0 or n_samples <= 0:
        raise ValueError("n_frames and n_samples must be positive")
    m = int(np.floor((n_frames - 1) / src_fps * target_fps + 1e-9)) + 1
    cand = np.minimum(_half_up(np.arange(m) / target_fps * src_fps), n_frames - 1)
    if seed is None:
        pos = _half_up(np.linspace(0, m - 1, n_samples))
    else:
        rng = np.random.default_rng(seed)
        edges = np.linspace(0, m, n_samples + 1)
        pos = []
        for i in range(n_samples):
            lo = int(np.floor(edges[i]))
            hi = max(int(np.ceil(edges[i + 1])), lo + 1)
            pos.append(rng.integers(lo, hi))
        pos = np.minimum(np.array(pos), m - 1)
    return cand[pos]
