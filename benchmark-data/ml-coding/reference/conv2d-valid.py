import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
def conv2d(x, w, stride=1):
    KH, KW = w.shape[2:]
    win = sliding_window_view(x, (KH, KW), axis=(2, 3))[:, :, ::stride, ::stride]
    out = np.tensordot(win, w, axes=([1, 4, 5], [1, 2, 3]))
    return np.ascontiguousarray(out.transpose(0, 3, 1, 2))
