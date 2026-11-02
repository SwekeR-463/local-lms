import numpy as np
from scipy.signal import get_window
def log_mel_spectrogram(wave, sr, n_fft=512, hop=160, n_mels=40, fmin=0.0, fmax=None):
    wave = np.asarray(wave, float)
    fmax = sr / 2 if fmax is None else fmax
    if len(wave) < n_fft:
        wave = np.pad(wave, (0, n_fft - len(wave)))
    n_frames = 1 + (len(wave) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    power = np.abs(np.fft.rfft(wave[idx] * get_window("hann", n_fft), axis=1)) ** 2
    to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = to_hz(np.linspace(to_mel(fmin), to_mel(fmax), n_mels + 2))
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        left, centre, right = pts[i:i + 3]
        fb[i] = np.maximum(0, np.minimum((freqs - left) / (centre - left), (right - freqs) / (right - centre)))
    return np.log(power @ fb.T + 1e-10).T
