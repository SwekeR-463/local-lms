import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import numpy as np
from scipy.signal import get_window
f = ns["log_mel_spectrogram"]
def ref(wave, sr, n_fft=512, hop=160, n_mels=40, fmin=0.0, fmax=None):
    wave = np.asarray(wave, float); fmax = sr / 2 if fmax is None else fmax
    if len(wave) < n_fft: wave = np.pad(wave, (0, n_fft - len(wave)))
    nf = 1 + (len(wave) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nf)[:, None]
    power = np.abs(np.fft.rfft(wave[idx] * get_window("hann", n_fft), axis=1)) ** 2
    mel = lambda x: 2595 * np.log10(1 + x / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        l, c, r = pts[i:i + 3]
        fb[i] = np.maximum(0, np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)))
    return np.log(power @ fb.T + 1e-10).T
rng = np.random.default_rng(11)
w = rng.normal(size=16000)
w0 = w.copy()
out = f(w, 16000)
assert out.shape == (40, 1 + (16000 - 512) // 160), out.shape
assert np.allclose(out, ref(w, 16000), rtol=1e-6, atol=1e-6), "default parameters"
assert np.array_equal(w, w0), "input modified"
kw = dict(n_fft=400, hop=100, n_mels=26, fmin=50.0, fmax=4000.0)
assert np.allclose(f(w, 16000, **kw), ref(w, 16000, **kw), rtol=1e-6, atol=1e-6), "custom parameters"
short = rng.normal(size=100)
assert f(short, 8000).shape == (40, 1) and np.allclose(f(short, 8000), ref(short, 8000), atol=1e-6), "short input"
t = np.arange(16000) / 16000
tone = np.sin(2 * np.pi * 1000 * t)
m = f(tone, 16000).mean(axis=1)
assert int(m.argmax()) == int(ref(tone, 16000).mean(axis=1).argmax()), "tone peak bin"
print("ok")
