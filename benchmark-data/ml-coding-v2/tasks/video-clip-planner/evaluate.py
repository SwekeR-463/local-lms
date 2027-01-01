import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import numpy as np
f = ns["plan_clips"]
def ref(duration, clip_len, stride, cover_tail=True):
    eps = 1e-9
    if duration <= 0: return []
    if duration < clip_len - eps: return [(0.0, round(duration, 6))]
    out, i = [], 0
    while i * stride + clip_len <= duration + eps:
        out.append((round(i * stride, 6), round(i * stride + clip_len, 6))); i += 1
    if cover_tail and out and out[-1][1] < duration - eps:
        a = round(duration - clip_len, 6)
        if a > out[-1][0] + eps: out.append((a, round(duration, 6)))
    return out
assert f(10, 4, 3) == [(0, 4), (3, 7), (6, 10)]
assert f(10, 4, 4) == [(0, 4), (4, 8), (6, 10)] and f(10, 4, 4, cover_tail=False) == [(0, 4), (4, 8)]
assert f(2.5, 4, 2) == [(0.0, 2.5)] and f(0, 4, 2) == [] and f(-1, 4, 2) == []
assert f(4, 4, 4) == [(0, 4)], "exact fit"
assert f(0.3, 0.1, 0.1) == ref(0.3, 0.1, 0.1), "float accumulation"
rng = np.random.default_rng(14)
for _ in range(300):
    d = round(float(rng.uniform(0, 30)), 3); c = round(float(rng.uniform(0.2, 6)), 3); s = round(float(rng.uniform(0.2, 6)), 3)
    for ct in (True, False):
        got, want = f(d, c, s, cover_tail=ct), ref(d, c, s, cover_tail=ct)
        assert len(got) == len(want) and all(abs(a - b) < 1e-9 and abs(x - y) < 1e-9 for (a, x), (b, y) in zip(got, want)), (d, c, s, ct, got, want)
print("ok")
