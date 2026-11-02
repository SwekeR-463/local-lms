import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])
import numpy as np, pandas as pd
f = ns["group_split"]
rng = np.random.default_rng(18)
df = pd.DataFrame({"video": rng.choice([f"v{i:02d}" for i in range(20)], 300), "x": rng.normal(size=300)})
df.index = rng.permutation(300) + 1000            # a non-default index must survive
orig = df.copy(deep=True)
for frac in (0.2, 0.25, 0.5):
    tr, va = f(df, "video", frac, seed=1)
    ng = df["video"].nunique(); nv = min(max(int(round(ng * frac)), 1), ng - 1)
    assert not set(tr["video"]) & set(va["video"]), "a group appears on both sides"
    assert va["video"].nunique() == nv, (frac, va["video"].nunique(), nv)
    assert len(tr) + len(va) == len(df) and set(tr.index) | set(va.index) == set(df.index) and not set(tr.index) & set(va.index)
    pos = {ix: i for i, ix in enumerate(df.index)}
    for part in (tr, va):
        assert [pos[i] for i in part.index] == sorted(pos[i] for i in part.index), "original row order lost"
    assert tr.equals(df.loc[tr.index]) and va.equals(df.loc[va.index]), "rows were altered"
pd.testing.assert_frame_equal(df, orig)
a, b = f(df, "video", 0.2, seed=5), f(df, "video", 0.2, seed=5)
assert a[0].equals(b[0]) and a[1].equals(b[1]), "not deterministic"
assert len({tuple(sorted(f(df, "video", 0.2, seed=s)[1]["video"].unique())) for s in range(6)}) > 1, "the seed has no effect"
one = df.assign(video="only")
try: f(one, "video")
except ValueError: pass
else: raise AssertionError("fewer than two groups must raise ValueError")
print("ok")
