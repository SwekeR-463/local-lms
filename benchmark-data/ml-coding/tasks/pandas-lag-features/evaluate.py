import runpy, signal, sys
signal.alarm(120)
ns = runpy.run_path(sys.argv[1])

import numpy as np, pandas as pd
f = ns["add_features"]
rng = np.random.default_rng(5)
rows = []
for u in ["a", "b", "c", "d"]:
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.sort(rng.choice(2000, size=15, replace=False)), unit="h")
    rows += [(u, ti, float(a)) for ti, a in zip(t, rng.normal(size=15).round(3))]
df = pd.DataFrame(rows, columns=["user", "ts", "amount"]).sample(frac=1, random_state=0).reset_index(drop=True)
orig = df.copy(deep=True)
out = f(df)
pd.testing.assert_frame_equal(df, orig)   # input untouched
assert list(out.columns[:3]) == ["user", "ts", "amount"] and out.index.equals(df.index)
pd.testing.assert_frame_equal(out[["user", "ts", "amount"]], orig)
s = orig.sort_values(["user", "ts"])
exp = {}
for u, g in s.groupby("user"):
    a = g["amount"].to_numpy(); t = g["ts"]
    for pos, idx in enumerate(g.index):
        prev = a[max(0, pos - 3):pos]
        exp[idx] = (a[pos - 1] if pos else np.nan, prev.mean() if len(prev) else np.nan,
                    (t.iloc[pos] - t.iloc[pos - 1]).total_seconds() / 86400 if pos else np.nan)
E = pd.DataFrame.from_dict(exp, orient="index", columns=["amt_prev", "roll3_mean", "days_since_prev"]).loc[orig.index]
for c in E.columns:
    np.testing.assert_allclose(out[c].to_numpy(float), E[c].to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=c)
print("ok")
