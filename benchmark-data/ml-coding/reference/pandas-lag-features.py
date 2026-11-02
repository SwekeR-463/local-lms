import pandas as pd
def add_features(df):
    out = df.copy()
    s = out.sort_values(["user", "ts"], kind="stable")
    g = s.groupby("user")["amount"]
    s["amt_prev"] = g.shift(1)
    s["roll3_mean"] = g.transform(lambda a: a.shift(1).rolling(3, min_periods=1).mean())
    s["days_since_prev"] = s.groupby("user")["ts"].diff().dt.total_seconds() / 86400
    return s.loc[out.index]
