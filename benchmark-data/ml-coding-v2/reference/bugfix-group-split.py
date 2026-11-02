import numpy as np
import pandas as pd
def group_split(df, group_col, val_frac=0.2, seed=0):
    groups = np.array(sorted(df[group_col].unique()))
    if len(groups) < 2:
        raise ValueError("need at least two groups")
    n_val = min(max(int(round(len(groups) * val_frac)), 1), len(groups) - 1)
    val_groups = set(np.random.default_rng(seed).permutation(groups)[:n_val].tolist())
    mask = df[group_col].isin(val_groups)
    return df[~mask], df[mask]
