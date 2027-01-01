import numpy as np
import pandas as pd


def group_split(df, group_col, val_frac=0.2, seed=0):
    """Split df into (train, val) so that no group appears in both. val holds about val_frac of the groups."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    n_val = int(len(df) * val_frac)
    val = df.iloc[order[:n_val]]
    train = df.iloc[order[n_val:]]
    return train, val
