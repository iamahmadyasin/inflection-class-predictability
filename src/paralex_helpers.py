# Title: Shared Paralex helpers
# Description: Loading and rank-correlation functions used by paralex_compare.py and
#   paralex_neural.py.
# Inputs: None
# Outputs: None
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import numpy as np
import pandas as pd
from scipy.stats import rankdata

COLS = [
    "table",
    "lang",
    "pos",
    "n_lexemes",
    "E_cells",
    "E_forms",
    "E_classes",
    "I_H",
    "null_mean_w",
    "ratio_w",
    "I_analog",
    "analog_null_mean",
    "analog_ratio",
]


def load(d):
    m = pd.read_csv(f"{d}/measures.csv")
    m = m.merge(
        pd.read_csv(f"{d}/null_model_by_table.csv")[["table", "null_mean_w", "ratio_w"]], on="table"
    )
    m = m.merge(
        pd.read_csv(f"{d}/null_analog_by_table.csv")[["table", "analog_null_mean", "analog_ratio"]],
        on="table",
    )
    return m[COLS]


def stat(d, x, y, z=None):
    a, b = (rankdata(d[x]), rankdata(d[y]))
    if z is not None:
        c = rankdata(d[z])
        X = np.c_[np.ones(len(c)), c]
        a = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
        b = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def boot(d, x, y, z, B=1000, seed=1):
    rng = np.random.default_rng(seed)
    g = {k: s for k, s in d.groupby("lang")}
    keys = list(g)
    bs = []
    for _ in range(B):
        v = stat(pd.concat([g[k] for k in rng.choice(keys, len(keys))]), x, y, z)
        if not np.isnan(v):
            bs.append(v)
    return (np.percentile(bs, 2.5), np.percentile(bs, 97.5))
