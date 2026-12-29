# Title: Analysis of the whole-word classifier
# Description: Relates the number of classes to the error of each classifier with its
#   chance level held constant.
# Inputs: RESULTS_DIR
# Outputs: RESULTS_DIR/whole_word_spearman.csv, RESULTS_DIR/whole_word_summary.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

R = sys.argv[1]
df = pd.read_csv(f"{R}/measures.csv")[["table", "lang", "pos", "E_classes"]].merge(
    pd.read_csv(f"{R}/whole_word_by_table.csv"), on="table"
)
df = df[~df.table.isin({"ara_N", "hye_V"})].copy()
df["whole_word_gain"] = df.svm_end_obs - df.svm_whole_obs
df["whole_word_gain_share"] = df.whole_word_gain / df.svm_end_obs.where(df.svm_end_obs > 0)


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


TESTS = []
for k, lab in [
    ("analog_end", "ending classifier (as before)"),
    ("svm_end", "SVM on endings"),
    ("svm_whole", "SVM on the whole word"),
]:
    TESTS += [
        (f"classes vs error, {lab}", "E_classes", f"{k}_obs", None),
        (f"classes vs error, {lab}, chance held constant", "E_classes", f"{k}_obs", f"{k}_null"),
        (f"classes vs error as share of chance, {lab}", "E_classes", f"{k}_ratio", None),
    ]
TESTS += [
    ("classes vs error saved by seeing the whole word", "E_classes", "whole_word_gain", None),
    (
        "classes vs share of error saved by seeing the whole word",
        "E_classes",
        "whole_word_gain_share",
        None,
    ),
]
rows = []
for subset, d1 in [("all", df), ("nouns", df[df.pos == "N"]), ("verbs", df[df.pos == "V"])]:
    for lab, x, y, z in TESTS:
        d = d1[[x, y] + ([z] if z else []) + ["lang"]].dropna()
        lo, hi = boot(d, x, y, z)
        rows.append(
            dict(subset=subset, test=lab, n_tables=len(d), rho=stat(d, x, y, z), ci_lo=lo, ci_hi=hi)
        )
res = pd.DataFrame(rows)
res.to_csv(f"{R}/whole_word_spearman.csv", index=False)
summ = df.groupby("pos")[
    [
        "analog_end_obs",
        "svm_end_obs",
        "svm_whole_obs",
        "svm_whole_null",
        "svm_end_ratio",
        "svm_whole_ratio",
        "whole_word_gain",
    ]
].median()
summ.loc["all"] = df[summ.columns].median()
summ.to_csv(f"{R}/whole_word_summary.csv")
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 75)
print(summ.round(3))
print(res.round(2).to_string(index=False))
