# Title: Spelling against IPA
# Description: Compares the measures and main correlations on the same tables in
#   spelling and in IPA.
# Inputs: RESULTS_DIR (with phonemic/)
# Outputs: RESULTS_DIR/phonemic/spelling_vs_phonemic_spearman.csv,
#   RESULTS_DIR/phonemic/spelling_vs_phonemic_agreement.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

R = sys.argv[1]
UNRELIABLE = {"ara_N", "hye_V"}


def load(d):
    m = pd.read_csv(f"{d}/measures.csv")
    m = m.merge(
        pd.read_csv(f"{d}/null_model_by_table.csv")[["table", "K_exp", "null_mean_w", "ratio_w"]],
        on="table",
    )
    m = m.merge(
        pd.read_csv(f"{d}/null_analog_by_table.csv")[["table", "analog_null_mean", "analog_ratio"]],
        on="table",
    )
    return m[~m.table.isin(UNRELIABLE)]


sp, ph = (load(R), load(f"{R}/phonemic"))
sp = sp[sp.table.isin(ph.table)]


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


TESTS = [
    ("cells vs Qumin entropy", "E_cells", "I_H", None),
    ("distinct forms vs Qumin entropy", "E_forms", "I_H", None),
    ("classes vs Qumin entropy", "E_classes", "I_H", None),
    ("classes vs entropy expected by chance", "E_classes", "null_mean_w", None),
    ("classes vs Qumin entropy, chance held constant", "E_classes", "I_H", "null_mean_w"),
    ("classes vs entropy as share of chance", "E_classes", "ratio_w", None),
    ("classes vs analogical error", "E_classes", "I_analog", None),
    (
        "classes vs analogical error, chance held constant",
        "E_classes",
        "I_analog",
        "analog_null_mean",
    ),
    ("classes vs analogical error as share of chance", "E_classes", "analog_ratio", None),
]
rows = []
for forms, d0 in [("spelling", sp), ("phonemic", ph)]:
    for subset, d1 in [("all", d0), ("nouns", d0[d0.pos == "N"]), ("verbs", d0[d0.pos == "V"])]:
        for lab, x, y, z in TESTS:
            d = d1[[x, y] + ([z] if z else []) + ["lang"]].dropna()
            lo, hi = boot(d, x, y, z)
            rows.append(
                dict(
                    forms=forms,
                    subset=subset,
                    test=lab,
                    n_tables=len(d),
                    n_langs=d.lang.nunique(),
                    rho=stat(d, x, y, z),
                    ci_lo=lo,
                    ci_hi=hi,
                )
            )
res = pd.DataFrame(rows)
res.to_csv(f"{R}/phonemic/spelling_vs_phonemic_spearman.csv", index=False)
j = sp.merge(ph, on="table", suffixes=("_sp", "_ph"))
agree = pd.DataFrame(
    [
        dict(
            measure=m,
            n_tables=len(j),
            rho=spearmanr(j[m + "_sp"], j[m + "_ph"]).statistic,
            median_spelling=j[m + "_sp"].median(),
            median_phonemic=j[m + "_ph"].median(),
        )
        for m in [
            "E_classes",
            "E_frag",
            "I_H",
            "I_analog",
            "null_mean_w",
            "ratio_w",
            "analog_ratio",
        ]
    ]
)
agree.to_csv(f"{R}/phonemic/spelling_vs_phonemic_agreement.csv", index=False)
pd.set_option("display.width", 200)
print(agree.round(3).to_string(index=False))
print(
    res.pivot_table(index=["subset", "test"], columns="forms", values="rho", sort=False)
    .round(2)
    .to_string()
)
print(res.round(2).to_string(index=False))
