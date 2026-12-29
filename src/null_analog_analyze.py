# Title: Analysis of the analogical null model
# Description: Relates the number of classes to classifier error, the chance level and
#   the share of chance, with bootstrap intervals over languages and genera.
# Inputs: MEASURES_WITH_NEURAL.csv, NULL_ANALOG_BY_TABLE.csv, OUT_DIR
# Outputs: OUT_DIR/null_analog_spearman.csv, OUT_DIR/null_analog_summary.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from genera import GENUS, NON_IE

M, N, OUT = sys.argv[1:4]
UNRELIABLE = {"ara_N", "hye_V"}
df = (
    pd.read_csv(M)
    .merge(pd.read_csv(N), on="table")
    .merge(
        pd.read_csv(N.replace("null_analog_by_table", "null_model_by_table"))[["table", "ratio_w"]],
        on="table",
    )
)
df["genus"] = df.lang.map(GENUS)
assert df.genus.notna().all(), df[df.genus.isna()].lang.unique()
df["IE"] = ~df.genus.isin(NON_IE)


def rk(x):
    return rankdata(x)


def stat(d, x, y, z=None):
    a, b = (rk(d[x]), rk(d[y]))
    if z is not None:
        c = rk(d[z])
        X = np.c_[np.ones(len(c)), c]
        a = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
        b = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def boot(d, x, y, z, unit, B=2000, seed=1):
    rng = np.random.default_rng(seed)
    groups = {g: s for g, s in d.groupby(unit)}
    keys = list(groups)
    bs = []
    for _ in range(B):
        s = pd.concat([groups[k] for k in rng.choice(keys, len(keys))])
        v = stat(s, x, y, z)
        if not np.isnan(v):
            bs.append(v)
    return (np.percentile(bs, 2.5), np.percentile(bs, 97.5))


TESTS = [
    ("classes vs analogical error", "E_classes", "I_analog", None),
    ("classes vs analogical error expected by chance", "E_classes", "analog_null_mean", None),
    ("classes vs majority-class baseline error", "E_classes", "majority_baseline", None),
    (
        "classes vs analogical error, chance level held constant",
        "E_classes",
        "I_analog",
        "analog_null_mean",
    ),
    ("classes vs analogical error as share of chance", "E_classes", "analog_ratio", None),
    ("classes vs analogical error below chance (obs - null)", "E_classes", "analog_excess", None),
    (
        "classes vs error drop from 50% to 90% training data",
        "E_classes",
        "analog_gain_50_to_90",
        None,
    ),
    (
        "classes vs analogical error at 90% training, chance held constant",
        "E_classes",
        "analog_train90",
        "analog_null_mean",
    ),
    ("analogical share of chance vs entropy share of chance", "analog_ratio", "ratio_w", None),
]
main = df[~df.table.isin(UNRELIABLE)]
rows = []
for sample, d0 in [
    ("main", main),
    ("Indo-European only", main[main.IE]),
    ("non-Indo-European only", main[~main.IE]),
]:
    for subset, d1 in [("all", d0), ("nouns", d0[d0.pos == "N"]), ("verbs", d0[d0.pos == "V"])]:
        for lab, x, y, z in TESTS:
            cols = [x, y] + ([z] if z else []) + ["lang", "genus"]
            d = d1[cols].dropna()
            r = stat(d, x, y, z)
            llo, lhi = boot(d, x, y, z, "lang", B=1000)
            glo, ghi = boot(d, x, y, z, "genus", B=1000)
            rows.append(
                dict(
                    sample=sample,
                    subset=subset,
                    test=lab,
                    x=x,
                    y=y,
                    control=z or "",
                    n_tables=len(d),
                    n_langs=d.lang.nunique(),
                    n_genera=d.genus.nunique(),
                    rho=r,
                    ci_lang_lo=llo,
                    ci_lang_hi=lhi,
                    ci_genus_lo=glo,
                    ci_genus_hi=ghi,
                )
            )
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/null_analog_spearman.csv", index=False)
m = main[main.analog_null_sd > 0]
summ = pd.DataFrame(
    [
        dict(
            tables=len(m),
            below_all_null=int(m.analog_below_all_null.sum()),
            median_ratio=m.analog_ratio.median(),
            median_obs=m.I_analog.median(),
            median_null=m.analog_null_mean.median(),
            median_majority=m.majority_baseline.median(),
            median_gain_50_to_90=m.analog_gain_50_to_90.median(),
        )
    ]
)
summ.to_csv(f"{OUT}/null_analog_summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 66)
print(summ.T)
print(res.round(2).to_string(index=False))
