# Title: Analysis of the entropy null model
# Description: Relates the number of classes to entropy, the chance level and the share
#   of chance, with bootstrap intervals over languages and genera.
# Inputs: MEASURES_WITH_NEURAL.csv, NULL_MODEL_BY_TABLE.csv, OUT_DIR
# Outputs: OUT_DIR/null_model_spearman.csv, OUT_DIR/null_model_summary.csv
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
df = pd.read_csv(M).merge(pd.read_csv(N), on="table")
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
    ("classes vs exponent-table entropy", "E_classes", "I_exp_w", None),
    ("classes vs Qumin entropy", "E_classes", "I_H", None),
    ("classes vs analogical error", "E_classes", "I_analog", None),
    ("classes vs entropy expected by chance", "E_classes", "null_mean_w", None),
    ("classes vs entropy above chance (obs - null)", "E_classes", "excess_w", None),
    ("classes vs entropy as share of chance (obs / null)", "E_classes", "ratio_w", None),
    ("classes vs z-score against null", "E_classes", "z_w", None),
    ("classes vs Qumin entropy, chance level held constant", "E_classes", "I_H", "null_mean_w"),
    (
        "classes vs analogical error, chance level held constant",
        "E_classes",
        "I_analog",
        "null_mean_w",
    ),
    (
        "classes vs exponent-table entropy, chance level held constant",
        "E_classes",
        "I_exp_w",
        "null_mean_w",
    ),
    (
        "[equal class weights] classes vs entropy expected by chance",
        "E_classes",
        "null_mean_u",
        None,
    ),
    ("[equal class weights] classes vs entropy as share of chance", "E_classes", "ratio_u", None),
    ("[equal class weights] classes vs entropy above chance", "E_classes", "excess_u", None),
    ("exponent-table classes vs Qumin classes", "K_exp", "E_classes", None),
    ("exponent-table entropy vs Qumin entropy", "I_exp_w", "I_H", None),
]
main = df[~df.table.isin(UNRELIABLE)]
rows = []
for sample, d0 in [
    ("main", main),
    ("Indo-European only", main[main.IE]),
    ("non-Indo-European only", main[~main.IE]),
]:
    for subset, d1 in [("all", d0), ("nouns", d0[d0.pos == "N"]), ("verbs", d0[d0.pos == "V"])]:
        if sample == "non-Indo-European only" and subset != "all":
            continue
        for lab, x, y, z in TESTS:
            cols = [x, y] + ([z] if z else []) + ["lang", "genus"]
            d = d1[cols].dropna()
            r = stat(d, x, y, z)
            llo, lhi = boot(d, x, y, z, "lang")
            glo, ghi = boot(d, x, y, z, "genus")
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
res.to_csv(f"{OUT}/null_model_spearman.csv", index=False)
m = main[main.null_sd_w > 0]
summ = pd.DataFrame(
    [
        dict(
            tables=len(m),
            below_null_5pct_w=int((m.I_exp_w < m.null_p05_w).sum()),
            below_null_mean_w=int((m.I_exp_w < m.null_mean_w).sum()),
            median_ratio_w=m.ratio_w.median(),
            below_null_5pct_u=int((m.I_exp_u < m.null_p05_u).sum()),
            median_ratio_u=m.ratio_u.median(),
            median_null_K_over_K=(m.null_K_mean / m.K_exp).median(),
        )
    ]
)
summ.to_csv(f"{OUT}/null_model_summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
print(summ.T)
print(res.round(2).to_string(index=False))
