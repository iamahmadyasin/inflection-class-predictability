# Title: Paralex against UniMorph
# Description: Swaps the Paralex tables in for their UniMorph versions and recomputes
#   the main correlations.
# Inputs: RESULTS_DIR, PARALEX_RESULTS_DIR, OUT_DIR
# Outputs: OUT_DIR/paralex_by_table.csv, OUT_DIR/paralex_spearman.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

R, PX, OUT = sys.argv[1:4]
UNRELIABLE = {"ara_N", "hye_V"}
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


sp = load(R)
sp = sp[~sp.table.isin(UNRELIABLE)]
ph = load(f"{R}/phonemic")
px = load(PX)
bad = px[(px.n_lexemes < 200) | (px.E_classes > 0.8 * px.n_lexemes)]
px_ok = px[~px.table.isin(bad.table)]
print("left out (alignment failure):", ", ".join(bad.table) or "none")
rows = []
for _, r in px.iterrows():
    for src, d in [("Paralex", px), ("UniMorph spelling", sp), ("UniMorph, Epitran IPA", ph)]:
        x = d[d.table == r.table]
        if len(x):
            rows.append(dict(source=src, excluded=r.table in set(bad.table), **x.iloc[0].to_dict()))
pd.DataFrame(rows).to_csv(f"{OUT}/paralex_by_table.csv", index=False)
swap = pd.concat([sp[~sp.table.isin(px_ok.table)], px_ok], ignore_index=True)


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
    ("classes vs Qumin entropy", "E_classes", "I_H", None),
    ("classes vs Qumin entropy, chance held constant", "E_classes", "I_H", "null_mean_w"),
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
for sample, d0 in [("UniMorph (main)", sp), ("Paralex versions swapped in", swap)]:
    for subset, d1 in [("all", d0), ("nouns", d0[d0.pos == "N"]), ("verbs", d0[d0.pos == "V"])]:
        for lab, x, y, z in TESTS:
            d = d1[[x, y] + ([z] if z else []) + ["lang"]].dropna()
            lo, hi = boot(d, x, y, z)
            rows.append(
                dict(
                    sample=sample,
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
res.to_csv(f"{OUT}/paralex_spearman.csv", index=False)
pd.set_option("display.width", 200)
print(pd.DataFrame(pd.read_csv(f"{OUT}/paralex_by_table.csv")).round(3).to_string(index=False))
print(res.round(2).to_string(index=False))
