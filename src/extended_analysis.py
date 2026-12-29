# Title: Main correlations on the extended set
# Description: Joins the core and added tables and computes the main correlations with
#   bootstrap intervals over languages and genera, for the full set, subsets and checks.
# Inputs: RESULTS_DIR, NEW_RESULTS_DIR, OUT_DIR
# Outputs: OUT_DIR/extended_spearman.csv, OUT_DIR/extended_tables.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from genera import GENERATED, GENUS, NEW_UNRELIABLE, NON_IE, family

R, NEW, OUT = sys.argv[1:4]
UNRELIABLE = {"ara_N", "hye_V"}


def load(d):
    m = pd.read_csv(f"{d}/measures.csv")
    m = m.merge(
        pd.read_csv(f"{d}/null_model_by_table.csv")[["table", "null_mean_w", "ratio_w"]], on="table"
    )
    return m.merge(
        pd.read_csv(f"{d}/null_analog_by_table.csv")[["table", "analog_null_mean", "analog_ratio"]],
        on="table",
    )


old = load(R)
old = old[~old.table.isin(UNRELIABLE)].assign(added=False)
new = load(NEW).assign(added=True)
df = pd.concat([old, new], ignore_index=True)
df["genus"] = df.lang.map(GENUS)
assert df.genus.notna().all(), df[df.genus.isna()].lang.unique()
df["family"] = df.genus.map(family)
df["IE"] = ~df.genus.isin(NON_IE)
df["unreliable"] = df.table.isin(NEW_UNRELIABLE)
df["generated"] = df.table.isin(GENERATED)
df.to_csv(f"{OUT}/extended_tables.csv", index=False)
ext = df[~df.unreliable]
SAMPLES = [
    ("main", ext[~ext.added]),
    ("extended", ext),
    ("extended, Indo-European only", ext[ext.IE]),
    ("extended, non-Indo-European only", ext[~ext.IE]),
    ("added tables only", ext[ext.added]),
    ("check: every added table", df),
    ("check: without generated Aymara and Quechua", ext[~ext.generated]),
    ("check: without Arabic verbs", ext[ext.table != "ara_V"]),
]
TESTS = [
    ("cells vs Qumin entropy", "E_cells", "I_H", None),
    ("distinct forms vs Qumin entropy", "E_forms", "I_H", None),
    ("classes vs Qumin entropy", "E_classes", "I_H", None),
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


def boot(d, x, y, z, by, B=1000, seed=1):
    rng = np.random.default_rng(seed)
    g = {k: s for k, s in d.groupby(by)}
    keys = list(g)
    bs = []
    if len(keys) < 4:
        return (np.nan, np.nan)
    for _ in range(B):
        v = stat(pd.concat([g[k] for k in rng.choice(keys, len(keys))]), x, y, z)
        if not np.isnan(v):
            bs.append(v)
    return (np.percentile(bs, 2.5), np.percentile(bs, 97.5))


rows = []
for sample, d0 in SAMPLES:
    for subset, d1 in [("all", d0), ("nouns", d0[d0.pos == "N"]), ("verbs", d0[d0.pos == "V"])]:
        for lab, x, y, z in TESTS:
            d = (
                d1[[x, y] + ([z] if z else []) + ["lang", "genus"]]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if len(d) < 6:
                continue
            lo, hi = boot(d, x, y, z, "lang")
            glo, ghi = boot(d, x, y, z, "genus")
            rows.append(
                dict(
                    sample=sample,
                    subset=subset,
                    test=lab,
                    n_tables=len(d),
                    n_langs=d.lang.nunique(),
                    n_genera=d.genus.nunique(),
                    rho=stat(d, x, y, z),
                    ci_lang_lo=lo,
                    ci_lang_hi=hi,
                    ci_genus_lo=glo,
                    ci_genus_hi=ghi,
                )
            )
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/extended_spearman.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 60)
key = res[res.test.str.contains("chance held constant") & (res.subset == "all")]
print(key.round(2).to_string(index=False))
