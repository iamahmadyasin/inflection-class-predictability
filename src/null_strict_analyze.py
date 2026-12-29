# Title: Stricter chance baselines: analysis
# Description: Relates the number of inflection classes to the held-out error of the
#   ending classifier with each chance baseline held constant in turn: the matched-class
#   shuffle of src/null_analog.py, the shuffle within the same visible exponent and the
#   shuffle within the same applicable patterns (src/null_strict.py). Repeats this for
#   subgroups, for class counts restricted to classes of at least two or five words, and
#   with fragmentation also held constant, with bootstrap intervals over languages and over
#   genera; and counts the tables where the real error is below each baseline.
# Inputs: RESULTS_DIR (with extended/extended_tables.csv, null_strict_by_table.csv,
#   class_sizes_by_table.csv and gn_fragmentation_pick_by_table.csv)
# Outputs: RESULTS_DIR/null_strict_spearman.csv, RESULTS_DIR/null_strict_summary.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

R = sys.argv[1]
et = pd.read_csv(f"{R}/extended/extended_tables.csv")
ext = et[~et.unreliable]
ns = pd.read_csv(f"{R}/null_strict_by_table.csv")
cs = pd.read_csv(f"{R}/class_sizes_by_table.csv")
gp = pd.read_csv(f"{R}/gn_fragmentation_pick_by_table.csv")[["table", "gnp_frag_mean"]]
d0 = ext.merge(ns, on="table").merge(cs[["table", "classes_2plus", "classes_5plus"]], on="table").merge(gp, on="table")
assert len(d0) == len(ext), (len(d0), len(ext))
assert (d0.I_analog - d0.err).abs().max() < 1e-9, (d0.I_analog - d0.err).abs().max()


def stat(d, x, y, zs=()):
    a, b = rankdata(d[x]), rankdata(d[y])
    if zs:
        X = np.c_[[np.ones(len(d))] + [rankdata(d[z]) for z in zs]].T
        a = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
        b = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def boot(d, x, y, zs, by, B=1000, seed=1):
    rng = np.random.default_rng(seed)
    g = {k: s for k, s in d.groupby(by)}
    keys = list(g)
    bs = []
    for _ in range(B):
        v = stat(pd.concat([g[k] for k in rng.choice(keys, len(keys))]), x, y, zs)
        if not np.isnan(v):
            bs.append(v)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


NULLS = [
    ("matched-class shuffle", "analog_null_mean"),
    ("shuffle within the same exponent", "err_null_exp"),
    ("shuffle within the same applicable patterns", "err_null_app"),
]
TESTS = []
for lab, z in NULLS:
    TESTS += [
        (f"classes vs held-out error, {lab} held constant", "E_classes", "I_analog", (z,)),
        (f"classes of 2+ words vs held-out error, {lab} held constant", "classes_2plus", "I_analog", (z,)),
        (f"classes of 5+ words vs held-out error, {lab} held constant", "classes_5plus", "I_analog", (z,)),
        (f"classes vs held-out error, {lab} and fragmentation held constant", "E_classes", "I_analog", (z, "gnp_frag_mean")),
        (f"classes vs {lab}", "E_classes", z, ()),
    ]
SAMPLES = [
    ("main", d0),
    ("Indo-European only", d0[d0.IE]),
    ("other families only", d0[~d0.IE]),
    ("nouns", d0[d0.pos == "N"]),
    ("verbs", d0[d0.pos == "V"]),
]
rows = []
for sample, d1 in SAMPLES:
    for lab, x, y, zs in TESTS:
        d = d1.dropna(subset=[x, y, *zs])
        lo, hi = boot(d, x, y, zs, "lang")
        glo, ghi = boot(d, x, y, zs, "genus")
        rows.append(
            dict(sample=sample, test=lab, x=x, y=y, control=" + ".join(zs), n_tables=len(d),
                 n_langs=d.lang.nunique(), rho=stat(d, x, y, zs), ci_lang_lo=lo,
                 ci_lang_hi=hi, ci_genus_lo=glo, ci_genus_hi=ghi)
        )
pd.DataFrame(rows).to_csv(f"{R}/null_strict_spearman.csv", index=False)
summ = []
for sample, d1 in SAMPLES:
    for lab, z in NULLS:
        summ.append(
            dict(sample=sample, baseline=lab, column=z, n_tables=len(d1),
                 n_real_below=int((d1.I_analog < d1[z]).sum()),
                 median_real=d1.I_analog.median(), median_baseline=d1[z].median(),
                 median_ratio=(d1.I_analog / d1[z]).median())
        )
pd.DataFrame(summ).to_csv(f"{R}/null_strict_summary.csv", index=False)
print(pd.DataFrame(summ).round(3).to_string())
r = pd.DataFrame(rows)
print(r[["sample", "test", "rho", "ci_lang_lo", "ci_lang_hi", "ci_genus_lo", "ci_genus_hi"]].round(2).to_string())
