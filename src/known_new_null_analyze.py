# Title: Chance baseline for the known/new gap: analysis
# Description: Compares the extra cost of new over known words (new minus known, in bits
#   and in errors) on real tables with the same gap on shuffled tables, for the two
#   predictors of src/known_new_null.py. Counts the tables where the real gap exceeds the
#   shuffled one, and relates the gap to the number of classes with the shuffled gap held
#   constant, and relates each known-word and new-word score to the number of classes
#   with its own shuffled score held constant, with bootstrap intervals over languages
#   and over genera.
# Inputs: RESULTS_DIR (with extended/extended_tables.csv and known_new_null_by_table.csv)
# Outputs: RESULTS_DIR/known_new_null_spearman.csv, RESULTS_DIR/known_new_null_summary.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

R = sys.argv[1]
et = pd.read_csv(f"{R}/extended/extended_tables.csv")
ext = et[~et.unreliable]
kn = pd.read_csv(f"{R}/known_new_null_by_table.csv")
d0 = ext.merge(kn, on="table")
assert len(d0) == len(ext), (len(d0), len(ext))
PRED = {"u": "Qumin-style predictor without licensing", "e": "ending classifier", "q": "Qumin-style predictor (licensed)"}
for p in PRED:
    for m in ["ce", "err"]:
        d0[f"{p}_{m}_gap"] = d0[f"{p}_{m}_out"] - d0[f"{p}_{m}_in"]
        if p != "q":
            d0[f"{p}_{m}_gap_null"] = d0[f"{p}_{m}_out_null"] - d0[f"{p}_{m}_in_null"]
            d0[f"{p}_{m}_gap_excess"] = d0[f"{p}_{m}_gap"] - d0[f"{p}_{m}_gap_null"]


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


TESTS = []
for p in ["u", "e"]:
    for m, mlab in [("ce", "bits"), ("err", "errors")]:
        g = f"{p}_{m}_gap"
        lab = f"{PRED[p]}, {mlab}"
        for t, tlab in [("in", "known words"), ("out", "new words")]:
            y = f"{p}_{m}_{t}"
            TESTS.append(
                (f"classes vs real score on {tlab}, its shuffle held constant ({lab})", "E_classes", y, (f"{y}_null",))
            )
        TESTS += [
            (f"classes vs real gap ({lab})", "E_classes", g, ()),
            (f"classes vs shuffled gap ({lab})", "E_classes", f"{g}_null", ()),
            (f"classes vs real gap, shuffled gap held constant ({lab})", "E_classes", g, (f"{g}_null",)),
            (f"classes vs real minus shuffled gap ({lab})", "E_classes", f"{g}_excess", ()),
            (
                f"classes vs real gap, shuffled gap and entropy null held constant ({lab})",
                "E_classes",
                g,
                (f"{g}_null", "null_mean_w"),
            ),
        ]
for m, mlab in [("ce", "bits"), ("err", "errors")]:
    g = f"q_{m}_gap"
    TESTS += [
        (f"classes vs real gap ({PRED['q']}, {mlab})", "E_classes", g, ()),
        (f"classes vs real gap, entropy null held constant ({PRED['q']}, {mlab})", "E_classes", g, ("null_mean_w",)),
        (
            f"classes vs real gap, shuffled gap of the unlicensed predictor held constant ({PRED['q']}, {mlab})",
            "E_classes",
            g,
            (f"u_{m}_gap_null",),
        ),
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
pd.DataFrame(rows).to_csv(f"{R}/known_new_null_spearman.csv", index=False)
summ = []
for p in ["u", "e"]:
    for m in ["ce", "err"]:
        g = f"{p}_{m}_gap"
        diff = d0[g] - d0[f"{g}_null"]
        summ.append(
            dict(predictor=PRED[p], measure=m, n_tables=len(d0),
                 median_real_gap=d0[g].median(), median_shuffled_gap=d0[f"{g}_null"].median(),
                 n_real_above_shuffled=int((diff > 0).sum()),
                 wilcoxon_p=wilcoxon(d0[g], d0[f"{g}_null"]).pvalue,
                 median_real_known=d0[f"{p}_{m}_in"].median(),
                 median_shuffled_known=d0[f"{p}_{m}_in_null"].median(),
                 median_real_new=d0[f"{p}_{m}_out"].median(),
                 median_shuffled_new=d0[f"{p}_{m}_out_null"].median())
        )
pd.DataFrame(summ).to_csv(f"{R}/known_new_null_summary.csv", index=False)
print(pd.DataFrame(summ).round(3).to_string())
r = pd.DataFrame(rows)
print(r[r["sample"] == "main"][["test", "rho", "ci_lang_lo", "ci_lang_hi", "ci_genus_lo", "ci_genus_hi"]].round(2).to_string())
