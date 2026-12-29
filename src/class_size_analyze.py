# Title: Analysis of class sizes
# Description: Tests whether the link between the number of classes and the held-out
#   measures depends on small classes: the classes are counted again with at least 2 and
#   at least 5 lexemes, and the share of lexemes alone in their class is held constant.
#   Partial Spearman correlations on the main tables, 95% bootstrap intervals over
#   languages and over genera.
# Inputs: RESULTS_DIR (with extended/extended_tables.csv, known_new_by_table.csv and
#   class_sizes_by_table.csv)
# Outputs: RESULTS_DIR/class_size_spearman.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

R = sys.argv[1]
et = pd.read_csv(f"{R}/extended/extended_tables.csv")
d0 = (
    et[~et.unreliable]
    .merge(pd.read_csv(f"{R}/known_new_by_table.csv"), on="table", suffixes=("", "_kn"))
    .merge(pd.read_csv(f"{R}/class_sizes_by_table.csv"), on="table")
)
assert (d0.classes == d0.E_classes).all()
d0["q_ce_gap"] = d0.q_ce_out - d0.q_ce_in


def stat(d, x, y, zs=()):
    a, b = rankdata(d[x]), rankdata(d[y])
    if zs:
        X = np.c_[[np.ones(len(d))] + [rankdata(d[z]) for z in zs]].T
        a = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
        b = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    return np.corrcoef(a, b)[0, 1]


def boot(d, x, y, zs, by, B=1000, seed=1):
    rng = np.random.default_rng(seed)
    g = {k: s for k, s in d.groupby(by)}
    keys = list(g)
    bs = [stat(pd.concat([g[k] for k in rng.choice(keys, len(keys))]), x, y, zs) for _ in range(B)]
    bs = [v for v in bs if not np.isnan(v)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


EN, EH = ("end_err_out_null",), ("null_mean_w",)
TESTS = [
    ("classes vs share of lexemes alone in their class", "E_classes", "share_singleton", ()),
    ("classes vs held-out error, chance held constant", "E_classes", "end_err_out", EN),
    ("classes of 2+ vs held-out error, chance held constant", "classes_2plus", "end_err_out", EN),
    ("classes of 5+ vs held-out error, chance held constant", "classes_5plus", "end_err_out", EN),
    (
        "classes vs held-out error, chance and share alone held constant",
        "E_classes",
        "end_err_out",
        EN + ("share_singleton",),
    ),
    ("share alone vs held-out error, chance held constant", "share_singleton", "end_err_out", EN),
    ("classes of 2+ vs new-minus-known gap, chance held constant", "classes_2plus", "q_ce_gap", EH),
    ("classes of 5+ vs new-minus-known gap, chance held constant", "classes_5plus", "q_ce_gap", EH),
    (
        "classes vs new-minus-known gap, chance and share alone held constant",
        "E_classes",
        "q_ce_gap",
        EH + ("share_singleton",),
    ),
    ("classes of 2+ vs entropy, chance held constant", "classes_2plus", "I_H", EH),
    ("classes of 5+ vs entropy, chance held constant", "classes_5plus", "I_H", EH),
    ("share alone vs entropy, chance held constant", "share_singleton", "I_H", EH),
    ("classes of 2+ vs share alone", "classes_2plus", "share_singleton", ()),
]
rows = []
for lab, x, y, zs in TESTS:
    lo, hi = boot(d0, x, y, zs, "lang")
    glo, ghi = boot(d0, x, y, zs, "genus")
    rows.append(
        dict(
            test=lab,
            x=x,
            y=y,
            control=" + ".join(zs),
            n_tables=len(d0),
            rho=stat(d0, x, y, zs),
            ci_lang_lo=lo,
            ci_lang_hi=hi,
            ci_genus_lo=glo,
            ci_genus_hi=ghi,
        )
    )
res = pd.DataFrame(rows)
res.to_csv(f"{R}/class_size_spearman.csv", index=False)
print(res.round(2).to_string(index=False))
print("median share alone:", round(d0.share_singleton.median(), 3), "median classes 2+:", d0.classes_2plus.median(), "5+:", d0.classes_5plus.median())
