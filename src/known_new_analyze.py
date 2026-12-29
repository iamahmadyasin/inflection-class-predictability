# Title: Analysis of known and new words, and of fragmentation
# Description: Relates the number of inflection classes to the measures of known_new.py
#   on the main tables, with and without the chance level held constant (partial
#   Spearman correlation, 95% bootstrap intervals over languages and over genera). Tests
#   whether the extra cost of new words over known words, with the predictor and the
#   metric fixed, grows with the number of classes, and how mean pattern fragmentation
#   relates to the number of classes and to held-out error.
# Inputs: RESULTS_DIR (with extended/extended_tables.csv and known_new_by_table.csv)
# Outputs: RESULTS_DIR/known_new_spearman.csv, RESULTS_DIR/known_new_summary.csv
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
kn = pd.read_csv(f"{R}/known_new_by_table.csv")
d0 = ext.merge(kn, on="table", suffixes=("", "_kn"))
assert len(d0) == len(ext), (len(d0), len(ext))
d0["q_ce_gap"] = d0.q_ce_out - d0.q_ce_in
d0["q_err_gap"] = d0.q_err_out - d0.q_err_in
d0["verb"] = (d0.pos == "V").astype(float)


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


TESTS = [
    ("classes vs Qumin entropy (plug-in, known words)", "E_classes", "H_plugin", ()),
    ("  chance held constant", "E_classes", "H_plugin", ("null_mean_w",)),
    ("classes vs Qumin-style cross-entropy, known words", "E_classes", "q_ce_in", ()),
    ("  chance held constant", "E_classes", "q_ce_in", ("null_mean_w",)),
    ("classes vs Qumin-style cross-entropy, new words", "E_classes", "q_ce_out", ()),
    ("  chance held constant", "E_classes", "q_ce_out", ("null_mean_w",)),
    ("classes vs Qumin-style error, known words", "E_classes", "q_err_in", ()),
    ("  chance held constant", "E_classes", "q_err_in", ("null_mean_w",)),
    ("classes vs Qumin-style error, new words", "E_classes", "q_err_out", ()),
    ("  chance held constant", "E_classes", "q_err_out", ("null_mean_w",)),
    ("classes vs extra cross-entropy of new over known words", "E_classes", "q_ce_gap", ()),
    ("  chance held constant", "E_classes", "q_ce_gap", ("null_mean_w",)),
    ("classes vs extra error of new over known words", "E_classes", "q_err_gap", ()),
    ("  chance held constant", "E_classes", "q_err_gap", ("null_mean_w",)),
    ("classes vs ending-classifier error, new words", "E_classes", "end_err_out", ()),
    ("  chance held constant", "E_classes", "end_err_out", ("end_err_out_null",)),
    ("classes vs ending-classifier cross-entropy, new words", "E_classes", "end_ce_out", ()),
    ("  chance held constant", "E_classes", "end_ce_out", ("end_ce_out_null",)),
    ("classes vs mean fragmentation (tokens)", "E_classes", "frag_mean_tokens", ()),
    ("classes vs mean fragmentation (pattern types)", "E_classes", "frag_mean_types", ()),
    ("fragmentation vs ending-classifier error", "frag_mean_tokens", "end_err_out", ()),
    (
        "  chance held constant",
        "frag_mean_tokens",
        "end_err_out",
        ("end_err_out_null",),
    ),
    (
        "classes vs ending-classifier error, chance and fragmentation held constant",
        "E_classes",
        "end_err_out",
        ("end_err_out_null", "frag_mean_tokens"),
    ),
    ("fragmentation vs Qumin entropy", "frag_mean_tokens", "H_plugin", ()),
    ("classes vs analogyR fragmentation", "E_classes", "gn_frag_mean", ()),
    ("analogyR fragmentation vs ending-classifier error", "gn_frag_mean", "end_err_out", ()),
    (
        "  chance held constant",
        "gn_frag_mean",
        "end_err_out",
        ("end_err_out_null",),
    ),
    (
        "classes vs ending-classifier error, chance and analogyR fragmentation held constant",
        "E_classes",
        "end_err_out",
        ("end_err_out_null", "gn_frag_mean"),
    ),
    ("Qumin-based vs analogyR fragmentation", "frag_mean_tokens", "gn_frag_mean", ()),
    ("cells vs mean fragmentation", "E_cells", "frag_mean_tokens", ()),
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
            dict(
                sample=sample,
                test=lab.strip(),
                x=x,
                y=y,
                control=" + ".join(zs),
                n_tables=len(d),
                n_langs=d.lang.nunique(),
                rho=stat(d, x, y, zs),
                ci_lang_lo=lo,
                ci_lang_hi=hi,
                ci_genus_lo=glo,
                ci_genus_hi=ghi,
            )
        )
res = pd.DataFrame(rows)
res.to_csv(f"{R}/known_new_spearman.csv", index=False)
cols = [
    "H_plugin",
    "q_ce_in",
    "q_ce_out",
    "q_err_in",
    "q_err_out",
    "end_err_out",
    "end_ce_out",
    "frag_mean_tokens",
    "rho_frag_err_items",
    "gn_frag_mean",
    "rho_gn_frag_err_items",
    "gn_err_out_frag01",
    "gn_err_out_frag2",
    "gn_err_out_frag3p",
    "err_out_frag01",
    "err_out_frag2",
    "err_out_frag3p",
]
summ = d0[cols].median().to_frame("median_main").T
summ["tables_frag_err_items_positive"] = int((d0.rho_frag_err_items > 0).sum())
summ["tables_frag_err_items_defined"] = int(d0.rho_frag_err_items.notna().sum())
summ["tables_gn_frag_err_items_positive"] = int((d0.rho_gn_frag_err_items > 0).sum())
summ["tables_new_ce_above_known"] = int((d0.q_ce_gap > 0).sum())
summ["tables"] = len(d0)
summ.to_csv(f"{R}/known_new_summary.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 75)
print(res[res["sample"] == "main"].round(2).to_string(index=False))
print(summ.round(3).T.to_string())
