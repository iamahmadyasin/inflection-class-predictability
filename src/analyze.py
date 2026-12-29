# Title: E-measures against I-measures
# Description: Spearman correlations between every E-measure and every I-measure, with
#   95% bootstrap intervals resampling languages, for all tables and for nouns and verbs.
#   Also adds the first neural column (CPU runs) to the measures.
# Inputs: MEASURES.csv, NEURAL_DIR (results/neural), OUT_DIR
# Outputs: OUT_DIR/E_I_spearman.csv, OUT_DIR/I_rank_agreement.csv,
#   OUT_DIR/E_rank_agreement.csv, OUT_DIR/measures_with_neural.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

M, NDIR, OUT = sys.argv[1:4]
UNRELIABLE = {"ara_N", "hye_V"}
df = pd.read_csv(M)
neu = []
for f in glob.glob(f"{NDIR}/*_s1.json"):
    j = json.load(open(f))
    neu.append({"table": os.path.basename(f)[:-8], "I_neural": j["test_bits_per_form"]})
if neu:
    df = df.merge(pd.DataFrame(neu), on="table", how="left")
else:
    df["I_neural"] = np.nan
E = ["E_cells", "E_forms", "E_classes", "E_frag"]
I = ["I_H", "I_H_CS", "I_analog", "I_neural"]


def rho_ci(d, e, i, B=2000, seed=1):
    d = d[[e, i, "lang"]].dropna()
    if len(d) < 6:
        return (len(d), np.nan, np.nan, np.nan)
    r = spearmanr(d[e], d[i]).statistic
    rng = np.random.default_rng(seed)
    langs = d.lang.unique()
    bs = []
    groups = {l: g for l, g in d.groupby("lang")}
    for _ in range(B):
        s = pd.concat([groups[l] for l in rng.choice(langs, len(langs))])
        if s[e].nunique() > 1 and s[i].nunique() > 1:
            bs.append(spearmanr(s[e], s[i]).statistic)
    return (len(d), r, np.percentile(bs, 2.5), np.percentile(bs, 97.5))


def table(d, tag):
    rows = []
    for subset, dd in [("all", d), ("nouns", d[d.pos == "N"]), ("verbs", d[d.pos == "V"])]:
        for e in E:
            for i in I:
                n, r, lo, hi = rho_ci(dd, e, i)
                rows.append(
                    dict(
                        sample=tag,
                        subset=subset,
                        E=e,
                        I=i,
                        n_tables=n,
                        rho=r,
                        ci_lo=lo,
                        ci_hi=hi,
                        sign=("+" if lo > 0 else "-" if hi < 0 else "0") if not np.isnan(r) else "",
                    )
                )
    return pd.DataFrame(rows)


main = df[~df.table.isin(UNRELIABLE)]
res = pd.concat(
    [
        table(main, "main"),
        table(df, "with_unreliable"),
        table(main[main.table.isin(df.dropna(subset=["I_neural"]).table)], "neural_subset"),
    ]
)
res.to_csv(f"{OUT}/E_I_spearman.csv", index=False)
agree = main[I].corr(method="spearman")
agree.to_csv(f"{OUT}/I_rank_agreement.csv")
eagree = main[E].corr(method="spearman")
eagree.to_csv(f"{OUT}/E_rank_agreement.csv")
df.to_csv(f"{OUT}/measures_with_neural.csv", index=False)
pd.set_option("display.width", 200)
print(res[res["sample"] == "main"].round(2).to_string(index=False))
print(
    res[(res["sample"] == "neural_subset") & (res.subset == "all")].round(2).to_string(index=False)
)
print(agree.round(2))
print(eagree.round(2))
