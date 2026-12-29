# Title: Mixed models with genus and language effects
# Description: Fits linear mixed models on ranked, standardised variables with random
#   intercepts for genus and language within genus (and, as a check, family, genus and
#   language), for the main E-I relations.
# Inputs: RESULTS_DIR (with measures_with_neural.csv and both null tables)
# Outputs: RESULTS_DIR/family_model.csv
# Dependencies: Python 3, numpy, pandas, statsmodels
# Author: Ahmad Yasin
# License: MIT

import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from genera import GENUS, NEW_UNRELIABLE, family

R = sys.argv[1]
warnings.filterwarnings("ignore")
df = (
    pd.read_csv(f"{R}/measures_with_neural.csv")
    .merge(
        pd.read_csv(f"{R}/null_model_by_table.csv")[["table", "null_mean_w", "ratio_w"]], on="table"
    )
    .merge(
        pd.read_csv(f"{R}/null_analog_by_table.csv")[["table", "analog_null_mean", "analog_ratio"]],
        on="table",
    )
)
df = df[~df.table.isin({"ara_N", "hye_V"} | NEW_UNRELIABLE)].copy()
df["genus"] = df.lang.map(GENUS)
df["family"] = df.genus.map(family)
df["verb"] = (df.pos == "V").astype(int)
MODELS = [
    ("cells vs Qumin entropy (Cotterell direction)", "I_H", "E_cells", None),
    ("distinct forms vs Qumin entropy", "I_H", "E_forms", None),
    ("classes vs Qumin entropy", "I_H", "E_classes", None),
    ("classes vs Qumin entropy, chance held constant", "I_H", "E_classes", "null_mean_w"),
    ("classes vs entropy as share of chance", "ratio_w", "E_classes", None),
    ("classes vs analogical error", "I_analog", "E_classes", None),
    (
        "classes vs analogical error, chance held constant",
        "I_analog",
        "E_classes",
        "analog_null_mean",
    ),
    ("classes vs analogical error as share of chance", "analog_ratio", "E_classes", None),
]


def z(x):
    r = rankdata(x)
    return (r - r.mean()) / r.std()


def fit(d, structure):
    if structure == "F":
        kw = dict(
            groups="family", re_formula="1", vc_formula={"genus": "0+C(genus)", "lang": "0+C(lang)"}
        )
    else:
        kw = dict(groups="genus", re_formula="1", vc_formula={"lang": "0+C(lang)"})
    for method in ["lbfgs", "powell"]:
        try:
            m = smf.mixedlm(d.formula, d.data, **kw).fit(reml=True, method=method)
            if np.isfinite(m.params).all():
                return (m, method)
        except Exception as e:
            err = e
    return (None, "failed")


rows = []
for subset, sub in [("all", df), ("verbs", df[df.pos == "V"]), ("nouns", df[df.pos == "N"])]:
    for lab, y, x, c in MODELS:
        cols = [y, x] + ([c] if c else []) + ["lang", "genus", "family", "verb"]
        d = sub[cols].dropna().copy()
        d["Y"], d["X"] = (z(d[y]), z(d[x]))
        f = "Y ~ X" + (" + C_" if c else "") + (" + verb" if subset == "all" else "")
        if c:
            d["C_"] = z(d[c])
        for st in ["F", "G"]:

            class S:
                pass

            s = S()
            s.formula, s.data = (f, d)
            m, how = fit(s, st)
            if m is None:
                rows.append(dict(subset=subset, model=lab, structure=st, n=len(d), fit="failed"))
                continue
            ci = m.conf_int().loc["X"]
            rows.append(
                dict(
                    subset=subset,
                    model=lab,
                    structure=st,
                    n=len(d),
                    n_langs=d.lang.nunique(),
                    n_genera=d.genus.nunique(),
                    n_families=d.family.nunique(),
                    slope=m.params["X"],
                    ci_lo=ci[0],
                    ci_hi=ci[1],
                    p=m.pvalues["X"],
                    fit=how,
                    converged=bool(m.converged),
                )
            )
res = pd.DataFrame(rows)
res.to_csv(f"{R}/family_model.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 50)
print(res.round(3).to_string(index=False))
