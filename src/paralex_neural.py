# Title: Neural measure on the Paralex lexicons
# Description: Swaps the Paralex neural values in for the UniMorph ones and recomputes
#   the link between the number of classes and neural bits per form.
# Inputs: RESULTS_DIR, PARALEX_RESULTS_DIR, NEURAL_BY_TABLE.csv,
#   PARALEX_NEURAL_RUNS.csv, OUT_DIR
# Outputs: OUT_DIR/paralex_neural_by_table.csv, OUT_DIR/paralex_neural_spearman.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paralex_helpers import boot, load, stat

R, PX, NB, PN, OUT = sys.argv[1:6]
UNRELIABLE = {"ara_N", "hye_V"}
sp = load(R)
sp = sp[~sp.table.isin(UNRELIABLE)]
px = load(PX)
px = px[(px.n_lexemes >= 200) & (px.E_classes <= 0.8 * px.n_lexemes)]
nb = pd.read_csv(NB)[["table", "I_neural_gpu"]]
sp = sp.merge(nb, on="table", how="left")
runs = pd.read_csv(PN)
pn = (
    runs[runs.n_train_lex == 150]
    .groupby("table")
    .test_bits_per_form.mean()
    .rename("I_neural_gpu")
    .reset_index()
)
pn["table"] = pn.table.str.replace("px_", "", regex=False)
px = px.merge(pn, on="table", how="left")
by = px[["table", "E_classes", "I_neural_gpu"]].merge(
    sp[["table", "E_classes", "I_neural_gpu"]],
    on="table",
    how="left",
    suffixes=("_paralex", "_unimorph"),
)
by.to_csv(f"{OUT}/paralex_neural_by_table.csv", index=False)
swap = pd.concat([sp[~sp.table.isin(px.table)], px], ignore_index=True)
TESTS = [
    ("classes vs neural", "E_classes", "I_neural_gpu", None),
    ("classes vs neural, chance held constant", "E_classes", "I_neural_gpu", "analog_null_mean"),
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
res.to_csv(f"{OUT}/paralex_neural_spearman.csv", index=False)
print(by.round(2).to_string(index=False))
print(res.round(2).to_string(index=False))
