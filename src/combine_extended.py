# Title: Join the core and added tables
# Description: Joins the per-table measures and both null-model tables of the core set
#   and the added tables, and the neural runs used in the analysis (the first GPU run
#   and the second run without its discarded px_ rows), for the extended analysis.
# Inputs: RESULTS_DIR (with nonie/)
# Outputs: RESULTS_DIR/extended/measures_with_neural.csv, null_model_by_table.csv,
#   null_analog_by_table.csv, neural_kaggle.csv
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import sys

import pandas as pd

R = sys.argv[1]
OUT = f"{R}/extended"
core = pd.read_csv(f"{R}/measures_with_neural.csv")
new = pd.read_csv(f"{R}/nonie/measures.csv")
new["I_neural"] = float("nan")
pd.concat([core, new]).to_csv(f"{OUT}/measures_with_neural.csv", index=False)
for f in ["null_model_by_table.csv", "null_analog_by_table.csv"]:
    a = pd.read_csv(f"{R}/{f}")
    b = pd.read_csv(f"{R}/nonie/{f}")
    pd.concat([a, b]).to_csv(f"{OUT}/{f}", index=False)
runs = pd.read_csv(f"{R}/neural_kaggle.csv")
run2 = pd.read_csv(f"{R}/neural_kaggle_2.csv")
run2 = run2[~run2.table.str.startswith("px_")][runs.columns]
pd.concat([runs, run2]).to_csv(f"{OUT}/neural_kaggle.csv", index=False)
