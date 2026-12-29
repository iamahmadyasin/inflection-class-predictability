# Title: Concatenate tables
# Description: Writes the rows of several CSV files with the same columns to one file,
#   sorted by the first column.
# Inputs: OUT.csv IN.csv [IN.csv ...]
# Outputs: OUT.csv
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import sys

import pandas as pd

out, *ins = sys.argv[1:]
d = pd.concat([pd.read_csv(f) for f in ins], ignore_index=True)
d.sort_values(d.columns[0]).to_csv(out, index=False)
print(len(d), "rows")
