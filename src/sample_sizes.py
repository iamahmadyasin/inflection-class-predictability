# Title: Sample sizes
# Description: Counts the lexemes sampled into each table and the lexemes left after
#   Qumin's alignment, so that the share lost to alignment can be reported.
# Inputs: TABLE_DIR MEASURES.csv [TABLE_DIR MEASURES.csv ...] OUT.csv
# Outputs: OUT.csv with table, sampled, aligned and lost (share of sampled lexemes)
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import glob
import os
import sys

import pandas as pd

*pairs, OUT = sys.argv[1:]
rows = []
for tdir, mfile in zip(pairs[::2], pairs[1::2]):
    m = pd.read_csv(mfile).set_index("table")
    for f in sorted(glob.glob(f"{tdir}/*.tsv")):
        t = os.path.basename(f)[:-4]
        if t in m.index:
            n = pd.read_csv(f, sep="\t", usecols=["lexeme"]).lexeme.nunique()
            rows.append(dict(table=t, sampled=n, aligned=int(m.loc[t, "n_lexemes"])))
df = pd.DataFrame(rows)
df["lost"] = 1 - df.aligned / df.sampled
df.to_csv(OUT, index=False)
print(len(df), "tables")
