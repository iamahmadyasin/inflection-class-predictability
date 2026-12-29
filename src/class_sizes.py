# Title: Class sizes
# Description: Reads Qumin's microclasses for every table and writes the number of
#   classes, the number of classes with at least 2 and at least 5 lexemes, and the share
#   of lexemes that are alone in their class or in a class of at most 5.
# Inputs: one or more QUMIN_OUT_DIR, then OUT.csv (last argument)
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas
# Author: Ahmad Yasin
# License: MIT

import glob
import re
import sys

import numpy as np
import pandas as pd

*QDIRS, OUT = sys.argv[1:]
rows = []
for q in QDIRS:
    for f in sorted(glob.glob(f"{q}/*/microclasses.txt")):
        sizes = np.array(
            [
                int(m.group(1))
                for ln in open(f).read().splitlines()
                if ln and not ln.startswith("\t") and (m := re.search(r"\((\d+)\)\s*$", ln))
            ]
        )
        n = sizes.sum()
        rows.append(
            dict(
                table=f.split("/")[-2],
                classes=len(sizes),
                classes_2plus=int((sizes >= 2).sum()),
                classes_5plus=int((sizes >= 5).sum()),
                lexemes=int(n),
                share_singleton=float(sizes[sizes == 1].sum() / n),
                share_small=float(sizes[sizes <= 5].sum() / n),
            )
        )
pd.DataFrame(rows).to_csv(OUT, index=False)
print(len(rows), "tables")
