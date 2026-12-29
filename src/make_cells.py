# Title: Draw the cell sample
# Description: Draws up to 15 cells at random (seed 1) from each table. Every I-measure
#   uses this sample.
# Inputs: TABLES_DIR, CELLS_DIR
# Outputs: CELLS_DIR/{table}.txt
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import glob
import os
import random
import sys

import pandas as pd

TAB, CEL = sys.argv[1:3]
os.makedirs(CEL, exist_ok=True)
for p in sorted(glob.glob(f"{TAB}/*.tsv")):
    name = os.path.basename(p)[:-4]
    cells = sorted(pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False).cell.unique())
    random.seed(1)
    open(f"{CEL}/{name}.txt", "w").write(
        "\n".join(sorted(random.sample(cells, min(15, len(cells))))) + "\n"
    )
