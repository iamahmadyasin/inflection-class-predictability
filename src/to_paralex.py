# Title: Convert a table to a Qumin package
# Description: Writes a minimal Paralex package for one table in spelling, restricted to
#   the sampled cells. Each character is one segment with a one-hot feature vector.
# Inputs: TABLE.tsv, OUT_DIR, CELLS_FILE
# Outputs: OUT_DIR/forms.csv, OUT_DIR/sounds.csv, OUT_DIR/package.json and related files
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import json
import os
import sys

import pandas as pd

table, out, cells_file = (sys.argv[1], sys.argv[2], sys.argv[3])
os.makedirs(out, exist_ok=True)
cells = [c.strip() for c in open(cells_file) if c.strip()]
df = pd.read_csv(table, sep="\t", dtype=str, keep_default_na=False)
df = df[df.cell.isin(cells)].copy()


def tok(c):
    return c if c.isalpha() else f"X{ord(c)}x"


df["phon_form"] = df.form.str.lower().map(lambda w: " ".join((tok(c) for c in w)))
cellid = {c: f"c{i:03d}" for i, c in enumerate(sorted(cells))}
df["cell_id"] = df.cell.map(cellid)
df["lexeme_id"] = "L" + pd.factorize(df.lexeme)[0].astype(str)
df["form_id"] = ["f%d" % i for i in range(len(df))]
df[["form_id", "lexeme_id", "cell_id", "phon_form"]].rename(
    columns={"lexeme_id": "lexeme", "cell_id": "cell"}
).to_csv(f"{out}/forms.csv", index=False)
pd.DataFrame({"cell_id": list(cellid.values()), "label": list(cellid.keys())}).to_csv(
    f"{out}/cells.csv", index=False
)
segs = sorted({s for f in df.phon_form for s in f.split(" ")})
snd = pd.DataFrame("", index=segs, columns=[f"is_{i}" for i in range(len(segs))])
for i, s in enumerate(segs):
    snd.loc[s, f"is_{i}"] = "1"
snd.index.name = "sound_id"
snd.to_csv(f"{out}/sounds.csv")
pkg = {
    "name": os.path.basename(out.rstrip("/")).lower().replace("_", "-"),
    "resources": [
        {
            "name": "forms",
            "path": "forms.csv",
            "format": "csv",
            "profile": "tabular-data-resource",
            "schema": {
                "fields": [
                    {"name": n, "type": "string"}
                    for n in ["form_id", "lexeme", "cell", "phon_form"]
                ]
            },
        },
        {
            "name": "cells",
            "path": "cells.csv",
            "format": "csv",
            "profile": "tabular-data-resource",
            "schema": {
                "fields": [
                    {"name": "cell_id", "type": "string"},
                    {"name": "label", "type": "string"},
                ]
            },
        },
        {"name": "sounds", "path": "sounds.csv", "format": "csv"},
    ],
}
json.dump(pkg, open(f"{out}/package.json", "w"), indent=1)
print(out, len(df), "forms", len(segs), "segments", len(cells), "cells")
