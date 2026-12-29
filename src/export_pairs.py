# Title: Form pairs for analogyR
# Description: Writes, for one table, every pair of forms that Qumin aligned (one row per
#   lexeme and ordered pair of sampled cells), with each segment as one character.
# Inputs: PKG_DIR, QUMIN_OUT_DIR, TABLE_NAME, OUT.csv
# Outputs: OUT.csv (pair, form_x, form_y, x, y)
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import glob
import re
import sys

import pandas as pd

PKG, QOUT, name, out = sys.argv[1:5]


def one_char_per_segment(s):
    """One character per segment: Q###q segment ids become one character each, and the
    X<code>x ids that to_paralex.py writes for non-letter characters (such as vowel signs,
    apostrophes and hyphens) become one stand-in character each."""
    out = []
    for t in s.split(" "):
        if re.fullmatch("Q\\d{3}q", t):
            out.append(chr(19968 + int(t[1:4])))
        elif re.fullmatch("X\\d+x", t):
            # a letter-like stand-in, unique to each character: analogyR can misread
            # punctuation such as hyphens
            out.append(chr(0x3400 + int(t[1:-1])))
        else:
            out.append(t)
    return "".join(out)


forms = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str).set_index("form_id")
phon = forms.phon_form.map(one_char_per_segment)
rows = []
for f in sorted(glob.glob(f"{QOUT}/{name}/patterns/machine_readable/pat_*.csv")):
    d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
    rows.append(
        pd.DataFrame(
            dict(
                pair=f.split("pat_")[-1][:-4],
                form_x=d.form_x.values,
                form_y=d.form_y.values,
                x=phon.reindex(d.form_x).values,
                y=phon.reindex(d.form_y).values,
            )
        )
    )
pd.concat(rows).to_csv(out, index=False)
