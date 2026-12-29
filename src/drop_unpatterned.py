# Title: Drop unaligned lexemes
# Description: Removes from a Qumin package the lexemes whose forms got no alternation
#   pattern in some cell pair, so that Qumin can be rerun. Called by run_qumin.sh.
# Inputs: PKG_DIR, QUMIN_OUT_DIR
# Outputs: PKG_DIR/forms.csv (rewritten), PKG_DIR/dropped_lexemes.txt
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import glob
import sys

import pandas as pd

pkg, out = (sys.argv[1], sys.argv[2])
forms = pd.read_csv(f"{pkg}/forms.csv", dtype=str)
bad = set()
for f in glob.glob(f"{out}/patterns/machine_readable/pat_*.csv"):
    d = pd.read_csv(f, dtype=str)
    bad |= set(d.loc[d.pattern.isna(), "form_x"])
lex = set(forms.loc[forms.form_id.isin(bad), "lexeme"])
forms[~forms.lexeme.isin(lex)].to_csv(f"{pkg}/forms.csv", index=False)
open(f"{pkg}/dropped_lexemes.txt", "w").write("\n".join(sorted(lex)) + "\n")
print(pkg, "dropped", len(lex), "lexemes of", forms.lexeme.nunique())
