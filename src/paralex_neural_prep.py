# Title: Neural input from the Paralex lexicons
# Description: Writes the Paralex tables for the neural model with the phonemic citation
#   form (infinitive or nominative singular) as the lemma, with the lexemes and cells of
#   paralex_prep.py.
# Inputs: PARALEX_DIR, OUT_DIR
# Outputs: OUT_DIR/tables/px_{table}.tsv, OUT_DIR/cells/px_{table}.txt
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import os
import random
import sys

import pandas as pd

SRC, OUT = sys.argv[1:3]
LEX = {
    "fra_V": ("vlexique", "vlexique_paradigms.csv", None, "inf"),
    "est_N": ("estonianparadigms", "estonian_paradigms.csv", "noun", "nom.sg"),
    "est_V": ("estonianparadigms", "estonian_paradigms.csv", "verb", "inf"),
    "por_V": ("europeanportugueseverbs", "portuguese_paradigms.csv", None, "inf"),
}
N_LEX, N_CELLS = (500, 15)
for sub in ["tables", "cells"]:
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
for name, (repo, par, pos, cite) in LEX.items():
    d = pd.read_csv(f"{SRC}/{repo}/{par}", dtype=str, keep_default_na=False)
    if pos:
        lx = pd.read_csv(f"{SRC}/{repo}/estonian_lexemes.csv", dtype=str)
        d = d[d.lexeme.isin(set(lx[lx.POS == pos].lexeme_id))]
    d = d[d.phon_form.str.strip() != ""]
    d = d.drop_duplicates(["lexeme", "cell"], keep="first")
    cit = d[d.cell == cite].set_index("lexeme").phon_form
    nlex = d.lexeme.nunique()
    share = d.groupby("cell").lexeme.nunique() / nlex
    core = sorted(share[share >= 0.5].index)
    d = d[d.cell.isin(core)]
    full = d.groupby("lexeme").cell.nunique()
    lexs = sorted(full[full == len(core)].index)
    random.seed(1)
    lexs = sorted(random.sample(lexs, min(N_LEX, len(lexs))))
    random.seed(1)
    cells = sorted(random.sample(core, min(N_CELLS, len(core))))
    # leave out sampled lexemes with a placeholder such as "#DEF#" (a defective cell) in a
    # sampled cell: the placeholder is not a form
    ph = d[d.lexeme.isin(lexs) & d.cell.isin(cells) & d.phon_form.str.contains("#", regex=False)]
    lexs = [x for x in lexs if x not in set(ph.lexeme)]
    lexs = [x for x in lexs if x in cit.index]
    c = cit[lexs]
    lexs = [x for x in lexs if (c == c[x]).sum() == 1]
    t = d[d.lexeme.isin(lexs) & d.cell.isin(cells)].copy()
    t["lemma"] = t.lexeme.map(cit)
    segs = sorted({s for f in pd.concat([t.phon_form, t.lemma]) for s in f.split()})
    sid = {s: i for i, s in enumerate(segs)}
    enc = lambda f: "".join((chr(19968 + sid[s]) for s in f.split()))
    out = pd.DataFrame({"lexeme": t.lemma.map(enc), "cell": t.cell, "form": t.phon_form.map(enc)})
    out.to_csv(f"{OUT}/tables/px_{name}.tsv", sep="\t", index=False)
    open(f"{OUT}/cells/px_{name}.txt", "w").write("\n".join(cells) + "\n")
    print(name, "lexemes", out.lexeme.nunique(), "cells", len(cells), "segments", len(segs))
