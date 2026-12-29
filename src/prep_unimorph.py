# Title: Build inflection tables from UniMorph
# Description: Reads the UniMorph files of each language and builds one table per part
#   of speech (nouns, verbs): core cells filled for at least half the lexemes, mostly
#   multiword cells dropped, complete lexemes only, the first form where a cell has
#   several, 500 lexemes drawn at random (seed 1). A table is kept if it has at least 200
#   lexemes and 4 cells.
# Inputs: UNIMORPH_DIR (one folder per language, as cloned by src/get_data.sh), OUT_DIR
# Outputs: OUT_DIR/{lang}_{pos}.tsv (lexeme, cell, form), OUT_DIR/inventory.csv
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import collections
import lzma
import os
import random
import re
import sys

import pandas as pd

UM, OUT = (sys.argv[1], sys.argv[2])
N_LEX, MIN_LEX = (500, 200)
INHERENT = {"MASC", "FEM", "NEUT", "ANIM", "INAN", "HUM", "NHUM", "MASC+FEM"}
os.makedirs(OUT, exist_ok=True)
FILES = {
    "fin": ["fin.1", "fin.2"],
    "krl": ["krl"],
    "lud": ["lud-new-written-ludian"],
    "olo": ["olo-new-written-livvic"],
    "vep": ["vep-new-written-veps"],
    "heb": ["heb"],
    "uzb": ["uzb", "uzb_verbs"],
}


def lines(path):
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            yield ln.rstrip("\n")


def pos_of(tags):
    t = tags.split(";")
    if "N" in t:
        return "N"
    if "V" in t:
        return "V"
    return None


inv = []
for lang in sorted(os.listdir(UM)):
    d = os.path.join(UM, lang)
    names = FILES.get(lang, [lang])
    paths = [os.path.join(d, n) for n in names if os.path.exists(os.path.join(d, n))]
    data = collections.defaultdict(lambda: collections.defaultdict(dict))
    overab = collections.Counter()
    for p in paths:
        for ln in lines(p):
            parts = ln.split("\t")
            if len(parts) < 3:
                continue
            lemma, form, tags = (parts[0].strip(), parts[1].strip(), parts[2].strip())
            if not lemma or not form or " " in lemma or re.search("\\d", lemma + form):
                continue
            pos = pos_of(tags)
            if pos is None:
                continue
            drop = {pos} | (INHERENT if pos == "N" else set())
            cell = ";".join(sorted((t for t in tags.split(";") if t not in drop)))
            if cell in data[pos][lemma]:
                overab[pos] += 1
                continue
            data[pos][lemma][cell] = form
    for pos, lex in data.items():
        nlex = len(lex)
        if nlex < MIN_LEX:
            continue
        cc = collections.Counter((c for cells in lex.values() for c in cells))
        core = sorted((c for c, k in cc.items() if k >= 0.5 * nlex))
        mw = {
            c: sum((" " in cells[c] for cells in lex.values() if c in cells)) / cc[c] for c in core
        }
        periph = [c for c in core if mw[c] >= 0.5]
        core = [c for c in core if mw[c] < 0.5]
        complete = sorted(
            (
                l
                for l, cells in lex.items()
                if all((c in cells for c in core)) and (not any((" " in cells[c] for c in core)))
            )
        )
        row = dict(
            lang=lang,
            pos=pos,
            lexemes_all=nlex,
            core_cells=len(core),
            complete_lexemes=len(complete),
            overabundant_dropped=overab[pos],
            periphrastic_cells_dropped=len(periph),
            files=";".join((os.path.basename(p) for p in paths)),
        )
        if len(core) >= 4 and len(complete) >= MIN_LEX:
            random.seed(1)
            samp = random.sample(complete, min(N_LEX, len(complete)))
            rows = [(l, c, lex[l][c]) for l in samp for c in core]
            pd.DataFrame(rows, columns=["lexeme", "cell", "form"]).to_csv(
                f"{OUT}/{lang}_{pos}.tsv", sep="\t", index=False
            )
            row["sampled_lexemes"] = len(samp)
        else:
            row["sampled_lexemes"] = 0
        inv.append(row)
        print(row, flush=True)
pd.DataFrame(inv).to_csv(f"{OUT}/inventory.csv", index=False)
