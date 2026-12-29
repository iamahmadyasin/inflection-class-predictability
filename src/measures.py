# Title: E- and I-measures per table
# Description: Computes the E-measures (cells, distinct forms, inflection classes,
#   pattern fragmentation) and the I-measures (Qumin conditional entropy with plug-in,
#   Miller-Madow and Chao-Shen estimates, and the error of a longest-shared-ending
#   analogical classifier, five folds by lexeme) for every table.
# Inputs: TABLES_DIR, CELLS_DIR, PKG_DIR, QUMIN_OUT_DIR, OUT.csv
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas
# Author: Ahmad Yasin
# License: MIT

import collections
import glob
import math
import random
import re
import sys

import numpy as np
import pandas as pd


def one_char_per_segment(s):
    """One character per segment: Q###q segment ids become one character each, and the
    X<code>x ids that to_paralex.py writes for non-letter characters (such as vowel signs,
    apostrophes and hyphens) become that character."""
    out = []
    for t in s.split(" "):
        if re.fullmatch("Q\\d{3}q", t):
            out.append(chr(19968 + int(t[1:4])))
        elif re.fullmatch("X\\d+x", t):
            out.append(chr(int(t[1:-1])))
        else:
            out.append(t)
    return "".join(out)


TAB, CEL, PKG, QOUT, OUT = sys.argv[1:6]


def H(counts):
    n = sum(counts)
    return -sum((c / n * math.log2(c / n) for c in counts if c))


def H_MM(counts):
    n = sum(counts)
    k = sum((1 for c in counts if c))
    return H(counts) + (k - 1) / (2 * n) / math.log(2)


def H_CS(counts):
    n = sum(counts)
    f1 = sum((1 for c in counts if c == 1))
    if f1 == n:
        f1 = n - 1
    C = 1 - f1 / n
    h = 0.0
    for c in counts:
        if not c:
            continue
        p = C * c / n
        h -= p * math.log2(p) / (1 - (1 - p) ** n)
    return h


def cond(df, cls_col, y_col, f):
    tot = len(df)
    h = 0.0
    for _, g in df.groupby(cls_col):
        h += len(g) / tot * f(list(collections.Counter(g[y_col]).values()))
    return h


def analog_error(xforms, labels, lexemes, maxlen=6, folds=5, seed=1):
    lex = sorted(set(lexemes))
    random.Random(seed).shuffle(lex)
    fold = {l: i % folds for i, l in enumerate(lex)}
    fx = np.array([fold[l] for l in lexemes])
    correct = 0
    for k in range(folds):
        tr = fx != k
        idx = collections.defaultdict(collections.Counter)
        glob_c = collections.Counter()
        for w, y in zip(xforms[tr], labels[tr]):
            glob_c[y] += 1
            for L in range(1, min(maxlen, len(w)) + 1):
                idx[w[-L:]][y] += 1
        for w, y in zip(xforms[~tr], labels[~tr]):
            pred = None
            for L in range(min(maxlen, len(w)), 0, -1):
                if w[-L:] in idx:
                    pred = idx[w[-L:]].most_common(1)[0][0]
                    break
            if pred is None:
                pred = glob_c.most_common(1)[0][0]
            correct += pred == y
    return 1 - correct / len(labels)


rows = []
for qd in sorted(glob.glob(f"{QOUT}/*/entropies.csv")):
    name = qd.split("/")[-2]
    lang, pos = name.split("_")
    tab = pd.read_csv(f"{TAB}/{name}.tsv", sep="\t", dtype=str, keep_default_na=False)
    tab["form"] = tab.form.str.lower()
    forms = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str)
    keep = set(forms.lexeme)
    r = dict(
        table=name,
        lang=lang,
        pos=pos,
        n_lexemes=len(keep),
        E_cells=tab.cell.nunique(),
        E_forms=tab.groupby("lexeme").form.nunique().mean(),
    )
    ent = pd.read_csv(qd)
    r["I_H_qumin"] = ent[ent.measure == "cond_entropy"].value.mean()
    mc = open(f"{QOUT}/{name}/microclasses.txt").read().splitlines()
    r["E_classes"] = sum((1 for ln in mc if ln and (not ln.startswith("\t"))))
    phon = forms.set_index("form_id").phon_form.map(one_char_per_segment)
    frag, hs, hmm, hcs, an = ([], [], [], [], [])
    for f in glob.glob(f"{QOUT}/{name}/patterns/machine_readable/pat_*.csv"):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern"])
        if d.empty:
            continue
        frag.append(d.pattern.nunique())
        lexx = forms.set_index("form_id").lexeme.reindex(d.form_x).values
        for cls, xcol in [("applicable", "form_x")]:
            dd = d.dropna(subset=[cls])
            hs.append(cond(dd, cls, "pattern", H))
            hmm.append(cond(dd, cls, "pattern", H_MM))
            hcs.append(cond(dd, cls, "pattern", H_CS))
            an.append(analog_error(phon.reindex(d[xcol]).values, d.pattern.values, lexx))
    r.update(
        E_frag=np.mean(frag),
        I_H=np.mean(hs),
        I_H_MM=np.mean(hmm),
        I_H_CS=np.mean(hcs),
        I_analog=np.mean(an),
        n_pairs=len(hs),
    )
    rows.append(r)
    print(r, flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
