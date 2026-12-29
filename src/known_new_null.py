# Title: Chance baseline for the known/new gap
# Description: Scores two predictors on known words (estimated from every word, the word
#   itself included) and on new words (five-fold cross-validation), on the real table and
#   on shuffled versions of it. Each shuffle gives every lexeme another lexeme's whole set
#   of patterns, which keeps the number and sizes of classes and breaks the link between
#   form and class (the matched-class null of known_new.py). The first predictor is the
#   Qumin-style predictor of known_new.py conditioned on the set of patterns that the first
#   form allows, but with its probabilities spread over every pattern of the cell pair,
#   because a shuffled pattern need not be one that the form allows. The second is the
#   ending classifier of known_new.py. The licensed Qumin-style predictor is also scored on
#   the real table, as a check against known_new.py.
# Inputs: PKG_DIR, QUMIN_OUT_DIR, OUT.csv, number of shuffles (default 20), number of
#   processes (default 4), and optional comma-separated table names (default: every table
#   with Qumin output)
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas, scipy, src/known_new.py
# Author: Ahmad Yasin
# License: MIT

import collections
import glob
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

PKG, QOUT, OUT = sys.argv[1:4]
NREP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
NPROC = int(sys.argv[5]) if len(sys.argv) > 5 else 4
NAMES = sys.argv[6].split(",") if len(sys.argv) > 6 else None

_argv = sys.argv
sys.argv = [_argv[0], PKG, QOUT, os.devnull]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import known_new as kn  # noqa: E402

sys.argv = _argv


def ending_in(xforms, labels):
    """Ending classifier estimated from every word, the word itself included."""
    keys = sorted(set(labels))
    idx = collections.defaultdict(collections.Counter)
    glob_c = collections.Counter()
    for w, y in zip(xforms, labels):
        glob_c[y] += 1
        for L in range(1, min(kn.MAXLEN, len(w)) + 1):
            idx[w[-L:]][y] += 1
    prior = kn.prior_over(glob_c, keys)
    correct = np.zeros(len(labels))
    ce = np.zeros(len(labels))
    for i, (w, y) in enumerate(zip(xforms, labels)):
        c = glob_c
        for L in range(min(kn.MAXLEN, len(w)), 0, -1):
            if w[-L:] in idx:
                c = idx[w[-L:]]
                break
        correct[i] = c.most_common(1)[0][0] == y
        ce[i] = -math.log2(kn.dist(c, sum(c.values()), prior, [y])[y])
    return correct, ce


def set_scores(appl, labels, fx, heldout):
    """Qumin-style predictor conditioned on the applicable set, over every pattern of the
    pair (no licensing), so that it is defined on shuffled tables too."""
    keys = sorted(set(labels))
    correct = np.zeros(len(labels))
    ce = np.zeros(len(labels))
    parts = range(fx.max() + 1) if heldout else [None]
    for k in parts:
        tr = fx != k if heldout else np.ones(len(labels), bool)
        te = ~tr if heldout else tr
        cnt = collections.defaultdict(collections.Counter)
        glob_c = collections.Counter()
        for a, y in zip(appl[tr], labels[tr]):
            cnt[a][y] += 1
            glob_c[y] += 1
        prior = kn.prior_over(glob_c, keys)
        cache = {}
        for i in np.where(te)[0]:
            a, y = appl[i], labels[i]
            if a not in cache:
                c = cnt.get(a, collections.Counter())
                p = kn.dist(c, sum(c.values()), prior, keys)
                cache[a] = (p, max(keys, key=lambda z: (c.get(z, 0), glob_c.get(z, 0), z)))
            p, best = cache[a]
            correct[i] = best == y
            ce[i] = -math.log2(p[y])
    return correct, ce


def score(x, y, l, a, acc, licensed=False):
    fx = kn.folds_of(l)
    for tag, ho in [("in", False), ("out", True)]:
        c, ce = set_scores(a, y, fx, ho)
        acc[f"u_err_{tag}"].append(1 - c.mean())
        acc[f"u_ce_{tag}"].append(ce.mean())
        if licensed:
            c, ce = kn.qumin_scores(a, y, fx, ho)
            acc[f"q_err_{tag}"].append(1 - c.mean())
            acc[f"q_ce_{tag}"].append(ce.mean())
    c, ce = ending_in(x, y)
    acc["e_err_in"].append(1 - c.mean())
    acc["e_ce_in"].append(ce.mean())
    c, ce = kn.ending_scores(x, y, fx)
    acc["e_err_out"].append(1 - c.mean())
    acc["e_ce_out"].append(ce.mean())


def run(name):
    forms = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(kn.one_char_per_segment)
    pairs = []
    for f in sorted(glob.glob(f"{QOUT}/{name}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty:
            continue
        d["pattern"] = d.pattern.astype(float).astype(int).astype(str)
        d["applicable"] = d.applicable.map(
            lambda s: ":".join(sorted(str(int(float(x))) for x in s.split(":")))
        )
        lex = forms.lexeme.reindex(d.form_x).values
        pairs.append(
            (phon.reindex(d.form_x).values, d.pattern.values, lex, d.applicable.values)
        )
    lexemes = sorted(set(forms.lexeme))
    acc = collections.defaultdict(list)
    for x, y, l, a in pairs:
        score(x, y, l, a, acc, licensed=True)
    r = dict(table=name, n_pairs=len(pairs))
    r.update({k: float(np.mean(v)) for k, v in acc.items()})
    rng = np.random.default_rng(1)
    null = collections.defaultdict(list)
    for _ in range(NREP):
        perm = dict(zip(lexemes, rng.permutation(lexemes)))
        vals = collections.defaultdict(list)
        for x, y, l, a in pairs:
            lab = dict(zip(l, y))
            keep = np.array([perm[b] in lab for b in l])
            ynew = np.array([lab[perm[b]] for b in l[keep]])
            score(x[keep], ynew, l[keep], a[keep], vals)
        for k, v in vals.items():
            null[k].append(np.mean(v))
    for k, v in null.items():
        r[f"{k}_null"] = float(np.mean(v))
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    return r


if __name__ == "__main__":
    names = NAMES or sorted(p.split("/")[-2] for p in glob.glob(f"{QOUT}/*/entropies.csv"))
    with Pool(NPROC) as pool:
        rows = pool.map(run, names, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
