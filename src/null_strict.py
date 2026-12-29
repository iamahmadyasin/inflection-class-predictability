# Title: Stricter chance baselines for the analogical classifier
# Description: For every table and ordered pair of cells, scores the held-out ending
#   classifier of known_new.py (five-fold cross-validation) on the real table and on two
#   stricter shuffles. In the first, a word's pattern is exchanged only with words whose
#   form in the first cell has the same exponent (the form with the lexeme's stem, the
#   longest common subsequence of its forms, replaced by a placeholder, as in
#   null_model.py), so the shuffle keeps whatever the visible exponent reveals and breaks
#   only what the rest of the word adds. In the second, patterns are exchanged only among
#   words with the same set of patterns that Qumin finds applicable to the first form.
#   Error rates and cross-entropies are averaged over cell pairs and over shuffles.
# Inputs: PKG_DIR, QUMIN_OUT_DIR, OUT.csv, number of shuffles (default 20), number of
#   processes (default 4), and optional comma-separated table names (default: every table
#   with Qumin output)
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas, scipy, src/known_new.py
# Author: Ahmad Yasin
# License: MIT

import collections
import glob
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


def lcs(a, b):
    """Longest common subsequence of two segment lists (as in null_model.py)."""
    n, m = len(a), len(b)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif L[i + 1][j] >= L[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def template(form, stem):
    """The form with the stem replaced by a placeholder (as in null_model.py)."""
    n, m = len(form), len(stem)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if form[i] == stem[j] else max(L[i + 1][j], L[i][j + 1])
    out, i, j = [], 0, 0
    while i < n:
        if j < m and form[i] == stem[j] and L[i][j] == L[i + 1][j + 1] + 1:
            if not out or out[-1] != "_":
                out.append("_")
            i += 1
            j += 1
        else:
            out.append(form[i])
            i += 1
    return " ".join(out)


def shuffle_within(keys, y, rng):
    y2 = y.copy()
    idx = collections.defaultdict(list)
    for i, k in enumerate(keys):
        idx[k].append(i)
    for v in idx.values():
        v = np.array(v)
        y2[v] = y[rng.permutation(v)]
    return y2


def run(name):
    forms = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(kn.one_char_per_segment)
    exp = {}
    for _, q in phon.groupby(forms.lexeme):
        stem = None
        for w in q.values:
            stem = list(w) if stem is None else lcs(stem, list(w))
        for fid, w in q.items():
            exp[fid] = template(list(w), stem)
    rng = np.random.default_rng(1)
    acc = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{QOUT}/{name}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty:
            continue
        d["pattern"] = d.pattern.astype(float).astype(int).astype(str)
        appl = d.applicable.map(lambda s: ":".join(sorted(str(int(float(x))) for x in s.split(":")))).values
        x = phon.reindex(d.form_x).values
        y = d.pattern.values
        l = forms.lexeme.reindex(d.form_x).values
        ke = np.array([exp[i] for i in d.form_x])
        fx = kn.folds_of(l)
        c, ce = kn.ending_scores(x, y, fx)
        acc["err"].append(1 - c.mean())
        acc["ce"].append(ce.mean())
        cnt = collections.Counter(ke)
        acc["share_exp_shared"].append(np.mean([cnt[k] > 1 for k in ke]))
        vals = collections.defaultdict(list)
        for _ in range(NREP):
            for tag, keys in [("exp", ke), ("app", appl)]:
                c, ce = kn.ending_scores(x, shuffle_within(keys, y, rng), fx)
                vals[f"err_null_{tag}"].append(1 - c.mean())
                vals[f"ce_null_{tag}"].append(ce.mean())
        for k, v in vals.items():
            acc[k].append(np.mean(v))
    r = dict(table=name, n_pairs=len(acc["err"]))
    r.update({k: float(np.mean(v)) for k, v in acc.items()})
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    return r


if __name__ == "__main__":
    names = NAMES or sorted(p.split("/")[-2] for p in glob.glob(f"{QOUT}/*/entropies.csv"))
    with Pool(NPROC) as pool:
        rows = pool.map(run, names, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
