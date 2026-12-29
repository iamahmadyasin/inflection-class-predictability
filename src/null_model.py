# Title: Matched-class null model for entropy
# Description: Reduces each lexeme's forms to exponents, computes the entropy of one
#   exponent given another, and compares it with 1,000 systems in which each cell's
#   exponents are shuffled across the classes.
# Inputs: PKG_DIR, OUT.csv, number of shuffles (default 1000)
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas
# Author: Ahmad Yasin
# License: MIT

import collections
import glob
import sys

import numpy as np
import pandas as pd

PKG, OUT = sys.argv[1:3]
NPERM = int(sys.argv[3]) if len(sys.argv) > 3 else 1000


def lcs(a, b):
    n, m = (len(a), len(b))
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])
    out, i, j = ([], 0, 0)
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
    n, m = (len(form), len(stem))
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if form[i] == stem[j] else max(L[i + 1][j], L[i][j + 1])
    out, i, j = ([], 0, 0)
    while i < n:
        if j < m and form[i] == stem[j] and (L[i][j] == L[i + 1][j + 1] + 1):
            if not out or out[-1] != "_":
                out.append("_")
            i += 1
            j += 1
        else:
            out.append(form[i])
            i += 1
    return " ".join(out)


def entropies(codes, w, P_rows=None):
    P, K = codes.shape
    key = (
        codes.astype(np.int64) + np.arange(P, dtype=np.int64)[:, None] * (codes.max() + 1)
    ).ravel()
    ww = np.broadcast_to(w, (P, K)).ravel()
    order = np.argsort(key, kind="stable")
    ks, wsrt = (key[order], ww[order])
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    gw = np.add.reduceat(wsrt, starts)
    row = ks[starts] // (codes.max() + 1)
    p = gw / w.sum()
    return np.bincount(row, weights=-p * np.log2(p), minlength=P)


def cond_H(ea, eb, nb, w):
    return entropies(ea * nb + eb, w) - entropies(ea, w)


rows = []
rng = np.random.default_rng(1)
for d in sorted(glob.glob(f"{PKG}/*/forms.csv")):
    name = d.split("/")[-2]
    f = pd.read_csv(d, dtype=str)
    cells = sorted(f.cell.unique())
    by_lex = collections.defaultdict(dict)
    for lx, c, ph in zip(f.lexeme, f.cell, f.phon_form):
        by_lex[lx].setdefault(c, ph.split(" "))
    vecs = []
    for lx, fm in by_lex.items():
        present = [fm[c] for c in cells if c in fm]
        stem = present[0]
        for x in present[1:]:
            stem = lcs(stem, x)
        vecs.append(tuple((template(fm[c], stem) if c in fm else "<none>" for c in cells)))
    cnt = collections.Counter(vecs)
    classes = list(cnt)
    K, C = (len(classes), len(cells))
    wlex = np.array([cnt[k] for k in classes], dtype=float)
    cols = []
    for ci in range(C):
        labs = {}
        cols.append(np.array([labs.setdefault(k[ci], len(labs)) for k in classes]))
    nexp = [int(c.max()) + 1 for c in cols]
    r = dict(
        table=name, n_lexemes=len(vecs), n_cells=C, K_exp=K, mean_exponents_per_cell=np.mean(nexp)
    )
    for tag, w in [("w", wlex), ("u", np.ones(K))]:
        obs = np.mean(
            [
                cond_H(cols[a][None, :], cols[b][None, :], nexp[b], w)[0]
                for a in range(C)
                for b in range(C)
                if a != b
            ]
        )
        null = np.zeros(NPERM)
        for start in range(0, NPERM, 250):
            P = min(250, NPERM - start)
            perm = [np.argsort(rng.random((P, K)), axis=1) for _ in range(C)]
            sh = [cols[c][perm[c]] for c in range(C)]
            acc = np.zeros(P)
            for a in range(C):
                for b in range(C):
                    if a != b:
                        acc += cond_H(sh[a], sh[b], nexp[b], w)
            null[start : start + P] = acc / (C * (C - 1))
        r.update(
            {
                f"I_exp_{tag}": obs,
                f"null_mean_{tag}": null.mean(),
                f"null_sd_{tag}": null.std(),
                f"null_p05_{tag}": np.percentile(null, 5),
                f"pct_{tag}": (null <= obs).mean(),
                f"ratio_{tag}": obs / null.mean() if null.mean() > 0 else np.nan,
                f"excess_{tag}": obs - null.mean(),
                f"z_{tag}": (obs - null.mean()) / null.std() if null.std() > 0 else np.nan,
            }
        )
    perm = [np.argsort(rng.random((100, K)), axis=1) for _ in range(C)]
    sh = np.stack([cols[c][perm[c]] for c in range(C)], axis=2)
    r["null_K_mean"] = np.mean([len({tuple(x) for x in sh[p]}) for p in range(100)])
    rows.append(r)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
