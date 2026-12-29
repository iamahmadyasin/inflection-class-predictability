"""Exploratory (29 Dec 2026). Splits held-out error of the paper's ending classifier into
 (F) words whose pattern for a cell pair never occurs in the training words, and the rest,
on real tables and on matched-class shuffles (each word takes another word's whole pattern
vector). Also by size of the word's class, and at training sizes 100/200/400.
Usage: floor.py WORK_DIR OUT.csv NREP NPROC  (WORK_DIR has pkgs, qumin, pkgs_added, qumin_added)"""
import collections, glob, os, random, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
W, OUT, NREP, NPROC = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
MAXLEN = 6

def ocs(s):
    return "".join(chr(19968+int(t[1:4])) if re.fullmatch(r"Q\d{3}q", t) else chr(int(t[1:-1])) if re.fullmatch(r"X\d+x", t) else t for t in s.split(" "))

def folds_of(lex, folds=5, seed=1):
    u = sorted(set(lex)); random.Random(seed).shuffle(u)
    f = {l: i % folds for i, l in enumerate(u)}
    return np.array([f[l] for l in lex])

def score(x, y, fx, ntrain=None, seed=0):
    """per item: wrong (0/1), unseen (pattern absent from training)"""
    wrong = np.zeros(len(y)); unseen = np.zeros(len(y))
    rr = np.random.default_rng(seed)
    for k in range(5):
        te = np.where(fx == k)[0]; tr = np.where(fx != k)[0]
        if ntrain and ntrain < len(tr): tr = np.sort(rr.choice(tr, ntrain, replace=False))
        idx = collections.defaultdict(collections.Counter); g = collections.Counter()
        for i in tr:
            w, l = x[i], y[i]; g[l] += 1
            for L in range(1, min(MAXLEN, len(w))+1): idx[w[-L:]][l] += 1
        top = {}
        gtop = g.most_common(1)[0][0]
        for i in te:
            w = x[i]; p = gtop
            for L in range(min(MAXLEN, len(w)), 0, -1):
                s = w[-L:]
                if s in idx:
                    if s not in top: top[s] = idx[s].most_common(1)[0][0]
                    p = top[s]; break
            wrong[i] = p != y[i]; unseen[i] = y[i] not in g
    return wrong, unseen

def classes(path):
    """lexeme -> class id, from Qumin's microclasses.txt"""
    c, cur = {}, None
    for ln in open(path).read().splitlines():
        if not ln.strip(): continue
        if not ln.startswith("\t"): cur = ln.split(" ")[0]
        else:
            for l in ln.strip().split(","):
                if l.strip(): c[l.strip()] = cur
    return c

def run(a):
    sub, name = a
    P, Q = (f"{W}/pkgs{sub}/{name}", f"{W}/qumin{sub}/{name}")
    forms = pd.read_csv(f"{P}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(ocs)
    cl = classes(f"{Q}/microclasses.txt"); size = collections.Counter(cl.values())
    pairs = []
    for f in sorted(glob.glob(f"{Q}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty: continue
        pairs.append((phon.reindex(d.form_x).values, d.pattern.values, forms.lexeme.reindex(d.form_x).values))
    lexemes = sorted(set(forms.lexeme))
    BINS = [("c1", 1, 1), ("c2_4", 2, 4), ("c5p", 5, 10**9), ("c2p", 2, 10**9), ("c10p", 10, 10**9)]
    def table_pass(perm=None, ntrain=None):
        v = collections.defaultdict(list)
        for pi, (x, y, l) in enumerate(pairs):
            if perm is None: xx, yy, ll, own = x, y, l, l
            else:
                lab = dict(zip(l, y)); keep = np.array([perm[b] in lab for b in l])
                xx, ll = x[keep], l[keep]; own = np.array([perm[b] for b in ll]); yy = np.array([lab[o] for o in own])
            wr, un = score(xx, yy, folds_of(ll), ntrain, pi)
            v["E"].append(wr.mean()); v["F"].append(un.mean())
            if ntrain is None:
                s = np.array([size.get(cl.get(o), np.nan) for o in own], float)
                for lab_, lo, hi in BINS:
                    m = (s >= lo) & (s <= hi)
                    v[f"n_{lab_}"].append(m.mean())
                    if m.any(): v[f"E_{lab_}"].append(wr[m].mean()); v[f"F_{lab_}"].append(un[m].mean())
        return {k: float(np.mean(z)) for k, z in v.items()}
    r = dict(table=name, n_pairs=len(pairs), n_lex=len(cl), K=len(size), n_single=sum(s == 1 for s in size.values()))
    r.update(table_pass())
    for m in (): r.update({f"{k}_tr{m}": z for k, z in table_pass(ntrain=m).items()})
    rng = np.random.default_rng(1); null = collections.defaultdict(list)
    for rep in range(NREP):
        perm = dict(zip(lexemes, rng.permutation(lexemes)))
        for k, z in table_pass(perm).items(): null[k].append(z)
        if rep < 5:
            for m in ():
                for k, z in table_pass(perm, m).items(): null[f"{k}_tr{m}"].append(z)
    r.update({f"{k}_null": float(np.mean(z)) for k, z in null.items()})
    print(name, round(r["E"], 3), round(r["E_null"], 3), round(r["F"], 3), flush=True)
    return r

if __name__ == "__main__":
    ext = pd.read_csv("/mnt/project-files/brief_05/results/extended/extended_tables.csv")
    keep = set(ext[~ext.unreliable].table)
    jobs = [("_added" if "_added" in p else "", p.split("/")[-2]) for p in sorted(glob.glob(f"{W}/qumin*/*/microclasses.txt"))]
    jobs = [j for j in jobs if j[1] in keep]
    if len(sys.argv) > 5: jobs = [j for j in jobs if j[1] in sys.argv[5].split(",")]
    print(len(jobs), "tables")
    with Pool(NPROC) as pool: rows = pool.map(run, jobs, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
