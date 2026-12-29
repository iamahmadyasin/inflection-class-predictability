"""Exploratory (29 Dec 2026), test T7 (word families kept in one fold, grouped by the last 3 stem segments). Ending classifier's held-out error against two stricter shuffles:
patterns exchanged only among words with (exp) the same exponent in the given cell, or (app) the same set of
applicable Qumin patterns. X = held-out error of a predictor that sees only that exponent.
Usage: stem_vs_ending.py WORK_DIR OUT.csv NREP NPROC [TABLES]"""
import collections, glob, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
A = list(sys.argv); W, OUT, NREP, NPROC = A[1], A[2], int(A[3]), int(A[4])
D = "/mnt/project-files/brief_05"
src = open(f"{D}/src/null_model.py").read(); ns = {}
exec("import numpy as np\n" + src[src.index("def lcs"):src.index("def entropies")], ns); lcs, template = ns["lcs"], ns["template"]
src = open("/home/user/fix/floor.py").read(); g = dict(collections=collections, re=re, np=np, pd=pd, random=__import__("random"), MAXLEN=6)
exec(src[src.index("def ocs"):src.index("def classes")], g); ocs, folds_of, score = g["ocs"], g["folds_of"], g["score"]

def key_error(k, y, fx):
    err = np.zeros(len(y))
    for f in range(5):
        tr = np.where(fx != f)[0]; c = collections.defaultdict(collections.Counter); gl = collections.Counter()
        for i in tr: c[k[i]][y[i]] += 1; gl[y[i]] += 1
        gt = gl.most_common(1)[0][0]; top = {a: v.most_common(1)[0][0] for a, v in c.items()}
        for i in np.where(fx == f)[0]: err[i] = top.get(k[i], gt) != y[i]
    return err.mean()

def shuffle_within(k, y, rng):
    y2 = y.copy(); idx = collections.defaultdict(list)
    for i, a in enumerate(k): idx[a].append(i)
    for v in idx.values():
        v = np.array(v); y2[v] = y[rng.permutation(v)]
    return y2

def run(a):
    sub, name = a
    forms = pd.read_csv(f"{W}/pkgs{sub}/{name}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(ocs); exp = {}; tail = {}
    for lex, q in phon.groupby(forms.lexeme):
        st = None
        for w in q.values: st = list(w) if st is None else lcs(st, list(w))
        tail[lex] = ''.join(st[-3:])
        for fid, w in q.items(): exp[fid] = template(list(w), st)
    rng = np.random.default_rng(1); v = collections.defaultdict(list)
    for pi, f in enumerate(sorted(glob.glob(f"{W}/qumin{sub}/{name}/patterns/machine_readable/pat_*.csv"))):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty: continue
        x, y, l = phon.reindex(d.form_x).values, d.pattern.values, forms.lexeme.reindex(d.form_x).values
        ke = np.array([exp[i] for i in d.form_x]); fx = folds_of([tail[z] for z in l])
        if len(set(fx)) < 5: continue
        v["E_grp"].append(score(x, y, fx)[0].mean()); v["biggest_family"].append(max(collections.Counter(tail[z] for z in l).values())/len(l))
        for _ in range(NREP):
            y2 = shuffle_within(ke, y, rng); v["N_exp_grp"].append(score(x, y2, fx)[0].mean())
    r = dict(table=name, **{k: float(np.mean(z)) for k, z in v.items()}); print({k: round(z, 3) if k != "table" else z for k, z in r.items()}, flush=True)
    return r

if __name__ == "__main__":
    ext = pd.read_csv(f"{D}/results/extended/extended_tables.csv"); keep = set(ext[~ext.unreliable].table)
    jobs = [("_added" if "_added" in p else "", p.split("/")[-2]) for p in sorted(glob.glob(f"{W}/qumin*/*/microclasses.txt"))]
    jobs = [j for j in jobs if j[1] in keep and (len(A) < 6 or j[1] in A[5].split(","))]
    with Pool(NPROC) as pool: rows = pool.map(run, jobs, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
