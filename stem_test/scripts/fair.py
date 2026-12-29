"""Ending-only guesser whose endings are cut without the test word's other forms.
Key of a form in the given cell = the longest exponent (template with the stem as a gap) that fits it,
among exponents carried by >=2 TRAINING words in that cell. Training words are keyed by the same rule.
Usage: fair.py WORK_DIR OUT.csv NPROC [TABLES|all] [subdirs, default ',_added']"""
import collections, glob, re, sys, os
from multiprocessing import Pool
import numpy as np, pandas as pd
A = list(sys.argv); W, OUT, NPROC = A[1], A[2], int(A[3]); HERE = os.path.dirname(os.path.abspath(__file__))
s = open(f"{HERE}/word_families.py").read(); A0 = sys.argv; sys.argv = ["x", W, OUT, "1", "1"]
exec(s[s.index("import collections"):s.index("def key_error")]); sys.argv = A0; A = list(A0)
W, OUT, NPROC = A[1], A[2], int(A[3])

def cutter(train_exps, minn=2):
    c = collections.Counter(train_exps); inv = []
    for e, n in c.items():
        if n < minn or "_" not in e.split(" "): continue
        t = e.split(" "); inv.append((sum(z != "_" for z in t), n, re.compile("".join(".+" if z == "_" else re.escape(z) for z in t) + r"\Z", re.S), e))
    inv.sort(key=lambda z: (-z[0], -z[1], z[3]))
    def cut(w):
        for _, _, r, e in inv:
            if r.match(w): return e
        return "?"
    return cut

def fair(x, y, fx, keys):
    """errors of the ending-only guesser and of the same guesser with the stem added"""
    e1 = np.zeros(len(y)); e2 = np.zeros(len(y))
    for f in range(5):
        k = keys[f]; tr = np.where(fx != f)[0]; c = collections.defaultdict(collections.Counter); g = collections.Counter(); sub = collections.defaultdict(collections.Counter)
        for i in tr:
            c[k[i]][y[i]] += 1; g[y[i]] += 1
            for L in range(1, min(6, len(x[i])) + 1): sub[(k[i], x[i][-L:])][y[i]] += 1
        gt = g.most_common(1)[0][0]
        for i in np.where(fx == f)[0]:
            b = c[k[i]].most_common(1)[0][0] if k[i] in c else gt
            e1[i] = b != y[i]; p = b
            for L in range(min(6, len(x[i])), 0, -1):
                if (k[i], x[i][-L:]) in sub: p = sub[(k[i], x[i][-L:])].most_common(1)[0][0]; break
            e2[i] = p != y[i]
    return e1.mean(), e2.mean()

def run(a):
    sub, name = a
    forms = pd.read_csv(f"{W}/pkgs{sub}/{name}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(ocs); exp = {}; tail = {}
    for lex, q in phon.groupby(forms.lexeme):
        st = None
        for w in q.values: st = list(w) if st is None else lcs(st, list(w))
        tail[lex] = "".join(st[-3:])
        for fid, w in q.items(): exp[fid] = template(list(w), st)
    v = collections.defaultdict(list); cache = {}
    for f in sorted(glob.glob(f"{W}/qumin{sub}/{name}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty: continue
        x, y, l = phon.reindex(d.form_x).values, d.pattern.values, forms.lexeme.reindex(d.form_x).values
        ke = np.array([exp[i] for i in d.form_x])
        for tag, fx in [("std", folds_of(l)), ("fam", folds_of([tail[z] for z in l]))]:
            if len(set(fx)) < 5: continue
            ck = (tag, tuple(d.form_x))
            if ck not in cache:
                cache[ck] = []
                for k in range(5):
                    cut = cutter(ke[fx != k]); cache[ck].append([cut(w) for w in x])
            a1, a2 = fair(x, y, fx, cache[ck])
            v[f"E_{tag}"].append(score(x, y, fx)[0].mean()); v[f"XF_{tag}"].append(a1); v[f"C_{tag}"].append(a2)
    r = dict(table=name, **{k: float(np.mean(z)) for k, z in v.items()}); print({k: round(z, 3) if k != "table" else z for k, z in r.items()}, flush=True)
    return r

if __name__ == "__main__":
    ext = pd.read_csv("/mnt/project-files/brief_05/results/extended/extended_tables.csv"); keep = set(ext[~ext.unreliable].table)
    jobs = [("_added" if "_added" in p else "", p.split("/")[-2]) for p in sorted(glob.glob(f"{W}/qumin*/*/microclasses.txt"))]
    if len(A) > 4 and A[4] != "all": keep &= set(A[4].split(","))
    jobs = [j for j in jobs if j[1] in keep]
    with Pool(NPROC) as pool: rows = pool.map(run, jobs, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
