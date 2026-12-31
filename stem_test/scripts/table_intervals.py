"""POST-HOC, written after the planned test was scored: per-table 95% intervals for the two cuts of the stem test.
Repeats, word by word, what word_families.py (mark A: ending classifier against the shuffle within the same
exponent, 20 shuffles, same seed and order) and fair.py (mark B: guesser that sees only the ending, with and
without the stem, folds keeping word families apart) computed, and resamples word families (words sharing their
last three stem segments) 2,000 times within each table.
Usage: table_intervals.py STEM_SCRIPTS_DIR NULL_MODEL_PY WORK_DIR OUT.csv NPROC
WORK_DIR holds pkgs*/NAME (Paralex packages of the unused words) and q*/NAME (Qumin outputs)."""
import collections, glob, os, random, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
SD, NM, W, OUT, NPROC = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
NREP, B = 20, 2000
src = open(NM).read(); ns = {}
exec("import numpy as np\n" + src[src.index("def lcs"):src.index("def entropies")], ns); lcs, template = ns["lcs"], ns["template"]
src = open(f"{SD}/floor.py").read(); g = dict(collections=collections, re=re, np=np, pd=pd, random=random, MAXLEN=6)
exec(src[src.index("def ocs"):src.index("def classes")], g); ocs, folds_of, score = g["ocs"], g["folds_of"], g["score"]
src = open(f"{SD}/word_families.py").read(); g2 = dict(collections=collections, np=np)
exec(src[src.index("def shuffle_within"):src.index("def run")], g2); shuffle_within = g2["shuffle_within"]
src = open(f"{SD}/fair.py").read(); g3 = dict(collections=collections, re=re, np=np)
exec(src[src.index("def cutter"):src.index("def run")], g3); cutter = g3["cutter"]
def fair_words(x, y, fx, keys):
    """fair() of fair.py, returning per-word errors instead of their means"""
    e1 = np.zeros(len(y)); e2 = np.zeros(len(y))
    for f in range(5):
        k = keys[f]; tr = np.where(fx != f)[0]; c = collections.defaultdict(collections.Counter); gg = collections.Counter(); sub = collections.defaultdict(collections.Counter)
        for i in tr:
            c[k[i]][y[i]] += 1; gg[y[i]] += 1
            for L in range(1, min(6, len(x[i])) + 1): sub[(k[i], x[i][-L:])][y[i]] += 1
        gt = gg.most_common(1)[0][0]
        for i in np.where(fx == f)[0]:
            b = c[k[i]].most_common(1)[0][0] if k[i] in c else gt
            e1[i] = b != y[i]; p = b
            for L in range(min(6, len(x[i])), 0, -1):
                if (k[i], x[i][-L:]) in sub: p = sub[(k[i], x[i][-L:])].most_common(1)[0][0]; break
            e2[i] = p != y[i]
    return e1, e2

def run(pq):
    pk, qd = pq; name = os.path.basename(pk)
    forms = pd.read_csv(f"{pk}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(ocs); exp = {}; tail = {}
    for lex, q in phon.groupby(forms.lexeme):
        st = None
        for w in q.values: st = list(w) if st is None else lcs(st, list(w))
        tail[lex] = "".join(st[-3:])
        for fid, w in q.items(): exp[fid] = template(list(w), st)
    lexs = sorted(tail); at = {l: i for i, l in enumerate(lexs)}
    S = collections.defaultdict(lambda: np.zeros(len(lexs))); N = np.zeros(len(lexs))
    pm = collections.defaultdict(list); rng = np.random.default_rng(1); cache = {}
    for f in sorted(glob.glob(f"{qd}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty: continue
        x, y, l = phon.reindex(d.form_x).values, d.pattern.values, forms.lexeme.reindex(d.form_x).values
        ke = np.array([exp[i] for i in d.form_x]); fx = folds_of([tail[z] for z in l])
        if len(set(fx)) < 5: continue
        i = np.array([at[z] for z in l]); e = score(x, y, fx)[0]
        n = np.mean([score(x, shuffle_within(ke, y, rng), fx)[0] for _ in range(NREP)], axis=0)
        ck = tuple(d.form_x)
        if ck not in cache: cache[ck] = [[cutter(ke[fx != k])(w) for w in x] for k in range(5)]
        a1, a2 = fair_words(x, y, fx, cache[ck])
        for k, v in (("E", e), ("N", n), ("X", a1), ("C", a2)): np.add.at(S[k], i, v); pm[k].append(v.mean())
        np.add.at(N, i, 1)
    keep = N > 0; fam = pd.factorize(np.array([tail[l] for l in lexs])[keep])[0]; m = fam.max() + 1
    Wt = np.random.default_rng(1).multinomial(m, np.ones(m) / m, size=B)
    sm = {k: np.bincount(fam, weights=(S[k] / np.where(N > 0, N, 1))[keep], minlength=m) for k in "ENXC"}
    r = dict(table=name, words=int(keep.sum()), families=int(m), **{f"{k}_pairmean": float(np.mean(pm[k])) for k in "ENXC"})
    with np.errstate(all="ignore"):
        for lab, a, b in (("A", "E", "N"), ("B", "C", "X")):
            r[f"{lab}_cut_pooled"] = 1 - sm[a].sum() / sm[b].sum()
            bs = 1 - (Wt @ sm[a]) / (Wt @ sm[b])
            r[f"{lab}_lo"], r[f"{lab}_hi"] = (np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(r[f"{lab}_cut_pooled"]) else (np.nan, np.nan))
    print(name, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
    return r

if __name__ == "__main__":
    jobs = sorted(((p.rstrip("/"), f"{W}/q{os.path.basename(os.path.dirname(p.rstrip('/')))[-1]}/{os.path.basename(p.rstrip('/'))}") for p in glob.glob(f"{W}/pkgs?/*/")), key=lambda z: os.path.basename(z[0]))
    if len(sys.argv) > 6: jobs = [j for j in jobs if os.path.basename(j[0]) in sys.argv[6].split(",")]
    jobs = [j for j in jobs if os.path.exists(f"{j[1]}/entropies.csv")]
    with Pool(NPROC) as pool: rows = pool.map(run, jobs, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
