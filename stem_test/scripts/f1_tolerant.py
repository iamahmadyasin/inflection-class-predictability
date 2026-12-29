"""EXPLORATORY variant written after F1 was seen: rules with up to 10% exceptions are merged too.
Follow-ups F1 (sound-rule variants merged) and F2 (whole-word linear SVM), families apart, stricter shuffle.
Usage: followups.py WORK_DIR OUT.csv F1|F2 NPROC [TABLES|all]"""
import os, sys
B0 = list(sys.argv); A = B0; HERE = os.path.dirname(os.path.abspath(__file__)); s = open(f"{HERE}/word_families.py").read(); sys.argv = ["x", A[1], A[2], "1", "1"]
exec(s[s.index("import collections"):s.index("def run(")]); A = B0; W, OUT, MODE, NPROC = A[1], A[2], A[3], int(A[4])
import random, unicodedata, warnings; warnings.filterwarnings("ignore")
VOW = set("aeiouyæøœəıɨɯɵʉ" "аеёиоуыэюяіїєөүәұѣ" "აეიოუ" "աեէըիոօւ" "αεηιουω")
def base(c): return unicodedata.normalize("NFD", c)[0]
def merge(y, last, vow, minn=5):
    n = collections.Counter(y); ctx = collections.defaultdict(lambda: (collections.Counter(), collections.Counter()))
    ok = lambda p, q: any(sum(min(k, ctx[q][j][a]) for a, k in ctx[p][j].items()) <= 0.10 * min(n[p], n[q]) for j in (0, 1))
    for p, a, b in zip(y, last, vow): ctx[p][0][a] += 1; ctx[p][1][b] += 1
    groups = []; lab = {}
    for p, k in sorted(n.items(), key=lambda z: (-z[1], z[0])):
        lab[p] = p
        if k < minn: continue
        for g in groups:
            if all(ok(p, q) for q in g): g.append(p); lab[p] = g[0]; break
        else: groups.append([p])
    return np.array([lab[p] for p in y])
def svm(X, y, fx):
    from sklearn.svm import LinearSVC
    e = np.zeros(len(y))
    for k in range(5):
        tr, te = fx != k, fx == k; ys = y[tr]
        p = np.array([ys[0]] * te.sum()) if len(set(ys)) == 1 else LinearSVC(C=0.5).fit(X[tr], ys).predict(X[te])
        e[te] = p != y[te]
    return e.mean()
def run(a):
    sub, name = a
    forms = pd.read_csv(f"{W}/pkgs{sub}/{name}/forms.csv", dtype=str).set_index("form_id"); phon = forms.phon_form.map(ocs); exp = {}; stem = {}
    for lex, q in phon.groupby(forms.lexeme):
        st = None
        for w in q.values: st = list(w) if st is None else lcs(st, list(w))
        stem[lex] = "".join(st)
        for fid, w in q.items(): exp[fid] = template(list(w), st)
    rng = np.random.default_rng(1); v = collections.defaultdict(list)
    fs = sorted(glob.glob(f"{W}/qumin{sub}/{name}/patterns/machine_readable/pat_*.csv"))
    if MODE == "F2":
        from sklearn.feature_extraction.text import CountVectorizer
        fs = random.Random(1).sample(fs, min(60, len(fs))); vw = CountVectorizer(analyzer="char", ngram_range=(1, 4), binary=True, lowercase=False)
    for f in fs:
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty: continue
        x, y, l = phon.reindex(d.form_x).values, d.pattern.values, forms.lexeme.reindex(d.form_x).values
        ke = np.array([exp[i] for i in d.form_x]); fx = folds_of([stem[z][-3:] for z in l])
        if len(set(fx)) < 5: continue
        if MODE == "F1":
            last = [stem[z][-1:] for z in l]; vow = [next((c for c in reversed(stem[z]) if base(c) in VOW), "") for z in l]
            y0 = y; y = merge(y, last, vow); v["pat_before"].append(len(set(y0))); v["pat_after"].append(len(set(y)))
            v["E_grp"].append(score(x, y, fx)[0].mean())
            for _ in range(20): v["N_exp_grp"].append(score(x, shuffle_within(ke, y, rng), fx)[0].mean())
        else:
            X = vw.fit_transform(["^" + w + "$" for w in x]); v["E_grp"].append(svm(X, y, fx))
            for _ in range(5): v["N_exp_grp"].append(svm(X, shuffle_within(ke, y, rng), fx))
    r = dict(table=name, **{k: float(np.mean(z)) for k, z in v.items()}); print({k: round(z, 3) if k != "table" else z for k, z in r.items()}, flush=True)
    return r
if __name__ == "__main__":
    ext = pd.read_csv("/mnt/project-files/brief_05/results/extended/extended_tables.csv"); keep = set(ext[~ext.unreliable].table)
    jobs = [("_added" if "_added" in p else "", p.split("/")[-2]) for p in sorted(glob.glob(f"{W}/qumin*/*/microclasses.txt"))]
    if len(A) > 5 and A[5] != "all": keep &= set(A[5].split(","))
    with Pool(NPROC) as pool: rows = pool.map(run, [j for j in jobs if j[1] in keep], chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
