"""Per-word errors for one Qumin output. Functions ocs, folds_of, score, cutter, fair, merge, svm, shuffle_within, lcs and
template do what the fresh-word test's scripts did; here errors are kept per word so that intervals can be computed.
Usage: score.py WORK_DIR NAME OUT.npz [snd|own]   'snd' = spelling table scored in the folds of its sound twin
Arrays (mean over cell pairs, per word): A_e A_n (ending classifier: real, stricter shuffle), B_x B_c (fair ending-only guesser,
with stem added), BN_x BN_c (the same on one shuffled table, a control), F1_e F1_n, F1T_e F1T_n (sound-rule variants merged, strict and
with 10% exceptions), F2_e F2_n (linear SVM on letter/phoneme sequences, 60 cell pairs, 5 shuffles)."""
import collections, glob, os, random, re, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); W, NAME, OUT = sys.argv[1:4]; MODE = sys.argv[4] if len(sys.argv) > 4 else "own"; MAXLEN = 6

def ocs(s): return "".join(chr(19968 + int(t[1:4])) if re.fullmatch(r"Q\d{3}q", t) else chr(int(t[1:-1])) if re.fullmatch(r"X\d+x", t) else t for t in s.split(" "))
def lcs(a, b):
    n, m = len(a), len(b); L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1): L[i][j] = L[i+1][j+1] + 1 if a[i] == b[j] else max(L[i+1][j], L[i][j+1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]: out.append(a[i]); i += 1; j += 1
        elif L[i+1][j] >= L[i][j+1]: i += 1
        else: j += 1
    return out
def template(form, stem):
    n, m = len(form), len(stem); L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1): L[i][j] = L[i+1][j+1] + 1 if form[i] == stem[j] else max(L[i+1][j], L[i][j+1])
    out, i, j = [], 0, 0
    while i < n:
        if j < m and form[i] == stem[j] and L[i][j] == L[i+1][j+1] + 1:
            if not out or out[-1] != "_": out.append("_")
            i += 1; j += 1
        else: out.append(form[i]); i += 1
    return " ".join(out)
def folds_of(k, folds=5, seed=1):
    u = sorted(set(k)); random.Random(seed).shuffle(u); f = {l: i % folds for i, l in enumerate(u)}; return np.array([f[l] for l in k])
def plan(x, fx):
    """For each fold and test word: the training words that share its longest known ending (does not depend on the patterns)."""
    G = []
    for k in range(5):
        tr = np.where(fx != k)[0]; idx = collections.defaultdict(list); g = {}
        for i in tr:
            for L in range(1, min(MAXLEN, len(x[i])) + 1): idx[x[i][-L:]].append(i)
        for i in np.where(fx == k)[0]:
            s = next((x[i][-L:] for L in range(min(MAXLEN, len(x[i])), 0, -1) if x[i][-L:] in idx), None); g.setdefault(s, []).append(i)
        G += [(np.array(tr if s is None else idx[s]), np.array(t)) for s, t in g.items()]
    return G
def score(G, y):
    """The paper's ending classifier: majority pattern among those words (ties: first met), wrong = 1"""
    wrong = np.zeros(len(y))
    for tr, te in G: wrong[te] = y[te] != collections.Counter(y[tr].tolist()).most_common(1)[0][0]
    return wrong
def shuffle_within(k, y, rng):
    y2 = y.copy(); idx = collections.defaultdict(list)
    for i, a in enumerate(k): idx[a].append(i)
    for v in idx.values(): v = np.array(v); y2[v] = y[rng.permutation(v)]
    return y2
def cutter(train_exps, minn=2):
    inv = []
    for e, n in collections.Counter(train_exps).items():
        if n < minn or "_" not in e.split(" "): continue
        t = e.split(" "); inv.append((sum(z != "_" for z in t), n, re.compile("".join(".+" if z == "_" else re.escape(z) for z in t) + r"\Z", re.S), e))
    inv.sort(key=lambda z: (-z[0], -z[1], z[3]))
    return lambda w: next((e for _, _, r, e in inv if r.match(w)), "?")
def fair(x, y, fx, keys):
    e1 = np.zeros(len(y)); e2 = np.zeros(len(y))
    for f in range(5):
        k = keys[f]; c = collections.defaultdict(collections.Counter); g = collections.Counter(); sub = collections.defaultdict(collections.Counter)
        for i in np.where(fx != f)[0]:
            c[k[i]][y[i]] += 1; g[y[i]] += 1
            for L in range(1, min(6, len(x[i])) + 1): sub[(k[i], x[i][-L:])][y[i]] += 1
        gt = g.most_common(1)[0][0]
        for i in np.where(fx == f)[0]:
            b = c[k[i]].most_common(1)[0][0] if k[i] in c else gt; e1[i] = b != y[i]; p = b
            for L in range(min(6, len(x[i])), 0, -1):
                if (k[i], x[i][-L:]) in sub: p = sub[(k[i], x[i][-L:])].most_common(1)[0][0]; break
            e2[i] = p != y[i]
    return e1, e2
def merge(y, last, vow, tol, minn=5):
    n = collections.Counter(y); ctx = collections.defaultdict(lambda: (collections.Counter(), collections.Counter()))
    for p, a, b in zip(y, last, vow): ctx[p][0][a] += 1; ctx[p][1][b] += 1
    ok = lambda p, q: any(sum(min(k, ctx[q][j][a]) for a, k in ctx[p][j].items()) <= tol * min(n[p], n[q]) for j in (0, 1))
    groups, lab = [], {}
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
        p = np.array([ys[0]] * te.sum()) if len(set(ys)) == 1 else LinearSVC(C=0.5, random_state=0).fit(X[tr], ys).predict(X[te])
        e[te] = p != y[te]
    return e
def stems(name):
    forms = pd.read_csv(f"{W}/pkgs/{name}/forms.csv", dtype=str).set_index("form_id"); phon = forms.phon_form.map(ocs); exp, stem = {}, {}
    for lex, q in phon.groupby(forms.lexeme):
        st = None
        for w in q.values: st = list(w) if st is None else lcs(st, list(w))
        stem[lex] = "".join(st)
        for fid, w in q.items(): exp[fid] = template(list(w), st)
    return forms, phon, exp, stem

if __name__ == "__main__":
    forms, phon, exp, stem = stems(NAME); lm = f"{W}/pkgs/{NAME}/lexeme_map.csv"
    label = dict(zip(*pd.read_csv(lm, dtype=str, keep_default_na=False).values.T)) if os.path.exists(lm) else {l: l for l in stem}
    tail = {l: s[-3:] for l, s in stem.items()}
    if MODE == "snd":
        tw = NAME.replace("spl_", "snd_"); _, _, _, st2 = stems(tw); l2 = dict(zip(*pd.read_csv(f"{W}/pkgs/{tw}/lexeme_map.csv", dtype=str, keep_default_na=False).values.T))
        bylab = {l2[l]: s[-3:] for l, s in st2.items()}; keep = {l for l in stem if label[l] in bylab}; tail = {l: bylab[label[l]] for l in keep}
    sm = pd.read_csv(f"{W}/pkgs/{NAME}/segment_map.csv", dtype=str, keep_default_na=False) if os.path.exists(f"{W}/pkgs/{NAME}/segment_map.csv") else None
    V = set(open(f"{W}/vowels/{NAME.split('_')[0]}_{NAME.split('_')[1]}.txt").read().split()) if sm is not None else set("aeiouyàâéèêëîïôöùûüœæ")
    VOW = {ocs(q) for q, ipa in zip(sm.sound_id, sm.ipa) if ipa in V} if sm is not None else V
    lexs = sorted(stem); at = {l: i for i, l in enumerate(lexs)}; S = collections.defaultdict(lambda: np.zeros(len(lexs))); N = collections.defaultdict(lambda: np.zeros(len(lexs)))
    def add(k, l, e): i = np.array([at[z] for z in l]); np.add.at(S[k], i, e); np.add.at(N[k], i, 1)
    fs = sorted(glob.glob(f"{W}/qumin/{NAME}/patterns/machine_readable/pat_*.csv")); f2 = set(random.Random(1).sample(fs, min(60, len(fs)))) if MODE == "own" else set()
    rng = np.random.default_rng(1); r2 = np.random.default_rng(2); cache = {}; info = collections.defaultdict(list)
    from sklearn.feature_extraction.text import CountVectorizer
    vw = CountVectorizer(analyzer="char", ngram_range=(1, 4), binary=True, lowercase=False)
    for f in fs:
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"]); d = d[forms.lexeme.reindex(d.form_x).isin(set(tail)).values]
        if d.empty: continue
        x, y, l = phon.reindex(d.form_x).values, d.pattern.values.astype(object), forms.lexeme.reindex(d.form_x).values
        ke = np.array([exp[i] for i in d.form_x]); fx = folds_of([tail[z] for z in l])
        if len(set(fx)) < 5: continue
        sizes = collections.Counter(ke); info["swappable"].append(np.mean([sizes[k] > 1 for k in ke])); info["patterns"].append(len(set(y)))
        G = plan(x, fx)
        def pair(y, tag, reps=20):
            add(tag + "_e", l, score(G, y)); add(tag + "_n", l, np.mean([score(G, shuffle_within(ke, y, rng)) for _ in range(reps)], axis=0))
        pair(y, "A")
        ck = tuple(d.form_x)
        if ck not in cache: cache[ck] = [[cut(w) for w in x] for cut in [cutter(ke[fx != k]) for k in range(5)]]
        for t, yy in (("B", y), ("BN", shuffle_within(ke, y, r2))):
            a, b = fair(x, yy, fx, cache[ck]); add(t + "_x", l, a); add(t + "_c", l, b)
        if MODE == "own":
            last = [stem[z][-1:] for z in l]; vow = [next((c for c in reversed(stem[z]) if c in VOW), "") for z in l]
            for tag, tol in (("F1", 0.0), ("F1T", 0.10)):
                ym = merge(y, last, vow, tol); info["patterns_" + tag].append(len(set(ym))); pair(ym, tag)
        if f in f2:
            X = vw.fit_transform(["^" + w + "$" for w in x]); add("F2_e", l, svm(X, y, fx)); add("F2_n", l, np.mean([svm(X, shuffle_within(ke, y, r2), fx) for _ in range(5)], axis=0))
    R = {k: S[k] / np.where(N[k] > 0, N[k], np.nan) for k in S}
    np.savez(OUT, lexeme=np.array([label[l] for l in lexs]), tail=np.array([tail.get(l, "") for l in lexs]), pairs=N["A_e"], info=np.array([f"{k}={np.mean(v):.3f}" for k, v in info.items()]), **R)
    print(NAME, MODE, len(lexs), len(fs), {k: round(float(np.nanmean(v)), 4) for k, v in R.items()}, {k: round(float(np.mean(v)), 3) for k, v in info.items()}, flush=True)
