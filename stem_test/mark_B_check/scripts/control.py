"""Control for mark B on one fresh-word table: patterns shuffled among words with the same true exponent, 20 shuffles.
Three ending-only guessers, each with and without the stem, on the same folds (word families apart):
 B  the fresh-word test's: ending = longest exponent that fits, among those carried by two or more training words
 S  all fitting exponents together form the key (the longest one is the fallback); still blind to the word's other forms
 T  the word's true exponent is given to both sides (uses the word's other forms, equally on both sides)
Usage: control.py SCORE_PY WORK_DIR NAME OUT.npz"""
import sys
SP, W0, NAME0, OUT0 = sys.argv[1:5]; sys.argv = ["score.py", W0, NAME0, OUT0]; s = open(SP).read(); exec(s[:s.index('if __name__ ==')])
NREP = 20
def cutter_all(train_exps, minn=2):
    inv = []
    for e, n in collections.Counter(train_exps).items():
        if n < minn or "_" not in e.split(" "): continue
        t = e.split(" "); inv.append((sum(z != "_" for z in t), n, re.compile("".join(".+" if z == "_" else re.escape(z) for z in t) + r"\Z", re.S), e))
    inv.sort(key=lambda z: (-z[0], -z[1], z[3]))
    return lambda w: [e for _, _, r, e in inv if r.match(w)] or ["?"]
def groups(x, fx, keysets):
    """Training words behind each guess, without and with the stem. keysets[f][i] = list of keys, tried in order. Same rule as fair()."""
    G1, G2 = [], []
    for f in range(5):
        tr = np.where(fx != f)[0]; base = collections.defaultdict(list); sub = collections.defaultdict(list)
        for i in tr:
            for k in keysets[f][i]:
                base[k].append(i)
                for L in range(1, min(6, len(x[i])) + 1): sub[(k, x[i][-L:])].append(i)
        a, b = {}, {}
        for i in np.where(fx == f)[0]:
            k = next((k for k in keysets[f][i] if k in base), None); a.setdefault(k, []).append(i)
            z = next(((k, x[i][-L:]) for L in range(min(6, len(x[i])), 0, -1) if (k, x[i][-L:]) in sub), None) if k is not None else None
            b.setdefault((k, z), []).append(i)
        g = lambda k: np.array(tr if k is None else base[k])
        G1 += [(g(k), np.array(t)) for k, t in a.items()]; G2 += [(np.array(sub[z]) if z is not None else g(k), np.array(t)) for (k, z), t in b.items()]
    return G1, G2
if __name__ == "__main__":
    forms, phon, exp, stem = stems(NAME); lexs = sorted(stem); at = {l: i for i, l in enumerate(lexs)}; n = np.zeros(len(lexs)); S = collections.defaultdict(lambda: np.zeros(len(lexs)))
    rng = np.random.default_rng(1); cache = {}; checked = 0; wrong = []
    for f in sorted(glob.glob(f"{W}/qumin/{NAME}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty: continue
        x, y, l = phon.reindex(d.form_x).values, d.pattern.values.astype(object), forms.lexeme.reindex(d.form_x).values
        ke = np.array([exp[i] for i in d.form_x]); fx = folds_of([stem[z][-3:] for z in l]); ck = tuple(d.form_x); i = np.array([at[z] for z in l])
        if len(set(fx)) < 5: continue
        if ck not in cache:
            al = [[c(w) for w in x] for c in [cutter_all(ke[fx != k]) for k in range(5)]]
            cache[ck] = dict(B=groups(x, fx, [[[a[0]] for a in q] for q in al]), S=groups(x, fx, [[["|".join(a), a[0]] if len(a) > 1 else [a[0]] for a in q] for q in al]), T=groups(x, fx, [[[k] for k in ke]] * 5))
            wrong.append(np.mean([al[fx[j]][j][0] != ke[j] for j in range(len(x))]))
            if checked < 3:   # the grouped form must equal the fresh-word test's own function
                e = fair(x, y, fx, [[a[0] for a in q] for q in al]); assert np.array_equal(e[0], score(cache[ck]["B"][0], y)) and np.array_equal(e[1], score(cache[ck]["B"][1], y)); checked += 1
        ys = [shuffle_within(ke, y, rng) for _ in range(NREP)]; n[i] += 1
        for g, (g1, g2) in cache[ck].items():
            S[g + "_x"][i] += score(g1, y); S[g + "_c"][i] += score(g2, y); S[g + "_sx"][i] += np.mean([score(g1, q) for q in ys], axis=0); S[g + "_sc"][i] += np.mean([score(g2, q) for q in ys], axis=0)
    np.savez(OUT, tail=np.array([stem[l][-3:] for l in lexs]), n=n, wrong=np.mean(wrong), **S)
    print(NAME, len(lexs), {k: round(float(v.sum() / n.sum()), 4) for k, v in S.items()}, "other ending than the true one", round(float(np.mean(wrong)), 3), flush=True)
