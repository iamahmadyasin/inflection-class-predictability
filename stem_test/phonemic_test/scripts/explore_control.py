"""EXPLORATORY, written after the results were seen. The planned control (mark B on patterns shuffled within true exponents) came out
above zero in three sound tables, so part of B's gain is not the stem. Repeats that control with 10 shuffles, per word.
Usage: explore_control.py SCORE_PY WORK_DIR NAME OUT.npz"""
import sys
SP, W0, NAME0, OUT0 = sys.argv[1:5]; sys.argv = ["score.py", W0, NAME0, OUT0]; s = open(SP).read(); exec(s[:s.index('if __name__ ==')])
forms, phon, exp, stem = stems(NAME); lab = dict(zip(*pd.read_csv(f"{W}/pkgs/{NAME}/lexeme_map.csv", dtype=str, keep_default_na=False).values.T))
lexs = sorted(stem); at = {l: i for i, l in enumerate(lexs)}; S = np.zeros((2, len(lexs))); n = np.zeros(len(lexs)); rng = np.random.default_rng(3); cache = {}; miss = []
for f in sorted(glob.glob(f"{W}/qumin/{NAME}/patterns/machine_readable/pat_*.csv")):
    d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
    if d.empty: continue
    x, y, l = phon.reindex(d.form_x).values, d.pattern.values.astype(object), forms.lexeme.reindex(d.form_x).values
    ke = np.array([exp[i] for i in d.form_x]); fx = folds_of([stem[z][-3:] for z in l]); ck = tuple(d.form_x); i = np.array([at[z] for z in l])
    if len(set(fx)) < 5: continue
    if ck not in cache: cache[ck] = [[cut(w) for w in x] for cut in [cutter(ke[fx != k]) for k in range(5)]]
    keys = cache[ck]; miss.append(np.mean([keys[fx[j]][j] != ke[j] for j in range(len(x))]))
    r = np.mean([fair(x, shuffle_within(ke, y, rng), fx, keys) for _ in range(10)], axis=0); S[0, i] += r[0]; S[1, i] += r[1]; n[i] += 1
np.savez(OUT, lexeme=np.array([lab[l] for l in lexs]), BN10_x=S[0] / n, BN10_c=S[1] / n); print(NAME, S.sum(1) / n.sum(), "ending guessed wrong", round(float(np.mean(miss)), 3), flush=True)
