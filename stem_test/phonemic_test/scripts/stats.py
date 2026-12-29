"""Marks of PLAN.md. Pools the disjoint samples of a table: cut = 1 - sum(error with stem) / sum(comparison error) over words.
Intervals: 2,000 bootstrap draws of word families (last three stem segments), shared across the samples.
Usage: stats.py SCORES_DIR OUT_DIR"""
import glob, os, sys
import numpy as np, pandas as pd
D, OUT = sys.argv[1:3]; T = ["fra_V", "est_N", "est_V", "por_V"]; pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def load(kind, t, mode):
    out = []
    for f in sorted(glob.glob(f"{D}/{kind}_{t}_*.{mode}.npz")):
        z = np.load(f); d = pd.DataFrame({k: z[k] for k in z.files if k not in ("info",) and len(z[k]) == len(z["lexeme"])}); d["sample"] = f.split("_")[-1].split(".")[0]; out.append(d)
    return pd.concat(out, ignore_index=True) if out else None
def fam(d, col="tail"):
    c = pd.factorize(d[col])[0]; return c, c.max() + 1
def sums(v, c, n): return np.bincount(c, weights=np.nan_to_num(v), minlength=n)
def boot(n, B=2000, seed=1):
    r = np.random.default_rng(seed); return r.multinomial(n, np.ones(n) / n, size=B)
def cut(d, a, b, W=None, c=None, n=None):
    ok = d[a].notna() & d[b].notna(); q = d[ok]; est = 1 - q[a].sum() / q[b].sum()
    if W is None: return est
    return est, 1 - (W @ sums(q[a].values, c[ok.values], n)) / (W @ sums(q[b].values, c[ok.values], n))
TESTS = [("A", "A_e", "A_n"), ("B", "B_c", "B_x"), ("control: B on shuffled patterns", "BN_c", "BN_x"), ("F1", "F1_e", "F1_n"), ("F1 tolerant", "F1T_e", "F1T_n"), ("F2", "F2_e", "F2_n")]
R = []
for kind in ("snd", "spl"):
    for t in T:
        d = load(kind, t, "own")
        if d is None: continue
        c, n = fam(d); W = boot(n)
        for lab, a, b in TESTS:
            if a not in d: continue
            est, bs = cut(d, a, b, W, c, n); lo, hi = np.percentile(bs, [2.5, 97.5]); per = [round(cut(q, a, b), 3) for _, q in d.groupby("sample")]
            R.append(dict(form="sound" if kind == "snd" else "spelling", table=t, test=lab, words=len(d), families=n, err_with_stem=d[a].mean(), err_comparison=d[b].mean(), cut=est, lo=lo, hi=hi, meets=bool(est >= .10 and lo > 0), samples=per))
R = pd.DataFrame(R); R.to_csv(f"{OUT}/marks_by_table.csv", index=False); print(R.round(3).to_string())
for k in ("sound", "spelling"):
    for lab, _, _ in TESTS:
        q = R[(R.form == k) & (R.test == lab)]
        if len(q): print(f"{k:9s}{lab:34s} tables meeting the rule: {q.meets.sum()} of {len(q)}", ("-> MARK " + ("MET" if q.meets.sum() >= 3 else "MISSED")) if k == "sound" and not lab.startswith("control") else "")
C = []
for t in T[:3]:
    a = load("snd", t, "own"); b = load("spl", t, "snd")
    if b is None: continue
    m = a.merge(b, on=["sample", "lexeme"], suffixes=("_s", "_o")); c, n = fam(m, "tail_s"); W = boot(n)
    for lab, x, y in TESTS[:2]:
        s, bs = cut(m, x + "_s", y + "_s", W, c, n); o, bo = cut(m, x + "_o", y + "_o", W, c, n); df = bs - bo
        C.append(dict(table=t, test=lab, words=len(m), cut_sound=s, cut_spelling=o, difference=s - o, lo=np.percentile(df, 2.5), hi=np.percentile(df, 97.5), err_sound=m[x + "_s"].mean(), err_spelling=m[x + "_o"].mean()))
C = pd.DataFrame(C); C.to_csv(f"{OUT}/sound_vs_spelling.csv", index=False); print("\nSame words, cells and folds, sound against spelling"); print(C.round(3).to_string())
