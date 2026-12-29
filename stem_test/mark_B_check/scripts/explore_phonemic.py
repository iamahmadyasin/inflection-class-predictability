"""EXPLORATORY: the guessers of control.py on the phonemic tables, five samples pooled. Usage: explore_phonemic.py DIR OUT.csv"""
import sys, numpy as np, pandas as pd
R = []
for t in ("fra_V", "est_N", "est_V", "por_V"):
    Z = [np.load(f"{sys.argv[1]}/snd_{t}_{i}.npz") for i in range(1, 6)]; tail = np.concatenate([z["tail"] for z in Z]); c = pd.factorize(tail)[0]; m = c.max() + 1; W = np.random.default_rng(1).multinomial(m, np.ones(m) / m, size=2000)
    for g in "BST":
        s = {k: np.concatenate([z[f"{g}_{k}"] for z in Z]) for k in ("x", "c", "sx", "sc")}; b = {k: W @ np.bincount(c, weights=v, minlength=m) for k, v in s.items()}
        f = lambda q: np.array([1 - q["c"] / q["x"], 1 - q["sc"] / q["sx"], (1 - q["c"] / q["x"]) - np.maximum(1 - q["sc"] / q["sx"], 0)])
        e = f({k: v.sum() for k, v in s.items()}); lo, hi = np.percentile(f(b), [2.5, 97.5], axis=1)
        R.append(dict(table=t, guesser=g, cut=e[0], cut_lo=lo[0], cut_hi=hi[0], control=e[1], ctl_lo=lo[1], ctl_hi=hi[1], net=e[2], net_lo=lo[2], net_hi=hi[2]))
R = pd.DataFrame(R); R.to_csv(sys.argv[2], index=False); print(R.round(3).to_string())
