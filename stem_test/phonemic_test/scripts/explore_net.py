"""EXPLORATORY. How much of mark B's cut remains once the shuffled-pattern control is taken off.
B_real: cut against the ending-only guesser. B_control: same on shuffled patterns (10 shuffles). net = B_real - B_control.
C_vs_shuffled: error of the guesser with stem on real patterns against the same guesser on shuffled patterns.
Usage: explore_net.py SCORES_DIR EXPLORE_DIR OUT.csv"""
import glob, sys, numpy as np, pandas as pd
R = []
for t in ("fra_V", "est_N", "est_V", "por_V"):
    D = []
    for i in range(1, 6):
        a = np.load(f"{sys.argv[1]}/snd_{t}_{i}.own.npz"); b = np.load(f"{sys.argv[2]}/snd_{t}_{i}.npz"); assert (a["lexeme"] == b["lexeme"]).all()
        D.append(pd.DataFrame(dict(tail=a["tail"], x=a["B_x"], c=a["B_c"], sx=b["BN10_x"], sc=b["BN10_c"])))
    d = pd.concat(D); g = d.groupby("tail")[["x", "c", "sx", "sc"]].sum().values; n = len(g)
    W = np.random.default_rng(1).multinomial(n, np.ones(n) / n, size=2000)
    f = lambda s: np.array([1 - s[..., 1] / s[..., 0], 1 - s[..., 3] / s[..., 2], (1 - s[..., 1] / s[..., 0]) - (1 - s[..., 3] / s[..., 2]), 1 - s[..., 1] / s[..., 3]])
    e = f(g.sum(0)); lo, hi = np.percentile(f(W @ g), [2.5, 97.5], axis=1)
    for k, lab in enumerate(("B_real", "B_control", "net", "C_vs_shuffled")): R.append(dict(table=t, what=lab, cut=e[k], lo=lo[k], hi=hi[k]))
R = pd.DataFrame(R); R.to_csv(sys.argv[3], index=False); print(R.round(3).to_string())
