# Title: Pareto-curve permutation test
# Description: A test in the style of Cotterell et al. (2019) on the main tables: size is
#   the mean number of distinct forms per lexeme, and the outcome is an I-measure. Both are
#   scaled to [0, 1]; the statistic is the area under the upper-right Pareto curve (the
#   points that no other point beats on both); the p-value is the share of 10,000
#   permutations of the outcome across tables with an area at most the observed one. Run
#   separately for nouns and verbs, with and without the tables that look generated.
# Inputs: RESULTS_DIR (with extended/extended_tables.csv, extended/neural_by_table.csv)
# Outputs: RESULTS_DIR/pareto_test.csv
# Dependencies: Python 3, numpy, pandas
# Author: Ahmad Yasin
# License: MIT

import sys

import numpy as np
import pandas as pd

R = sys.argv[1]
P = 10000
et = pd.read_csv(f"{R}/extended/extended_tables.csv")
ext = et[~et.unreliable].merge(
    pd.read_csv(f"{R}/extended/neural_by_table.csv")[["table", "I_neural_gpu"]],
    on="table",
    how="left",
)


def area(x, y):
    o = np.argsort(-x)
    best, fx, fy = (-np.inf, [], [])
    for a, b in zip(x[o], y[o]):
        if b > best:
            fx.append(a)
            fy.append(b)
            best = b
    fx = np.array(fx + [0.0])
    return float(np.sum((fx[:-1] - fx[1:]) * np.array(fy)))


rows = []
for y, label in [
    ("I_neural_gpu", "neural bits per form"),
    ("I_analog", "analogical classifier error"),
    ("I_H", "conditional entropy"),
]:
    for pos in ["N", "V"]:
        for drop, sub in [(False, "all"), (True, "without Aymara and Quechua")]:
            d = ext[ext.pos == pos]
            if drop:
                d = d[~d.generated]
            d = d.dropna(subset=["E_forms", y])
            xs = d.E_forms.to_numpy(float)
            ys = d[y].to_numpy(float)
            xs = (xs - xs.min()) / (xs.max() - xs.min())
            ys = (ys - ys.min()) / (ys.max() - ys.min())
            obs = area(xs, ys)
            rng = np.random.default_rng(1)
            null = np.array([area(xs, rng.permutation(ys)) for _ in range(P)])
            rows.append(
                dict(
                    outcome=label,
                    pos=pos,
                    subset=sub,
                    n_tables=len(d),
                    area=obs,
                    null_mean=null.mean(),
                    p=(np.sum(null <= obs) + 1) / (P + 1),
                )
            )
res = pd.DataFrame(rows)
res.to_csv(f"{R}/pareto_test.csv", index=False)
print(res.round(3).to_string(index=False))
