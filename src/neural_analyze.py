# Title: Analysis of the neural measure
# Description: Averages the GPU runs per table, checks seed and training-size agreement,
#   and relates the number of classes to neural bits per form.
# Inputs: RESULTS_DIR (with neural_kaggle.csv), TABLES_DIR, CELLS_DIR
# Outputs: RESULTS_DIR/neural_by_table.csv, RESULTS_DIR/neural_spearman.csv,
#   RESULTS_DIR/neural_summary.csv
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R, TAB, CEL = sys.argv[1:4]
from scipy.stats import rankdata, spearmanr

from genera import GENUS, NEW_UNRELIABLE, NON_IE

UNRELIABLE = {"ara_N", "hye_V"} | NEW_UNRELIABLE


def rk(x):
    return rankdata(x)


def stat(d, x, y, z=None):
    a, b = (rk(d[x]), rk(d[y]))
    zs = [] if z is None else [z] if isinstance(z, str) else list(z)
    if zs:
        X = (
            np.c_[np.ones(len(d))]
            if not zs
            else np.c_[np.ones(len(d)), np.column_stack([rk(d[c]) for c in zs])]
        )
        a = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
        b = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def boot(d, x, y, z, unit, B=2000, seed=1):
    rng = np.random.default_rng(seed)
    groups = {g: s for g, s in d.groupby(unit)}
    keys = list(groups)
    bs = []
    for _ in range(B):
        s = pd.concat([groups[k] for k in rng.choice(keys, len(keys))])
        v = stat(s, x, y, z)
        if not np.isnan(v):
            bs.append(v)
    return (np.percentile(bs, 2.5), np.percentile(bs, 97.5))


runs = pd.read_csv(f"{R}/neural_kaggle.csv")
m = runs[runs.n_train_lex == 150].groupby("table").test_bits_per_form.agg(["mean", "std", "count"])
m.columns = ["I_neural_gpu", "I_neural_gpu_sd", "n_seeds"]
L = runs[runs.n_train_lex == 350].set_index("table").test_bits_per_form.rename("I_neural_gpu_350")
nt = m.join(L)
lens = {}
for t in nt.index:
    cells = [c.strip() for c in open(f"{CEL}/{t}.txt") if c.strip()]
    f = pd.read_csv(f"{TAB}/{t}.tsv", sep="\t", dtype=str, keep_default_na=False)
    f = f[f.cell.isin(cells)]
    lens[t] = f.form.str.len().mean()
nt["mean_form_len"] = pd.Series(lens)
nt["I_neural_gpu_per_char"] = nt.I_neural_gpu / nt.mean_form_len
nt.reset_index().to_csv(f"{R}/neural_by_table.csv", index=False)
df = pd.read_csv(f"{R}/measures_with_neural.csv").merge(nt.reset_index(), on="table")
df = df.merge(
    pd.read_csv(f"{R}/null_analog_by_table.csv")[["table", "analog_null_mean"]], on="table"
)
df = df.merge(pd.read_csv(f"{R}/null_model_by_table.csv")[["table", "null_mean_w"]], on="table")
df["genus"] = df.lang.map(GENUS)
df["IE"] = ~df.genus.isin(NON_IE)
TESTS = [
    ("neural vs analogical error", "I_neural_gpu", "I_analog", None),
    ("neural vs Qumin entropy", "I_neural_gpu", "I_H", None),
    ("neural vs mean form length", "I_neural_gpu", "mean_form_len", None),
    ("classes vs neural", "E_classes", "I_neural_gpu", None),
    ("classes vs neural, form length held constant", "E_classes", "I_neural_gpu", "mean_form_len"),
    (
        "classes vs neural, analogical chance level held constant",
        "E_classes",
        "I_neural_gpu",
        "analog_null_mean",
    ),
    (
        "classes vs neural, form length and analogical chance held constant",
        "E_classes",
        "I_neural_gpu",
        ("mean_form_len", "analog_null_mean"),
    ),
    ("classes vs neural per character", "E_classes", "I_neural_gpu_per_char", None),
    ("cells vs neural", "E_cells", "I_neural_gpu", None),
    ("classes vs neural at 350 training lexemes", "E_classes", "I_neural_gpu_350", None),
    (
        "classes vs neural at 350, form length held constant",
        "E_classes",
        "I_neural_gpu_350",
        "mean_form_len",
    ),
]
main = df[~df.table.isin(UNRELIABLE)]
rows = []
for sample, d0 in [
    ("main", main),
    ("Indo-European only", main[main.IE]),
    ("non-Indo-European only", main[~main.IE]),
]:
    for subset, d1 in [("all", d0), ("nouns", d0[d0.pos == "N"]), ("verbs", d0[d0.pos == "V"])]:
        for lab, x, y, z in TESTS:
            zs = [] if z is None else [z] if isinstance(z, str) else list(z)
            d = d1[[x, y] + zs + ["lang", "genus"]].dropna()
            if len(d) < 6:
                continue
            r = stat(d, x, y, z)
            lo, hi = boot(d, x, y, z, "lang")
            glo, ghi = boot(d, x, y, z, "genus")
            rows.append(
                dict(
                    sample=sample,
                    subset=subset,
                    test=lab,
                    n_tables=len(d),
                    n_langs=d.lang.nunique(),
                    rho=r,
                    ci_lo=lo,
                    ci_hi=hi,
                    genus_ci_lo=glo,
                    genus_ci_hi=ghi,
                )
            )
out = pd.DataFrame(rows)
out.to_csv(f"{R}/neural_spearman.csv", index=False)
seeds = runs[runs.n_train_lex == 150].pivot_table(
    index="table", columns="seed", values="test_bits_per_form"
)
pair = [spearmanr(seeds[a], seeds[b])[0] for a, b in [(1, 2), (1, 3), (2, 3)]]
both = nt.dropna(subset=["I_neural_gpu_350"])
old = df.dropna(subset=["I_neural"])
summ = pd.DataFrame(
    [
        dict(
            tables=len(nt),
            runs=len(runs),
            seeds_per_table=int(nt.n_seeds.min()),
            tables_350=int(nt.I_neural_gpu_350.notna().sum()),
            seed_rank_agreement_mean=np.mean(pair),
            median_bits_150=nt.I_neural_gpu.median(),
            median_bits_350=both.I_neural_gpu_350.median(),
            median_bits_150_same_tables=both.I_neural_gpu.median(),
            rho_150_vs_350=spearmanr(both.I_neural_gpu, both.I_neural_gpu_350)[0],
            old_cpu_tables=len(old),
            rho_gpu_vs_old_cpu=spearmanr(old.I_neural, old.I_neural_gpu)[0]
            if len(old) > 3
            else np.nan,
        )
    ]
)
summ.to_csv(f"{R}/neural_summary.csv", index=False)
print(summ.T.round(3).to_string())
pd.set_option("display.width", 250)
print(out.round(2).to_string(index=False))
