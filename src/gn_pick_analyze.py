# Title: Fragmentation by Guzman Naranjo's choice of proportion, per table
# Description: Joins the fragmentation from src/gn_fragmentation_pick.R to the held-out
#   errors of the ending classifier (recomputed with the code and folds of
#   src/known_new.py), and writes per table the mean fragmentation (his count and the
#   count of differing positions), the item-level rank correlation between fragmentation
#   and error, and the error for items with fragmentation of at most 1, 2, and 3 or more.
# Inputs: PKG_DIR, QUMIN_OUT_DIR, PICK_DIR (one CSV per table), OUT.csv, NPROC
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas, scipy; src/known_new.py in the same folder
# Author: Ahmad Yasin
# License: MIT

import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PKG, QOUT, PICK, OUT = sys.argv[1:5]
NPROC = int(sys.argv[5]) if len(sys.argv) > 5 else 4
sys.argv = [sys.argv[0], PKG, QOUT, OUT]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import known_new as kn  # noqa: E402


def run(name):
    forms = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(kn.one_char_per_segment)
    g = pd.read_csv(f"{PICK}/{name}.csv", dtype={"form_x": str})
    gn = {(p, x): (a, b) for p, x, a, b in zip(g.pair, g.form_x, g.frag_gn, g.frag_pos)}
    fr_gn, fr_pos, err, means_gn, means_pos = [], [], [], [], []
    for f in sorted(glob.glob(f"{QOUT}/{name}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty:
            continue
        y = d.pattern.astype(float).astype(int).astype(str).values
        x = phon.reindex(d.form_x).values
        lex = forms.lexeme.reindex(d.form_x).values
        c_out, _ = kn.ending_scores(x, y, kn.folds_of(lex))
        pname = f.split("pat_")[-1][:-4]
        v = np.array([gn.get((pname, i), (np.nan, np.nan)) for i in d.form_x.values], float)
        means_gn.append(np.nanmean(v[:, 0]))
        means_pos.append(np.nanmean(v[:, 1]))
        fr_gn.append(v[:, 0])
        fr_pos.append(v[:, 1])
        err.append(1 - c_out)
    a, p, e = np.concatenate(fr_gn), np.concatenate(fr_pos), np.concatenate(err)
    ok = ~np.isnan(a)
    r = dict(
        table=name,
        gnp_frag_mean=float(np.mean(means_gn)),
        gnp_pos_mean=float(np.mean(means_pos)),
        gnp_coverage=float(ok.mean()),
        gnp_rho_items=float(spearmanr(a[ok], e[ok])[0]) if a[ok].std() > 0 and e[ok].std() > 0 else np.nan,
    )
    for lo, hi, lab in [(0, 1, "frag01"), (2, 2, "frag2"), (3, 99, "frag3p")]:
        m = ok & (a >= lo) & (a <= hi)
        r[f"gnp_err_{lab}"] = float(e[m].mean()) if m.any() else np.nan
        r[f"gnp_share_{lab}"] = float(m.mean())
    return r


if __name__ == "__main__":
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{PICK}/*.csv"))
    names = [n for n in names if os.path.exists(f"{QOUT}/{n}/entropies.csv")]
    with Pool(NPROC) as pool:
        rows = pool.map(run, names, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(len(rows), "tables")
