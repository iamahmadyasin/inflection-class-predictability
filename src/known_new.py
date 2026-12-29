# Title: Known and new words, and pattern fragmentation
# Description: For every table, separates the two differences between conditional
#   entropy and classifier error: known (in-sample) against new (held-out) words, and
#   uncertainty (cross-entropy in bits) against error rate. A Qumin-style predictor (the
#   probability of a pattern given the set of patterns that the first form allows,
#   smoothed toward the overall distribution) is scored on known words (estimated from
#   every word, the word itself included) and on new words (five-fold cross-validation),
#   in bits and as errors. The ending classifier of null_analog.py is scored on new words,
#   with its matched-class null (each lexeme takes another lexeme's patterns). Plug-in
#   conditional entropy is recomputed as a check. Each item's fragmentation is counted
#   from Qumin's pattern (and, if FRAG_DIR is given, read from src/gn_fragmentation.R)
#   and related to held-out errors.
# Inputs: PKG_DIR, QUMIN_OUT_DIR, OUT.csv, number of shuffles (default 20), number of
#   processes (default 4), FRAG_DIR (optional: per-table fragmentation from
#   src/gn_fragmentation.R, used in place of the Qumin-based count when present), and
#   optional comma-separated table names (default: every table with Qumin output)
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas, scipy
# Author: Ahmad Yasin
# License: MIT

import collections
import glob
import math
import os
import random
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PKG, QOUT, OUT = sys.argv[1:4]
NREP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
NPROC = int(sys.argv[5]) if len(sys.argv) > 5 else 4
FRAG = sys.argv[6] if len(sys.argv) > 6 else None
LAM = 0.5
B = 1.0
MAXLEN = 6


def one_char_per_segment(s):
    """One character per segment: Q###q segment ids become one character each, and the
    X<code>x ids that to_paralex.py writes for non-letter characters (such as vowel signs,
    apostrophes and hyphens) become that character."""
    out = []
    for t in s.split(" "):
        if re.fullmatch("Q\\d{3}q", t):
            out.append(chr(19968 + int(t[1:4])))
        elif re.fullmatch("X\\d+x", t):
            out.append(chr(int(t[1:-1])))
        else:
            out.append(t)
    return "".join(out)


def fragmentation(rep):
    s = re.sub(r" <[^<>]*>$", "", rep)
    alt = s.split(" / ")[0]
    a, b = alt.split(" ⇌ ")
    a, b = a.split("_"), b.split("_")
    if len(a) != len(b):
        return np.nan
    return sum(1 for x, y in zip(a, b) if x != y)


def folds_of(lexemes, folds=5, seed=1):
    lex = sorted(set(lexemes))
    random.Random(seed).shuffle(lex)
    fold = {l: i % folds for i, l in enumerate(lex)}
    return np.array([fold[l] for l in lexemes])


def dist(c, n, prior, keys):
    """Dirichlet back-off: P(y) = (c_y + B * prior_y) / (n + B), prior over `keys`."""
    return {y: (c.get(y, 0) + B * prior[y]) / (n + B) for y in keys}


def prior_over(glob_c, keys):
    tot = sum(glob_c.get(y, 0) for y in keys) + LAM * len(keys)
    return {y: (glob_c.get(y, 0) + LAM) / tot for y in keys}


def ending_scores(xforms, labels, fx):
    """Held-out ending classifier: per item, correct (0/1) and cross-entropy in bits."""
    keys = sorted(set(labels))
    correct = np.zeros(len(labels))
    ce = np.zeros(len(labels))
    for k in range(fx.max() + 1):
        tr = fx != k
        idx = collections.defaultdict(collections.Counter)
        glob_c = collections.Counter()
        for w, y in zip(xforms[tr], labels[tr]):
            glob_c[y] += 1
            for L in range(1, min(MAXLEN, len(w)) + 1):
                idx[w[-L:]][y] += 1
        prior = prior_over(glob_c, keys)
        for i in np.where(~tr)[0]:
            w, y = xforms[i], labels[i]
            c = None
            for L in range(min(MAXLEN, len(w)), 0, -1):
                if w[-L:] in idx:
                    c = idx[w[-L:]]
                    break
            if c is None:
                c = glob_c
            correct[i] = c.most_common(1)[0][0] == y
            ce[i] = -math.log2(dist(c, sum(c.values()), prior, [y])[y])
    return correct, ce


def qumin_scores(appl, labels, fx, heldout):
    """Qumin-style prediction from the applicable set: per item, correct and cross-entropy.
    In-sample (heldout=False) uses every word, the word itself included, as Qumin does."""
    correct = np.zeros(len(labels))
    ce = np.zeros(len(labels))
    parts = range(fx.max() + 1) if heldout else [None]
    for k in parts:
        tr = fx != k if heldout else np.ones(len(labels), bool)
        te = ~tr if heldout else tr
        cnt = collections.defaultdict(collections.Counter)
        glob_c = collections.Counter()
        for a, y in zip(appl[tr], labels[tr]):
            cnt[a][y] += 1
            glob_c[y] += 1
        cache = {}
        for i in np.where(te)[0]:
            a, y = appl[i], labels[i]
            if a not in cache:
                keys = a.split(":")
                prior = prior_over(glob_c, keys)
                c = cnt.get(a, collections.Counter())
                p = dist(c, sum(c.values()), prior, keys)
                cache[a] = (p, max(keys, key=lambda z: (c.get(z, 0), glob_c.get(z, 0), z)))
            p, best = cache[a]
            correct[i] = best == y
            ce[i] = -math.log2(p.get(y, 1e-12))
    return correct, ce


def plugin_H(appl, labels):
    d = pd.DataFrame(dict(a=appl, y=labels))
    h = 0.0
    for _, g in d.groupby("a"):
        p = g.y.value_counts(normalize=True).values
        h += len(g) / len(d) * -(p * np.log2(p)).sum()
    return h


def run(name):
    forms = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(one_char_per_segment)
    pmap = pd.read_csv(f"{QOUT}/{name}/patterns/machine_readable/patterns_map.csv", index_col=0)
    frag_of = {str(i): fragmentation(r) for i, r in pmap.patterns.items()}
    pairs, pair_names = [], []
    gn = None
    if FRAG and os.path.exists(f"{FRAG}/{name}.csv"):
        g = pd.read_csv(f"{FRAG}/{name}.csv", dtype={"form_x": str})
        gn = {(p, x): (a, b) for p, x, a, b in zip(g.pair, g.form_x, g.frag_first, g.frag_min)}
    for f in sorted(glob.glob(f"{QOUT}/{name}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern", "applicable"])
        if d.empty:
            continue
        d["pattern"] = d.pattern.astype(float).astype(int).astype(str)
        d["applicable"] = d.applicable.map(
            lambda s: ":".join(sorted(str(int(float(x))) for x in s.split(":")))
        )
        lex = forms.lexeme.reindex(d.form_x).values
        pairs.append(
            (phon.reindex(d.form_x).values, d.pattern.values, lex, d.applicable.values)
        )
        pair_names.append((f.split("pat_")[-1][:-4], d.form_x.values))
    lexemes = sorted(set(forms.lexeme))
    acc = collections.defaultdict(list)
    item_frag, item_err, item_gn = [], [], []
    frag_tok, frag_typ, gn_tok, gn_min_tok = [], [], [], []
    for (x, y, l, a), (pname, fxid) in zip(pairs, pair_names):
        fx = folds_of(l)
        c_out, ce_out = ending_scores(x, y, fx)
        acc["end_err_out"].append(1 - c_out.mean())
        acc["end_ce_out"].append(ce_out.mean())
        acc["H_plugin"].append(plugin_H(a, y))
        for tag, ho in [("in", False), ("out", True)]:
            qc, qce = qumin_scores(a, y, fx, ho)
            acc[f"q_err_{tag}"].append(1 - qc.mean())
            acc[f"q_ce_{tag}"].append(qce.mean())
        fr = np.array([frag_of[p] for p in y], float)
        frag_tok.append(np.nanmean(fr))
        frag_typ.append(np.nanmean([frag_of[p] for p in set(y)]))
        item_frag.append(fr)
        item_err.append(1 - c_out)
        if gn is not None:
            v = np.array([gn.get((pname, i), (np.nan, np.nan)) for i in fxid], float)
            gn_tok.append(np.nanmean(v[:, 0]))
            gn_min_tok.append(np.nanmean(v[:, 1]))
            item_gn.append(v[:, 0])
    r = dict(table=name, n_pairs=len(pairs))
    r.update({k: float(np.mean(v)) for k, v in acc.items()})
    r["frag_mean_tokens"] = float(np.mean(frag_tok))
    r["frag_mean_types"] = float(np.mean(frag_typ))
    if gn is not None:
        r["gn_frag_mean"] = float(np.nanmean(gn_tok))
        r["gn_frag_min_mean"] = float(np.nanmean(gn_min_tok))
        ga, ea2 = np.concatenate(item_gn), np.concatenate(item_err)
        ok2 = ~np.isnan(ga)
        r["gn_frag_coverage"] = float(ok2.mean())
        r["rho_gn_frag_err_items"] = (
            float(spearmanr(ga[ok2], ea2[ok2])[0])
            if ga[ok2].std() > 0 and ea2[ok2].std() > 0
            else np.nan
        )
        for lo, hi, lab in [(0, 1, "frag01"), (2, 2, "frag2"), (3, 99, "frag3p")]:
            m = ok2 & (ga >= lo) & (ga <= hi)
            r[f"gn_err_out_{lab}"] = float(ea2[m].mean()) if m.any() else np.nan
            r[f"gn_share_{lab}"] = float(m.mean())
    fa, ea = np.concatenate(item_frag), np.concatenate(item_err)
    ok = ~np.isnan(fa)
    r["rho_frag_err_items"] = (
        float(spearmanr(fa[ok], ea[ok])[0]) if fa[ok].std() > 0 and ea[ok].std() > 0 else np.nan
    )
    for lo, hi, lab in [(0, 1, "frag01"), (2, 2, "frag2"), (3, 99, "frag3p")]:
        m = ok & (fa >= lo) & (fa <= hi)
        r[f"err_out_{lab}"] = float(ea[m].mean()) if m.any() else np.nan
        r[f"share_{lab}"] = float(m.mean())
    rng = np.random.default_rng(1)
    null = collections.defaultdict(list)
    for _ in range(NREP):
        perm = dict(zip(lexemes, rng.permutation(lexemes)))
        vals = collections.defaultdict(list)
        for x, y, l, a in pairs:
            lab = dict(zip(l, y))
            keep = np.array([perm[b] in lab for b in l])
            ynew = np.array([lab[perm[b]] for b in l[keep]])
            fx = folds_of(l[keep])
            c_out, ce_out = ending_scores(x[keep], ynew, fx)
            vals["end_err_out"].append(1 - c_out.mean())
            vals["end_ce_out"].append(ce_out.mean())
        for k, v in vals.items():
            null[k].append(np.mean(v))
    for k, v in null.items():
        r[f"{k}_null"] = float(np.mean(v))
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    return r


if __name__ == "__main__":
    names = sorted((p.split("/")[-2] for p in glob.glob(f"{QOUT}/*/entropies.csv")))
    if len(sys.argv) > 7:
        names = sys.argv[7].split(",")
    with Pool(NPROC) as pool:
        rows = pool.map(run, names, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
