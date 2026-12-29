# Title: Matched-class null model for the analogical classifier
# Description: Reruns the analogical classifier on 20 shuffled versions of each table in
#   which each lexeme keeps its forms and takes over another lexeme's patterns in every
#   cell pair. Also trains the real classifier on 50% and 90% of the lexemes.
# Inputs: PKG_DIR, QUMIN_OUT_DIR, OUT.csv, number of shuffles (default 20), number of
#   processes
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas
# Author: Ahmad Yasin
# License: MIT

import collections
import glob
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd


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


PKG, QOUT, OUT = sys.argv[1:4]
NREP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
NPROC = int(sys.argv[5]) if len(sys.argv) > 5 else 4


def analog_error(xforms, labels, lexemes, maxlen=6, folds=5, seed=1):
    import random

    lex = sorted(set(lexemes))
    random.Random(seed).shuffle(lex)
    fold = {l: i % folds for i, l in enumerate(lex)}
    fx = np.array([fold[l] for l in lexemes])
    correct = 0
    for k in range(folds):
        tr = fx != k
        idx = collections.defaultdict(collections.Counter)
        glob_c = collections.Counter()
        for w, y in zip(xforms[tr], labels[tr]):
            glob_c[y] += 1
            for L in range(1, min(maxlen, len(w)) + 1):
                idx[w[-L:]][y] += 1
        for w, y in zip(xforms[~tr], labels[~tr]):
            pred = None
            for L in range(min(maxlen, len(w)), 0, -1):
                if w[-L:] in idx:
                    pred = idx[w[-L:]].most_common(1)[0][0]
                    break
            if pred is None:
                pred = glob_c.most_common(1)[0][0]
            correct += pred == y
    return 1 - correct / len(labels)


def run(name):
    forms = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(one_char_per_segment)
    pairs = []
    for f in sorted(glob.glob(f"{QOUT}/{name}/patterns/machine_readable/pat_*.csv")):
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern"])
        if d.empty:
            continue
        lex = forms.lexeme.reindex(d.form_x).values
        pairs.append((phon.reindex(d.form_x).values, d.pattern.values, lex))
    lexemes = sorted(set(forms.lexeme))
    obs = np.mean([analog_error(x, y, l) for x, y, l in pairs])
    obs2 = np.mean([analog_error(x, y, l, folds=2) for x, y, l in pairs])
    obs10 = np.mean([analog_error(x, y, l, folds=10) for x, y, l in pairs])
    base = np.mean([1 - collections.Counter(y).most_common(1)[0][1] / len(y) for _, y, _ in pairs])
    rng = np.random.default_rng(1)
    null = []
    for _ in range(NREP):
        perm = dict(zip(lexemes, rng.permutation(lexemes)))
        errs = []
        for x, y, l in pairs:
            lab = dict(zip(l, y))
            keep = np.array([perm[a] in lab for a in l])
            ynew = np.array([lab[perm[a]] for a in l[keep]])
            errs.append(analog_error(x[keep], ynew, l[keep]))
        null.append(np.mean(errs))
    null = np.array(null)
    r = dict(
        table=name,
        I_analog_obs=obs,
        analog_train50=obs2,
        analog_train90=obs10,
        analog_gain_50_to_90=obs2 - obs10,
        majority_baseline=base,
        analog_null_mean=null.mean(),
        analog_null_sd=null.std(),
        analog_null_min=null.min(),
        analog_ratio=obs / null.mean() if null.mean() > 0 else np.nan,
        analog_excess=obs - null.mean(),
        analog_z=(obs - null.mean()) / null.std() if null.std() > 0 else np.nan,
        analog_below_all_null=bool(obs < null.min()),
    )
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    return r


if __name__ == "__main__":
    names = sorted((p.split("/")[-2] for p in glob.glob(f"{QOUT}/*/entropies.csv")))
    if len(sys.argv) > 6:
        names = sys.argv[6].split(",")
    with Pool(NPROC) as pool:
        rows = pool.map(run, names, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
