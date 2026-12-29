# Title: Whole-word classifier
# Description: Compares the ending classifier with two linear support vector machines,
#   one on endings and one on letter sequences anywhere in the word, each with its own
#   matched-class null, on sampled cell pairs.
# Inputs: PKG_DIR, QUMIN_OUT_DIR, OUT.csv, number of cell pairs (default 60), number of
#   shuffles (default 5), number of processes
# Outputs: OUT.csv, one row per table
# Dependencies: Python 3, numpy, pandas, scikit-learn
# Author: Ahmad Yasin
# License: MIT

import collections
import glob
import random
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC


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
NPAIRS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
NREP = int(sys.argv[5]) if len(sys.argv) > 5 else 5
NPROC = int(sys.argv[6]) if len(sys.argv) > 6 else 4


def folds_of(lexemes, folds=5, seed=1):
    lex = sorted(set(lexemes))
    random.Random(seed).shuffle(lex)
    fold = {l: i % folds for i, l in enumerate(lex)}
    return np.array([fold[l] for l in lexemes])


def analog_end(xforms, labels, fx, maxlen=6, folds=5):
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


def svm_err(X, labels, fx, folds=5):
    correct = 0
    for k in range(folds):
        tr, te = (fx != k, fx == k)
        ys = labels[tr]
        if len(set(ys)) == 1:
            correct += (labels[te] == ys[0]).sum()
            continue
        clf = LinearSVC(C=0.5).fit(X[tr], ys)
        correct += (clf.predict(X[te]) == labels[te]).sum()
    return 1 - correct / len(labels)


def end_tokens(w):
    return " ".join(("E" + w[-L:] for L in range(1, min(6, len(w)) + 1)))


def run(name):
    forms = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str).set_index("form_id")
    phon = forms.phon_form.map(one_char_per_segment)
    files = sorted(glob.glob(f"{QOUT}/{name}/patterns/machine_readable/pat_*.csv"))
    files = random.Random(1).sample(files, min(NPAIRS, len(files)))
    lexemes = sorted(set(forms.lexeme))
    vw = CountVectorizer(analyzer="char", ngram_range=(1, 4), binary=True)
    ve = CountVectorizer(analyzer=lambda s: s.split(), binary=True)
    pairs = []
    for f in files:
        d = pd.read_csv(f, dtype=str).dropna(subset=["pattern"])
        if d.empty:
            continue
        x = phon.reindex(d.form_x).values
        l = forms.lexeme.reindex(d.form_x).values
        pairs.append(
            dict(
                x=x,
                y=d.pattern.values,
                l=l,
                fx=folds_of(l),
                Xw=vw.fit_transform(["^" + w + "$" for w in x]),
                Xe=ve.fit_transform([end_tokens(w) for w in x]),
            )
        )

    def errors(get_y):
        a, e, w = ([], [], [])
        for p in pairs:
            keep, y = get_y(p)
            fx = folds_of(p["l"][keep])
            a.append(analog_end(p["x"][keep], y, fx))
            e.append(svm_err(p["Xe"][keep], y, fx))
            w.append(svm_err(p["Xw"][keep], y, fx))
        return (np.mean(a), np.mean(e), np.mean(w))

    obs = errors(lambda p: (np.ones(len(p["y"]), bool), p["y"]))
    rng = np.random.default_rng(1)
    null = []
    for _ in range(NREP):
        perm = dict(zip(lexemes, rng.permutation(lexemes)))

        def get_y(p, perm=perm):
            lab = dict(zip(p["l"], p["y"]))
            keep = np.array([perm[a] in lab for a in p["l"]])
            return (keep, np.array([lab[perm[a]] for a in p["l"][keep]]))

        null.append(errors(get_y))
    null = np.array(null)
    r = dict(table=name, n_pairs=len(pairs))
    for i, k in enumerate(["analog_end", "svm_end", "svm_whole"]):
        r[f"{k}_obs"] = obs[i]
        r[f"{k}_null"] = null[:, i].mean()
        r[f"{k}_ratio"] = obs[i] / null[:, i].mean() if null[:, i].mean() > 0 else np.nan
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    return r


if __name__ == "__main__":
    names = sorted((p.split("/")[-2] for p in glob.glob(f"{QOUT}/*/entropies.csv")))
    if len(sys.argv) > 7:
        names = sys.argv[7].split(",")
    with Pool(NPROC) as pool:
        rows = pool.map(run, names, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT, index=False)
