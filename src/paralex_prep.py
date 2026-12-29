# Title: Tables from the Paralex lexicons
# Description: Builds tables and Qumin packages from the Vlexique, Eesthetic, European
#   Portuguese and Aravelex lexicons by the same rules as prep_unimorph.py, one symbol per
#   segment. Sampled lexemes with a placeholder form such as "#DEF#" in a sampled cell
#   are left out.
# Inputs: PARALEX_DIR (as cloned by src/get_data.sh), OUT_DIR
# Outputs: OUT_DIR/tables/, OUT_DIR/cells/, OUT_DIR/onehot/, OUT_DIR/feat/,
#   OUT_DIR/paralex_inventory.csv
# Dependencies: Python 3, pandas
# Author: Ahmad Yasin
# License: MIT

import json
import os
import random
import sys

import pandas as pd

SRC, OUT = sys.argv[1:3]
LEX = {
    "fra_V": ("vlexique", "vlexique_paradigms.csv", "vlexique_sounds.csv", None),
    "est_N": ("estonianparadigms", "estonian_paradigms.csv", "estonian_sounds.csv", "noun"),
    "est_V": ("estonianparadigms", "estonian_paradigms.csv", "estonian_sounds.csv", "verb"),
    "por_V": (
        "europeanportugueseverbs",
        "portuguese_paradigms.csv",
        "portuguese_phonemes.csv",
        None,
    ),
    "ara_V": ("aravelex", "std_modern_arabic_paradigms.csv", "std_modern_arabic_sounds.csv", None),
}
N_LEX, MIN_LEX, N_CELLS = (500, 200, 15)
for sub in ["tables", "cells", "feat", "onehot"]:
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
log = []
for name, (repo, par, snd, pos) in LEX.items():
    d = pd.read_csv(f"{SRC}/{repo}/{par}", dtype=str, keep_default_na=False)
    if pos:
        lx = pd.read_csv(f"{SRC}/{repo}/estonian_lexemes.csv", dtype=str)
        d = d[d.lexeme.isin(set(lx[lx.POS == pos].lexeme_id))]
    d = d[d.phon_form.str.strip() != ""]
    n_over = int(d.duplicated(["lexeme", "cell"]).sum())
    d = d.drop_duplicates(["lexeme", "cell"], keep="first")
    nlex = d.lexeme.nunique()
    share = d.groupby("cell").lexeme.nunique() / nlex
    core = sorted(share[share >= 0.5].index)
    d = d[d.cell.isin(core)]
    full = d.groupby("lexeme").cell.nunique()
    lexs = sorted(full[full == len(core)].index)
    random.seed(1)
    lexs = sorted(random.sample(lexs, min(N_LEX, len(lexs))))
    random.seed(1)
    cells = sorted(random.sample(core, min(N_CELLS, len(core))))
    # leave out sampled lexemes with a placeholder such as "#DEF#" (a defective cell) in a
    # sampled cell: the placeholder is not a form
    ph = d[d.lexeme.isin(lexs) & d.cell.isin(cells) & d.phon_form.str.contains("#", regex=False)]
    lexs = [x for x in lexs if x not in set(ph.lexeme)]
    if len(lexs) < MIN_LEX:
        print(name, "too few complete lexemes", len(lexs))
        continue
    t = d[d.lexeme.isin(lexs) & d.cell.isin(cells)].copy()
    segs = sorted({s for f in t.phon_form for s in f.split()})
    sid = {s: f"Q{i:03d}q" for i, s in enumerate(segs)}
    t["seg_ids"] = t.phon_form.map(lambda f: " ".join((sid[s] for s in f.split())))
    t["one_char"] = t.phon_form.map(
        lambda f: "".join((chr(19968 + int(sid[s][1:4])) for s in f.split()))
    )
    t[["lexeme", "cell", "one_char"]].rename(columns={"one_char": "form"}).to_csv(
        f"{OUT}/tables/{name}.tsv", sep="\t", index=False
    )
    open(f"{OUT}/cells/{name}.txt", "w").write("\n".join(cells) + "\n")
    sounds = pd.read_csv(f"{SRC}/{repo}/{snd}", dtype=str, keep_default_na=False)
    missing = [s for s in segs if s not in set(sounds.sound_id)]
    cellid = {c: f"c{i:03d}" for i, c in enumerate(cells)}
    forms = pd.DataFrame(
        {
            "form_id": [f"f{i}" for i in range(len(t))],
            "lexeme": "L" + pd.Series(pd.factorize(t.lexeme)[0]).astype(str).values,
            "cell": t.cell.map(cellid).values,
            "phon_form": t.seg_ids.values,
        }
    )
    for kind in ["feat", "onehot"]:
        if kind == "feat" and missing:
            continue
        o = f"{OUT}/{kind}/{name}"
        os.makedirs(o, exist_ok=True)
        forms.to_csv(f"{o}/forms.csv", index=False)
        pd.DataFrame({"cell_id": list(cellid.values()), "label": cells}).to_csv(
            f"{o}/cells.csv", index=False
        )
        if kind == "feat":
            s = sounds[sounds.sound_id.isin(segs)].copy()
            s["sound_id"] = s.sound_id.map(sid)
            feats = [
                c for c in s.columns if c not in {"sound_id", "label", "tier", "comment", "ipa"}
            ]
            s = s[["sound_id"] + feats]
            s = s.loc[:, (s != "").any()]
        else:
            ids = list(sid.values())
            s = pd.DataFrame("", index=ids, columns=[f"is_{i}" for i in range(len(ids))])
            for i, x in enumerate(ids):
                s.loc[x, f"is_{i}"] = "1"
            s.index.name = "sound_id"
            s = s.reset_index()
        s.to_csv(f"{o}/sounds.csv", index=False)
        pd.DataFrame({"sound_id": list(sid.values()), "ipa": segs}).to_csv(
            f"{o}/segment_map.csv", index=False
        )
        pkg = {
            "name": f"paralex-{name.lower().replace('_', '-')}-{kind}",
            "resources": [
                {
                    "name": "forms",
                    "path": "forms.csv",
                    "format": "csv",
                    "profile": "tabular-data-resource",
                    "schema": {
                        "fields": [
                            {"name": n, "type": "string"}
                            for n in ["form_id", "lexeme", "cell", "phon_form"]
                        ]
                    },
                },
                {
                    "name": "cells",
                    "path": "cells.csv",
                    "format": "csv",
                    "profile": "tabular-data-resource",
                    "schema": {
                        "fields": [
                            {"name": "cell_id", "type": "string"},
                            {"name": "label", "type": "string"},
                        ]
                    },
                },
                {"name": "sounds", "path": "sounds.csv", "format": "csv"},
            ],
        }
        json.dump(pkg, open(f"{o}/package.json", "w"), indent=1)
    log.append(
        dict(
            table=name,
            lexicon=repo,
            lexemes_total=nlex,
            core_cells=len(core),
            complete_lexemes=int((full == len(core)).sum()),
            lexemes=len(lexs),
            cells=len(cells),
            segments=len(segs),
            overabundant_dropped=n_over,
            segments_without_features=len(missing),
        )
    )
    print(log[-1], flush=True)
pd.DataFrame(log).to_csv(f"{OUT}/paralex_inventory.csv", index=False)
