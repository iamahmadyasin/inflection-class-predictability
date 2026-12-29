# Title: Rule-based IPA packages
# Description: Converts the spelling packages of languages covered by Epitran to IPA,
#   one symbol per segment, keeping the same lexemes and cells.
# Inputs: PKG_DIR, OUT_DIR
# Outputs: OUT_DIR/{table}/ packages, OUT_DIR/phonemize_log.csv
# Dependencies: Python 3, pandas, epitran
# Author: Ahmad Yasin
# License: MIT

import json
import os
import re
import shutil
import sys

import epitran
import pandas as pd

PKG, OUT = sys.argv[1:3]
MAPS = {
    "cat": "cat-Latn",
    "ces": "ces-Latn",
    "deu": "deu-Latn",
    "est": "est-Latn",
    "fin": "fin-Latn",
    "fra": "fra-Latn",
    "gle": "gle-Latn",
    "hbs": "hrv-Latn",
    "hun": "hun-Latn",
    "kat": "kat-Geor",
    "kmr": "kmr-Latn",
    "lav": "lav-Latn",
    "lit": "lit-Latn",
    "nld": "nld-Latn",
    "pol": "pol-Latn",
    "ron": "ron-Latn",
    "rus": "rus-Cyrl",
    "slv": "slv-Latn",
    "spa": "spa-Latn",
    "swe": "swe-Latn",
    "tur": "tur-Latn",
    "ukr": "ukr-Cyrl",
}
os.makedirs(OUT, exist_ok=True)
log = []
for name in sorted(os.listdir(PKG)):
    lang = name.split("_")[0]
    if lang not in MAPS or name in {"ara_N", "hye_V"}:
        continue
    epi = epitran.Epitran(MAPS[lang])
    f = pd.read_csv(f"{PKG}/{name}/forms.csv", dtype=str)
    words = f.phon_form.map(
        lambda s: "".join(
            (chr(int(t[1:-1])) if re.fullmatch("X\\d+x", t) else t for t in s.split(" "))
        )
    )
    cache = {}

    def g2p(w):
        if w not in cache:
            segs = [s for s in epi.trans_list(w) if s.strip()]
            cache[w] = segs or list(w)
        return cache[w]

    segs = words.map(g2p)
    inv = sorted({s for ss in segs for s in ss})
    sid = {s: f"Q{i:03d}q" for i, s in enumerate(inv)}
    d = f"{OUT}/{name}"
    os.makedirs(d, exist_ok=True)
    f["phon_form"] = segs.map(lambda ss: " ".join((sid[s] for s in ss)))
    f.to_csv(f"{d}/forms.csv", index=False)
    shutil.copy(f"{PKG}/{name}/cells.csv", f"{d}/cells.csv")
    snd = pd.DataFrame("", index=list(sid.values()), columns=[f"is_{i}" for i in range(len(sid))])
    for i, s in enumerate(sid.values()):
        snd.loc[s, f"is_{i}"] = "1"
    snd.index.name = "sound_id"
    snd.to_csv(f"{d}/sounds.csv")
    pd.DataFrame({"sound_id": list(sid.values()), "ipa": list(sid)}).to_csv(
        f"{d}/segment_map.csv", index=False
    )
    pkg = json.load(open(f"{PKG}/{name}/package.json"))
    pkg["name"] = pkg["name"] + "-ipa"
    json.dump(pkg, open(f"{d}/package.json", "w"), indent=1)
    changed = (words.map(list) != segs).mean()
    log.append(
        dict(
            table=name,
            epitran_map=MAPS[lang],
            forms=len(f),
            letters=len(set("".join(words))),
            segments=len(inv),
            share_forms_changed=changed,
        )
    )
    print(log[-1], flush=True)
pd.DataFrame(log).to_csv(f"{OUT}/phonemize_log.csv", index=False)
