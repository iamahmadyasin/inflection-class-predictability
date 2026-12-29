"""Fresh samples from the three phonemic lexicons, as Qumin packages in sound and, where the lexicon has it, in spelling.
Cells: the 15 the paper sampled for its Paralex tables (same rule, seed 1). Words: complete lexemes, no #DEF# form, no empty
spelling, lemma not in any earlier sample; shuffled with seed 2 and cut into NS disjoint samples of 500.
Usage: prep.py PARALEX_DIR OLD_PARALEX_TABLES OLD_UNIMORPH_TABLES OLD_FRESH_TABLES OUT_DIR [count]"""
import json, os, random, sys
import pandas as pd
SRC, OLDPX, OLDUM, OLDFR, OUT = sys.argv[1:6]; COUNT = len(sys.argv) > 6
LEX = {"fra_V": ("vlexique", "vlexique_paradigms.csv", None, True), "est_N": ("estonianparadigms", "estonian_paradigms.csv", "noun", True),
       "est_V": ("estonianparadigms", "estonian_paradigms.csv", "verb", True), "por_V": ("europeanportugueseverbs", "portuguese_paradigms.csv", None, False)}
NS, SIZE = 5, 500

def package(o, name, t, col):
    segs = sorted({s for f in t[col] for s in f.split(" ")}); sid = {s: f"Q{i:03d}q" for i, s in enumerate(segs)}
    cells = sorted(t.cell.unique()); cid = {c: f"c{i:03d}" for i, c in enumerate(cells)}
    os.makedirs(o, exist_ok=True); lexs = sorted(t.lexeme.unique()); lid = {l: f"L{i}" for i, l in enumerate(lexs)}
    t = t.sort_values(["lexeme", "cell"])
    pd.DataFrame(dict(form_id=[f"f{i}" for i in range(len(t))], lexeme=t.lexeme.map(lid).values, cell=t.cell.map(cid).values,
                      phon_form=[" ".join(sid[s] for s in f.split(" ")) for f in t[col]])).to_csv(f"{o}/forms.csv", index=False)
    pd.DataFrame(dict(cell_id=list(cid.values()), label=cells)).to_csv(f"{o}/cells.csv", index=False)
    s = pd.DataFrame("", index=list(sid.values()), columns=[f"is_{i}" for i in range(len(sid))])
    for i, x in enumerate(sid.values()): s.loc[x, f"is_{i}"] = "1"
    s.index.name = "sound_id"; s.reset_index().to_csv(f"{o}/sounds.csv", index=False)
    pd.DataFrame(dict(sound_id=list(sid.values()), ipa=segs)).to_csv(f"{o}/segment_map.csv", index=False)
    pd.DataFrame(dict(id=list(lid.values()), lexeme=lexs)).to_csv(f"{o}/lexeme_map.csv", index=False)
    fld = lambda *a: {"fields": [{"name": n, "type": "string"} for n in a]}
    json.dump({"name": name.lower().replace("_", "-"), "resources": [
        dict(name="forms", path="forms.csv", format="csv", profile="tabular-data-resource", schema=fld("form_id", "lexeme", "cell", "phon_form")),
        dict(name="cells", path="cells.csv", format="csv", profile="tabular-data-resource", schema=fld("cell_id", "label")),
        dict(name="sounds", path="sounds.csv", format="csv")]}, open(f"{o}/package.json", "w"), indent=1)

for name, (repo, par, pos, spell) in LEX.items():
    d = pd.read_csv(f"{SRC}/{repo}/{par}", dtype=str, keep_default_na=False); lem = {l: l for l in d.lexeme.unique()}
    if pos:
        lx = pd.read_csv(f"{SRC}/{repo}/estonian_lexemes.csv", dtype=str, keep_default_na=False)
        d = d[d.lexeme.isin(set(lx[lx.POS == pos].lexeme_id))]; lem = dict(zip(lx.lexeme_id, lx.lemma))
    d = d[d.phon_form.str.strip() != ""].drop_duplicates(["lexeme", "cell"], keep="first")
    share = d.groupby("cell").lexeme.nunique() / d.lexeme.nunique(); core = sorted(share[share >= 0.5].index); d = d[d.cell.isin(core)]
    random.seed(1); full = d.groupby("lexeme").cell.nunique(); comp = sorted(full[full == len(core)].index)
    random.sample(comp, 500); random.seed(1); cells = sorted(random.sample(core, 15))
    oldp = pd.read_csv(f"{OLDPX}/{name}.tsv", sep="\t", dtype=str); assert sorted(oldp.cell.unique()) == cells, name
    bad = d.phon_form.str.contains("#")
    if spell: bad |= (d.orth_form.str.strip() == "") | d.orth_form.str.contains("#")
    bad = set(d.lexeme[bad]); used = {lem[l].lower() for l in oldp.lexeme.unique()}; n0 = len(used)
    for q in (OLDUM, OLDFR):
        if os.path.exists(f"{q}/{name}.tsv"): used |= set(pd.read_csv(f"{q}/{name}.tsv", sep="\t", dtype=str, keep_default_na=False).lexeme.str.lower())
    pool = [l for l in comp if l not in bad and lem[l].lower() not in used]
    print(name, "complete", len(comp), "with #DEF#/no spelling", len(bad), "of which in the paper's sample", len(bad & set(oldp.lexeme)), "lemmas used before", n0, "->", len(used), "pool", len(pool), "distinct lemmas", len({lem[l] for l in pool}), flush=True)
    if COUNT: continue
    random.Random(2).shuffle(pool); seen = set(); pool = [l for l in pool if not (lem[l].lower() in seen or seen.add(lem[l].lower()))]  # one entry per lemma
    k = min(NS, len(pool) // SIZE); d = d[d.cell.isin(cells)]
    for i in range(k):
        s = set(pool[i * SIZE:(i + 1) * SIZE]); t = d[d.lexeme.isin(s)].copy(); assert len(t) == SIZE * 15
        package(f"{OUT}/snd_{name}_{i+1}", f"snd-{name}-{i+1}", t, "phon_form")
        if spell: t["sp"] = t.orth_form.str.lower().map(lambda w: " ".join(w)); package(f"{OUT}/spl_{name}_{i+1}", f"spl-{name}-{i+1}", t, "sp")
