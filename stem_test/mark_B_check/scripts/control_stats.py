"""Applies NOTE.md. Usage: control_stats.py SCORES_DIR EXTENDED_TABLES.csv PUBLISHED_fresh_fair.csv OUT_DIR"""
import glob, sys, numpy as np, pandas as pd
D, EXT, PUB, OUT = sys.argv[1:5]; pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 100)
e = pd.read_csv(EXT)[["table", "lang", "pos", "family", "genus", "IE", "added"]]; pub = pd.read_csv(PUB); R = []
for f in sorted(glob.glob(f"{D}/*.npz")):
    z = np.load(f); r = dict(table=f.split("/")[-1][:-4], words=len(z["n"]), other_ending=float(z["wrong"]))
    c = pd.factorize(z["tail"])[0]; m = c.max() + 1; W = np.random.default_rng(1).multinomial(m, np.ones(m) / m, size=2000)
    for g in "BST":
        t = {k: z[f"{g}_{k}"] for k in ("x", "c", "sx", "sc")}; r |= {f"{g}_{k}": v.sum() / z["n"].sum() for k, v in t.items()}
        with np.errstate(all="ignore"):
            b = {k: W @ np.bincount(c, weights=v, minlength=m) for k, v in t.items()}; q = lambda a, b: 1 - a / b
            r[f"{g}_cut"] = q(t["c"].sum(), t["x"].sum()); r[f"{g}_ctrl"] = q(t["sc"].sum(), t["sx"].sum()); r[f"{g}_net"] = r[f"{g}_cut"] - max(r[f"{g}_ctrl"], 0)
            nb = q(b["c"], b["x"]) - np.maximum(q(b["sc"], b["sx"]), 0); r[f"{g}_net_lo"], r[f"{g}_net_hi"] = np.nanpercentile(nb, [2.5, 97.5]) if np.isfinite(r[f"{g}_cut"]) else (np.nan, np.nan)
            r[f"{g}_vs_sh"] = q(t["c"].sum(), t["sc"].sum())
    R.append(r)
d = e.merge(pd.DataFrame(R), on="table").merge(pub[["table", "XF_fam", "C_fam"]], on="table", how="left"); d["rebuild_diff"] = np.maximum((d.B_x - d.XF_fam).abs(), (d.B_c - d.C_fam).abs()); d.to_csv(f"{OUT}/control_by_table.csv", index=False)
print("tables", len(d), "largest difference from the published errors", d.rebuild_diff.max(), "| tables off by more than 1e-6:", list(d.table[d.rebuild_diff > 1e-6]))
print(d[["table", "family", "added", "other_ending", "B_cut", "B_ctrl", "B_net", "B_net_lo", "B_net_hi", "B_vs_sh", "S_cut", "S_ctrl", "S_net", "T_cut", "T_ctrl", "T_net"]].round(3).to_string())
def ci(q, c, by="lang"):
    g = [z[c].values for _, z in q.groupby(by)]; rng = np.random.default_rng(1)
    return np.nanpercentile([np.nanmedian(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(2000)], [2.5, 97.5]).round(3) if len(g) > 1 else None
S = []; core = d[~d.added]
for lab, q in [("PRIMARY 37", core), ("added 13", d[d.added]), ("all 50", d), ("Indo-European", d[d.IE]), ("Uralic", d[d.family == "Uralic"]), ("Turkic", d[d.family == "Turkic"]), ("other families", d[~d.family.isin(["Indo-European", "Uralic", "Turkic"])]), ("primary Indo-European", core[core.IE]), ("primary Uralic", core[core.family == "Uralic"])]:
    for g in "BST":
        S.append(dict(sample=lab, guesser=g, tables=len(q), real_helps=int((q[f"{g}_c"] < q[f"{g}_x"] - 1e-9).sum()), real_cut=q[f"{g}_cut"].median(), control=q[f"{g}_ctrl"].median(), control_ci=ci(q, f"{g}_ctrl"), control_above_10=int((q[f"{g}_ctrl"] > .10).sum()), control_above_0=int((q[f"{g}_ctrl"] > 1e-9).sum()),
                      net_helps=int((q[f"{g}_net"] > 1e-9).sum()), net_share=(q[f"{g}_net"] > 1e-9).mean(), net_cut=q[f"{g}_net"].median(), net_ci=ci(q, f"{g}_net"), vs_shuffled=q[f"{g}_vs_sh"].median()))
S = pd.DataFrame(S); S.to_csv(f"{OUT}/control_summary.csv", index=False); print(S.round(3).to_string())
p = S[(S["sample"] == "PRIMARY 37")].set_index("guesser"); b = p.loc["B"]
v = "REST ON A" if b.net_share < .75 or b.net_cut < .10 else "17% STANDS" if b.control <= .02 and b.real_cut - b.net_cut <= .02 else "QUOTE A LOWER NUMBER"
print("Reading for B:", v); [print(f"Guesser {g}: free of the fault?", bool(p.loc[g].control <= .02 and p.loc[g].control_above_10 <= 3), "| would meet the 75% / 10% marks on its real cut:", bool(p.loc[g].real_helps / 37 >= .75 and p.loc[g].real_cut >= .10)) for g in "BST"]
