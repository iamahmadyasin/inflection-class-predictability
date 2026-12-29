"""Marks of PLAN.md applied to the two result files. Usage: confirm_stats.py WORD_FAMILIES.csv FAIR.csv OUT_PREFIX CORE_LIST|- """
import sys, numpy as np, pandas as pd
a=pd.read_csv(sys.argv[1]); b=pd.read_csv(sys.argv[2]); P=sys.argv[3]
e=pd.read_csv("/mnt/project-files/brief_05/results/extended/extended_tables.csv")[["table","lang","pos","family","genus","IE","added"]]
d=e.merge(a,on="table").merge(b,on="table",how="left",suffixes=("","_f"))
d["A_cut"]=1-d.E_grp/d.N_exp_grp; d["A_help"]=d.E_grp<d.N_exp_grp-1e-9
d["B_cut"]=1-d.C_fam/d.XF_fam; d["B_help"]=d.C_fam<d.XF_fam-1e-9
d["P_cut"]=1-d.E_fam/d.XF_fam; d["P_help"]=d.E_fam<d.XF_fam-1e-9
d["S_cut"]=1-d.C_std/d.XF_std; d["S_help"]=d.C_std<d.XF_std-1e-9
def ci(q,c,by):
    rng=np.random.default_rng(1); g=[z[c].values for _,z in q.groupby(by)]
    return np.nanpercentile([np.nanmedian(np.concatenate([g[i] for i in rng.integers(0,len(g),len(g))])) for _ in range(2000)],[2.5,97.5]).round(3) if len(g)>1 else [np.nan]*2
R=[]
for s,q in [("PRIMARY core",d[~d.added]),("added",d[d.added]),("all",d),("Indo-European",d[d.IE]),("Uralic",d[d.family=="Uralic"]),("Turkic",d[d.family=="Turkic"]),("other families",d[~d.family.isin(["Indo-European","Uralic","Turkic"])]),("nouns",d[d.pos=="N"]),("verbs",d[d.pos=="V"])]:
    if not len(q): continue
    for t,l in [("A","A stem vs stricter shuffle"),("B","B stem added to fair ending-only guesser"),("P","(secondary) paper's classifier vs fair ending-only"),("S","(secondary) B with ordinary folds")]:
        h=q[f"{t}_help"]; m=q[f"{t}_cut"].median(); R.append(dict(sample=s,test=l,tables=len(q),helps=int(h.sum()),share=round(h.mean(),3),median_cut=round(m,3),ci_lang=ci(q,f"{t}_cut","lang"),ci_genus=ci(q,f"{t}_cut","genus"),marks_met=bool(h.mean()>=.75 and m>=.10)))
R=pd.DataFrame(R); pd.set_option("display.width",250); print(R.to_string()); R.to_csv(P+"_summary.csv",index=False); d.to_csv(P+"_tables.csv",index=False)
print(d[["E_grp","N_exp_grp","XF_fam","C_fam","E_fam"]].median().round(3).to_dict())
