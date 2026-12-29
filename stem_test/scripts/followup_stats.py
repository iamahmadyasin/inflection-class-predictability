import pandas as pd,numpy as np
e=pd.read_csv("/mnt/project-files/brief_05/results/extended/extended_tables.csv")[["table","lang","pos","family","genus","IE","added"]]
for f in ["f1","f2"]:
    d=e.merge(pd.read_csv(f"fresh_{f}.csv"),on="table"); d["cut"]=1-d.E_grp/d.N_exp_grp; d["h"]=d.E_grp<d.N_exp_grp-1e-9
    for s,q in [("PRIMARY",d[~d.added]),("all",d),("IE",d[d.IE]),("Uralic",d[d.family=="Uralic"]),("Turkic",d[d.family=="Turkic"]),("other",d[~d.family.isin(["Indo-European","Uralic","Turkic"])])]:
        r=np.random.default_rng(1); g=[z.cut.values for _,z in q.groupby("lang")]; c=np.nanpercentile([np.nanmedian(np.concatenate([g[i] for i in r.integers(0,len(g),len(g))])) for _ in range(2000)],[2.5,97.5]).round(3)
        print(f.upper(),s,len(q),"helps",q.h.sum(),round(q.h.mean(),3),"cut",round(q.cut.median(),3),c,"E",round(q.E_grp.median(),3),"N",round(q.N_exp_grp.median(),3), "marks met" if q.h.mean()>=.75 and q.cut.median()>=.1 else "NOT met", ("patterns %.1f->%.1f"%(q.pat_before.median(),q.pat_after.median())) if f=="f1" else "")
    if f=="f1": print(d[d.family=="Turkic"][["table","pat_before","pat_after","E_grp","N_exp_grp","cut"]].round(3).to_string())
