"""Rebuild of the fresh-word draw (draw.py, PLAN.md of 29 Dec): seed 2, 500 complete lexemes outside the paper's sample."""
import sys,os,random as R,pandas as pd
src=open(sys.argv[4]).read(); um,out,tmp=sys.argv[1:4]
key="samp = random.sample(complete, min(N_LEX, len(complete)))"; assert key in src and "random.seed(1)" in src
def FRESH(lang,pos,complete,samp,core,lex):
    rest=sorted(set(complete)-set(samp))
    if len(complete)>=1000:
        f=R.Random(2).sample(rest,500); assert not set(f)&set(samp)
        pd.DataFrame([(l,c,lex[l][c]) for l in f for c in core],columns=["lexeme","cell","form"]).to_csv(f"{out}/{lang}_{pos}.tsv",sep="\t",index=False)
os.makedirs(out,exist_ok=True); os.makedirs(tmp,exist_ok=True); sys.argv=["x",um,tmp]
exec(compile(src.replace(key,key+"; FRESH(lang,pos,complete,samp,core,lex)"),"prep","exec"))
