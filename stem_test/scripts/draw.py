"""Draw fresh words: same rules, files, cells as the paper's tables; words = complete lexemes NOT in the paper's
500-word sample; up to 500 per table, seed 2. Usage: draw.py UNIMORPH_DIR OUT_DIR (count only if OUT_DIR is '-')"""
import re, sys, os
src=open("/home/user/repo/src/prep_unimorph.py").read()
um,out=sys.argv[1:3]
tmp="/tmp/orig_"+os.path.basename(um); os.makedirs(tmp,exist_ok=True)
assert "random.seed(1)" in src and "samp = random.sample(complete, min(N_LEX, len(complete)))" in src
src=src.replace("samp = random.sample(complete, min(N_LEX, len(complete)))","samp = random.sample(complete, min(N_LEX, len(complete))); FRESH(lang,pos,complete,samp,core,lex)")
def FRESH(lang,pos,complete,samp,core,lex):
    import random as R, pandas as pd
    rest=sorted(set(complete)-set(samp)); 
    if out!="-" and len(complete)>=1000:
        r=R.Random(2); f=r.sample(rest,500); assert not set(f)&set(samp)
        pd.DataFrame([(l,c,lex[l][c]) for l in f for c in core],columns=["lexeme","cell","form"]).to_csv(f"{out}/{lang}_{pos}.tsv",sep="\t",index=False)
if out!="-": os.makedirs(out,exist_ok=True)
sys.argv=["x",um,tmp]; exec(compile(src,"prep","exec"))
