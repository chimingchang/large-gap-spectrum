"""Smallest atom range L (atoms on [T, T+L]) for which the inserted-level LP is feasible at given (a, T).
usage: python scan.py label a T Lstart Lmax      (a, T rationals).  Appends to scan_results.jsonl."""
import sys, json, time
from fractions import Fraction as Fr
from drive import *
from pure import minratio

def clusters(xs, tol=0.16):
    n=0; last=None
    for x in sorted(xs):
        if last is None or x-last>tol: n+=1
        last=x
    return n

label=sys.argv[1]; a=Fr(sys.argv[2]); T=Fr(sys.argv[3]); L0=int(sys.argv[4]); Lmax=int(sys.argv[5])
out=open("scan_results.jsonl","a")
def rec(**kw):
    kw.update(label=label,a=str(a),T=str(T)); out.write(json.dumps(kw)+"\n"); out.flush(); print(kw,flush=True)
ctx.prec=int(300+100*float(T))
m0=minratio(toarb(a),toarb(T))[0]
rec(L=0,margin=m0,levels=0)
if m0>0: sys.exit()
res={}
def run1(L):
    t0=time.time()
    b=refine_solve(a,T,Fr(L),target=0.0,verbose=False)
    res[L]=b["margin"]
    rec(L=L,margin=b["margin"],levels=clusters(b["atoms_f"]),top=max(b["atoms_f"]),sec=round(time.time()-t0))
    if b["margin"]>0:
        json.dump(b,open(f"certs/scan_{label}_L{L}.json","w"),indent=0)
    return b["margin"]>0
L=L0
if run1(L):
    while L>1 and run1(L-1): L-=1
else:
    while L<Lmax:
        L+=1
        if run1(L): break
