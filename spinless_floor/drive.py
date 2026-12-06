"""Inserted-level search at fixed T: LP over atom weights + refinement of candidate positions.
All positions (T, atoms) are exact rationals (Fraction) so that every stage sees the same numbers."""
import sys, time, json
from fractions import Fraction as Fr
from insert import *

def toarb(q):
    return arb(q.numerator)/arb(q.denominator)

def params(Tf):
    return int(60+16*Tf), int(400+100*Tf)     # (n, prec)

def refine_solve(a, T, L, h0=Fr(1,10), rounds=2, cand=None, pad=3, dens=150, verbose=True, target=None):
    """a, T: Fraction.  Returns dict with exact atoms and weights (strings)."""
    Tf=float(T); n,prec=params(Tf); prec+=int(40*float(L if L is not None else max(cand)-T)); ctx.prec=prec
    h=Fr(h0)
    if cand is None:
        cand=[T+h*j for j in range(1,int(L/h)+1)]
    best=None
    for r in range(rounds):
        atoms=[T]+sorted(cand)
        W=float(max(cand)-T)+pad
        t0=time.time()
        C,ts,m,om,supp,it=run(toarb(a),toarb(T),[toarb(x) for x in atoms],W=W,npts=int(dens*W),verbose=verbose,n=n,prec=prec)
        thr=arb(2)**(-ctx.prec//3)
        act=[(x,o) for x,o in zip(atoms,om) if o>thr]
        if verbose: print(f"  T={Tf:.6f} round {r} h={float(h):.5f} cand={len(atoms)} margin={float(m):.6f} active={len(act)} pivots={it} t={time.time()-t0:.0f}s",flush=True)
        if best is None or m>best["m"]:
            best={"m":m,"a":str(a),"T":str(T),"margin":float(m),"atoms":[str(x) for x,_ in act],
                  "omega":[o.str(120,radius=False) for _,o in act],"touch":[float(ts[k]) for k in supp],"prec":prec,
                  "atoms_f":[float(x) for x,_ in act],"omega_f":[float(o) for _,o in act]}
        if target is not None and m>target: break
        h/=2
        cand=sorted(set(x+s*h for x,_ in act for s in (-2,-1,0,1,2) if x+s*h>T))
    best.pop("m")
    return best

if __name__=="__main__":
    a=Fr(sys.argv[1]); T=Fr(sys.argv[2]); L=Fr(sys.argv[3]); h0=Fr(sys.argv[4]) if len(sys.argv)>4 else Fr(1,10)
    tgt=float(sys.argv[5]) if len(sys.argv)>5 else 0.02
    b=refine_solve(a,T,L,h0=h0,target=tgt)
    print("best margin",b["margin"]); print(" atoms",[(round(x,4),float('%.3g'%o)) for x,o in zip(b["atoms_f"],b["omega_f"])]); print(" touch",[round(x,3) for x in b["touch"]])
    json.dump(b,open(f"cert_a{float(a):.4f}_T{float(T):.6f}_L{float(L):.0f}.json","w"),indent=0)
