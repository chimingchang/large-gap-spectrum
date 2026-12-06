import sys, time, json
import numpy as np
from core import *
import mplp

def build_mp(a, T, atoms, W=4.0, npts=1000, n=None, prec=None, extra=()):
    """returns Clear object, check points (arb), base (list arb), cmat (arb_mat npts x K) with
    rows normalised by rho0(t_k) and atom column i normalised by rho0(atom_i)."""
    Tf=float(T)
    if prec is None: prec=int(300+80*Tf)
    if n is None: n=int(50+14*Tf)
    C=Clear(a,T,n=n,prec=prec); C.solve(atoms)
    ts=[C.T+arb(W)*(arb(k)/npts)**2 for k in range(npts+1)]+[C.T+arb(W)+arb(k)/4 for k in range(1,161)]+list(extra)
    R=C.sigma(ts)
    r0=[rho0(t,C.a) for t in ts]
    ra=[rho0(x,C.a) for x in C.atoms]
    base=[R[k,0]/r0[k] for k in range(len(ts))]
    cm=arb_mat(len(ts),len(atoms))
    for k in range(len(ts)):
        for i in range(len(atoms)):
            cm[k,i]=R[k,i+1]*ra[i]/r0[k]
    return C,ts,base,cm,ra

def run(a,T,atoms,verbose=False,pstep=8,**kw):
    C,ts,base,cm,ra=build_mp(a,T,atoms,**kw)
    m,om,supp,it=mplp.solve(base,cm,verbose=verbose,pool0=range(0,len(base),pstep))
    return C,ts,m,om,supp,it

if __name__=="__main__":
    a=arb(sys.argv[1]); T=arb(sys.argv[2]); L=float(sys.argv[3]); h=float(sys.argv[4])
    K=int(round(L/h))
    atoms=[T+arb(L)*j/K for j in range(K+1)]
    t0=time.time()
    C,ts,m,om,supp,it=run(a,T,atoms,verbose=True)
    print("T",float(T),"margin",float(m),"pivots",it,"time",time.time()-t0)
    for x,o in zip(atoms,om):
        if o>arb(2)**(-ctx.prec//3): print("  atom",float(x),"w/rho0:",float(o))
    print(" touching points:",[round(float(ts[k]),4) for k in supp])
