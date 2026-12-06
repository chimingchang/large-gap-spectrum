"""Independent check of a candidate certificate (different quadrature size, precision and grid):
min over a fine grid of sigma_w(t)/rho_C(t), t >= T; also reports ball radii."""
import sys, json
from fractions import Fraction as Fr
from core import *
def toarb(q):
    q=Fr(q); return arb(q.numerator)/arb(q.denominator)
def verify(d, npts=6000, far=80.0, dn=17, dprec=300):
    Tf=float(Fr(d["T"])); n=int(60+16*Tf)+dn; prec=d.get('prec',int(400+100*Tf))+dprec
    ctx.prec=prec
    a=toarb(d["a"]); T=toarb(d["T"]); atoms=[toarb(x) for x in d["atoms"]]; om=[arb(o) for o in d["omega"]]
    C=Clear(a,T,n=n,prec=prec); C.solve(atoms)
    W=float(Fr(d["atoms"][-1]))-Tf+4 if atoms else 4.0
    ts=[C.T+arb(W)*(arb(2*k+1)/(2*npts))**2 for k in range(npts)]+[C.T]+[C.T+arb(W)+arb(far)*k/400 for k in range(1,401)]
    R=C.sigma(ts)
    ra=[rho0(x,C.a) for x in C.atoms]
    out=[]; maxrad=0.0
    for k,t in enumerate(ts):
        s=R[k,0]
        for i in range(len(atoms)): s+=R[k,i+1]*ra[i]*om[i]
        v=s/rho0(t,C.a); out.append(float(v)); maxrad=max(maxrad,float(v.rad()))
    i=min(range(len(out)),key=lambda k:out[k])
    return out[i], float(ts[i]), maxrad
if __name__=="__main__":
    d=json.load(open(sys.argv[1]))
    m,t,rad=verify(d)
    print(sys.argv[1],"LP margin",d["margin"],"| verified min sigma/rhoC =",m,"at t =",t,"| max ball radius",rad,"| atoms",len(d["atoms"]))
