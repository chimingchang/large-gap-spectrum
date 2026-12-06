"""Pure band clearing: critical T, slack at McMorrow's certified T, smallest eigenvalue mu of 1+P_T K P_T."""
import sys, math
from core import *
import mpmath as mp

def minratio(a, T, n=None, prec=None, W=3.0, npts=600):
    Tf=float(T)
    C=Clear(a,T,n=n or int(50+14*Tf),prec=prec or int(200+60*Tf)); C.solve([])
    ts=[C.T+arb(W)*(arb(k)/npts)**2 for k in range(npts+1)]
    R=C.sigma(ts)
    v=[float(R[k,0]/rho0(ts[k],C.a)) for k in range(len(ts))]
    i=min(range(len(v)),key=lambda k:v[k])
    return v[i], float(ts[i])

def mu(T, n=70, dps=60):
    ctx.prec=int(dps*3.33)+20; mp.mp.dps=dps
    T=arb(T) if not isinstance(T,arb) else T
    t=[];w=[]
    for k in range(n):
        x,wk=arb.legendre_p_root(n,k,weight=True); t.append(T*(x+1)/2); w.append(wk*T/2)
    A=mp.zeros(n,n)
    for i in range(n):
        for j in range(n):
            A[i,j]=mp.mpf((kern(t[i],t[j])*(w[i]*w[j]).sqrt()).str(dps,radius=False))
        A[i,i]+=1
    return mp.eigsy(A,eigvals_only=True)[0]

if __name__=="__main__":
    for c,th_cert in ((64,arb(29)/4),(128,arb(35)/4),(256,arb(11))):
        a=arb(c-1)/12
        twopi=2*arb.pi()
        print("c",c,"certified theta",float(th_cert),"slack(min sigma/rhoC), argmin t:",minratio(a,th_cert/twopi), "mu:",mp.nstr(mu(th_cert/twopi),8),flush=True)
        lo,hi=float(th_cert),float(th_cert)+2
        for _ in range(22):
            m=(lo+hi)/2
            if minratio(a,arb(m)/twopi,npts=300)[0]>0: lo=m
            else: hi=m
        print("   critical theta=2 pi T:",lo,"T:",lo/(2*math.pi), "share of t1inf:", lo/(2*math.pi)/{64:2.8366,128:4.7767,256:8.4748}[c],flush=True)
