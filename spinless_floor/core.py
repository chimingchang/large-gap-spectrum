"""Spinless band clearing with inserted levels (multiprecision, python-flint).

Conventions: a=(c-1)/12, t=Delta-a.  F(x)=int rho(t) e^{-2 pi x t} dt must obey F(1/x)=x F(x).
Self-duality of a measure under the Hankel transform (H f)(t)=int_0^oo 2pi J0(4pi sqrt(t t')) f(t') dt'.
Vacuum: atoms 1,-2,1 at t=-a,-a+1,-a+2; its S-image is rho0(t)=2pi[I0(4pi sqrt(a t))-2 I0(..(a-1)..)+I0(..(a-2)..)].
An atom w*delta(t-t_i) has S-image w*2pi J0(4pi sqrt(t_i t)).
Band clearing on (0,T]: add u+Hu with supp u in [0,T], (1+H_T)u=-source on [0,T].
Density above T: sigma = source + Hu.
"""
import numpy as np
from flint import arb, arb_mat, ctx

def J0s(z2):
    """J0(sqrt(z2)) for arb z2 of either sign."""
    if z2 >= 0:
        return z2.sqrt().bessel_j(0)
    return (-z2).sqrt().bessel_i(0)

def kern(t, tp):
    return 2*arb.pi()*J0s(16*arb.pi()**2*t*tp)

def rho0(t, a):
    return kern(t, -a) - 2*kern(t, -(a-1)) + kern(t, -(a-2))

class Clear:
    def __init__(self, a, T, n=80, prec=400):
        ctx.prec = prec
        self.a = arb(a) if not isinstance(a, arb) else a
        self.T = arb(T) if not isinstance(T, arb) else T
        self.n = n
        self.t = []; self.w = []
        for k in range(n):
            x, w = arb.legendre_p_root(n, k, weight=True)
            self.t.append(self.T*(x+1)/2); self.w.append(w*self.T/2)
        A = arb_mat(n, n)
        for i in range(n):
            for j in range(i, n):
                k = kern(self.t[i], self.t[j])
                A[i, j] = k*self.w[j]; A[j, i] = k*self.w[i]
            A[i, i] += 1
        self.A = A

    def sources(self, atoms):
        """columns: 0 = vacuum image, 1.. = atom images, on the nodes."""
        n = self.n
        S = arb_mat(n, 1+len(atoms))
        for i in range(n):
            S[i, 0] = rho0(self.t[i], self.a)
            for k, ta in enumerate(atoms):
                S[i, k+1] = kern(self.t[i], ta)
        return S

    def solve(self, atoms):
        self.atoms = [arb(x) if not isinstance(x, arb) else x for x in atoms]
        S = self.sources(self.atoms)
        self.U = self.A.solve(-S, algorithm='approx') if hasattr(self.A,'solve') else None
        return self.U

    def sigma(self, ts):
        """density above T at points ts (list of arb): matrix len(ts) x (1+natoms)."""
        n = self.n; m = len(ts)
        G = arb_mat(m, n)
        for k in range(m):
            for j in range(n):
                G[k, j] = kern(ts[k], self.t[j])*self.w[j]
        R = G*self.U
        for k in range(m):
            R[k, 0] += rho0(ts[k], self.a)
            for i, ta in enumerate(self.atoms):
                R[k, i+1] += kern(ts[k], ta)
        return R
