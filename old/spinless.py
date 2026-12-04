"""Spinless (zero angular potential) LP benchmark.

Setting z = w in the factorized crossing equation gives
    sum d e^{z/2} exp(-2 pi E e^z) + vacuum  is invariant under z -> -z,
which depends only on E = Delta - a.  Odd z-derivatives at 0 give the
spinless (HKS-type) derivative bootstrap.  The spinless problem allows any
E >= g, including E < 0 (twist below a/2), unless `twist_floor` is given.
"""
from fractions import Fraction
from math import comb

import numpy as np
from flint import arb, arb_poly, ctx
from scipy.optimize import linprog


def bell_polys_spinless(N):
    """d^m/dz^m exp(z/2 - X e^z) at 0 = e^{-X} Q_m(X)."""
    def fder(k):
        return [Fraction(1, 2), Fraction(-1)] if k == 1 else [Fraction(0), Fraction(-1)]

    def mul(p, q):
        r = [Fraction(0)] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            for j, qj in enumerate(q):
                r[i + j] += pi * qj
        return r

    def add(p, q):
        n = max(len(p), len(q))
        return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]

    Q = [[Fraction(1)]]
    for m in range(N):
        acc = [Fraction(0)]
        for k in range(m + 1):
            acc = add(acc, [comb(m, k) * t for t in mul(fder(k + 1), Q[m - k])])
        Q.append(acc)
    return Q


class SpinlessLP:
    def __init__(self, a, N, Emax=None, prec=400, de=0.02):
        ctx.prec = prec
        self.a = float(a)
        self.N = N
        self.odd = list(range(1, N + 1, 2))
        Q = bell_polys_spinless(N)
        self.Q = [arb_poly([arb(c.numerator) / c.denominator for c in Q[m]]) for m in self.odd]
        self.Emax = Emax or 40.0 * (self.a + N + 10)
        self.de = de
        # vacuum: q^{-a/2}(1-q) on both sides -> exp(z/2) [e^{2 pi a e^z/...}] expanded:
        # (G_{-a/2} - G_{1-a/2})^2 = G2_{-a} - 2 G2_{1-a} + G2_{2-a}, with G2_E = exp(z/2 - 2 pi E e^z)
        pi = arb.pi()
        A = arb(a)
        terms = [(arb(1), -A), (arb(-2), 1 - A), (arb(1), 2 - A)]
        v = [sum((cf * (-(2 * pi * E)).exp() * q(2 * pi * E) for cf, E in terms), arb(0)) for q in self.Q]
        s = max(abs(x.mid()) for x in v)
        self.vac = np.array([float((x / s).mid()) for x in v])

    def row(self, E):
        X = 2 * arb.pi() * arb(E)
        v = [q(X) for q in self.Q]
        s = max(abs(x.mid()) for x in v)
        return np.array([float((x / s).mid()) for x in v])

    def grid(self, g, refine=1):
        top = g + max(6.0, 1.5 * self.a + self.N)
        lin = np.arange(g, top, self.de / refine)
        log = np.geomspace(top, max(self.Emax, 2 * top), 80 * refine)
        return np.concatenate([lin, log])

    def solve(self, g, tol=1e-9, rounds=6):
        A = np.array([self.row(E) for E in self.grid(g)])
        cs = 1.0 / np.maximum(np.max(np.abs(A), axis=0), 1e-300)
        F = None
        for _ in range(rounds):
            res = linprog(-self.vac * cs, A_ub=-A * cs, b_ub=np.zeros(len(A)),
                          bounds=[(-1, 1)] * len(self.odd), method="highs")
            obj, al = -res.fun, res.x
            if obj <= tol:
                return False, obj, al, cs
            if F is None:
                F = np.array([self.row(E) for E in self.grid(g, 3)]) * cs
            vals = F @ al
            bad = np.where(vals < -1e-10 * (np.abs(F) @ np.abs(al)))[0]
            if len(bad) == 0:
                return True, obj, al, cs
            A = np.vstack([A, F[bad[np.argsort(vals[bad])][:200]] / cs])
        return True, obj, al, cs

    def max_gap(self, lo=None, hi=None, tol=1e-5):
        lo = -self.a if lo is None else lo
        hi = 0.5 * self.a + 3 if hi is None else hi
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if self.solve(mid)[0]:
                hi = mid
            else:
                lo = mid
        return hi
