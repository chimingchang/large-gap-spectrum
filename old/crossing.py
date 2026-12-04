"""Derivative crossing vectors for the spinning modular bootstrap in U_c^R.

Conventions (Atlas problem 59): c_L = c_R = c, a = (c-1)/12,
    e_L = h - a/2 >= 0,  e_R = hbar - a/2 >= 0,
    E = e_L + e_R = Delta - a,  J = e_L - e_R in Z.

With chi_h = q^{h-(c-1)/24}/eta, the modular invariance of Z is equivalent to
S-invariance of
    sum_alpha d_alpha g_{eL}(tau) g_{eR}(-taubar),   g_e(tau) = (-i tau)^{1/4} q^e,
treating tau and taubar as independent.  With tau = i e^z (and -taubar = i e^w)
    g_e = G_e(z) = exp(z/4 - 2 pi e e^z),   S: z -> -z.
The vacuum contributes (G_{-a/2} - G_{1-a/2})(z) * (same)(w).

Crossing: sum d [G_L(z)G_R(w) - G_L(-z)G_R(-w)] = 0.  Taking d^m/dz^m d^n/dw^n at 0
gives nontrivial equations only for m+n odd.  We write
    d^m G_e/dz^m |_0 = e^{-x} P_m(x),   x = 2 pi e,
where P_m has rational coefficients (complete Bell polynomials of f(z) = z/4 - x e^z).
"""
from fractions import Fraction
from math import comb

import mpmath as mp
import numpy as np
from flint import arb, arb_poly, ctx


def bell_polys(N):
    """P_m(x), m = 0..N, as lists of Fractions (coefficients of x^k)."""
    # f'(0) = 1/4 - x ; f^{(k)}(0) = -x for k >= 2
    def fder(k):
        if k == 1:
            return [Fraction(1, 4), Fraction(-1)]
        return [Fraction(0), Fraction(-1)]

    def mul(p, q):
        r = [Fraction(0)] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            if pi:
                for j, qj in enumerate(q):
                    r[i + j] += pi * qj
        return r

    def add(p, q):
        n = max(len(p), len(q))
        return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]

    P = [[Fraction(1)]]
    for m in range(N):
        acc = [Fraction(0)]
        for k in range(m + 1):
            acc = add(acc, [comb(m, k) * t for t in mul(fder(k + 1), P[m - k])])
        P.append(acc)
    return P


def index_set(N):
    """Symmetric functional basis: pairs (m, n), m < n, m + n odd, m + n <= N."""
    return [(m, n) for s in range(1, N + 1, 2) for m in range(0, s // 2 + 1) for n in [s - m] if m < n]


class Crossing:
    def __init__(self, a, N, dps=60):
        self.a = mp.mpf(a)
        self.N = N
        self.dps = dps
        mp.mp.dps = dps
        self.P = bell_polys(N)
        self.Pmp = [[mp.mpf(c.numerator) / c.denominator for c in p] for p in self.P]
        self.idx = index_set(N)

    def _flint_setup(self):
        if not hasattr(self, "_fp"):
            ctx.prec = int(self.dps * 3.33) + 64
            self._fp = [arb_poly([arb(c.numerator) / c.denominator for c in p]) for p in self.P]

    def side_float(self, x):
        """[P_m(x)]/max|P_m(x)| as floats (a positive rescaling), for real x."""
        self._flint_setup()
        xa = arb(x)
        vals = [p(xa) for p in self._fp]
        mags = [abs(v.mid()) for v in vals]
        s = max(mags)
        return np.array([float((v / s).mid()) for v in vals])

    def state_vec_float(self, E, J):
        """Float crossing vector at (E, J), up to a positive factor."""
        pi = arb.pi()
        xL = pi * (arb(E) + J)
        xR = pi * (arb(E) - J)
        pl, pr = self.side_float(xL), self.side_float(xR)
        m = np.array([i for i, _ in self.idx]); n = np.array([j for _, j in self.idx])
        v = pl[m] * pr[n] + pl[n] * pr[m]
        return v / np.max(np.abs(v))

    def pvals(self, x):
        """[P_m(x)] for m = 0..N (mp)."""
        return [mp.polyval(list(reversed(p)), x) for p in self.Pmp]

    def state_vec(self, E, J):
        """Symmetrized crossing vector of a nonvacuum primary at (E, J), up to the
        positive factor e^{-2 pi E}."""
        E = mp.mpf(E)
        xL = mp.pi * (E + J)
        xR = mp.pi * (E - J)
        pl, pr = self.pvals(xL), self.pvals(xR)
        return [pl[m] * pr[n] + pl[n] * pr[m] for (m, n) in self.idx]

    def vac_vec(self):
        """Symmetrized vacuum crossing vector, up to the positive factor e^{2 pi a}."""
        x0 = -mp.pi * self.a
        x1 = 2 * mp.pi - mp.pi * self.a
        p0, p1 = self.pvals(x0), self.pvals(x1)
        v = [p0[m] - mp.exp(-2 * mp.pi) * p1[m] for m in range(self.N + 1)]
        return [2 * v[m] * v[n] for (m, n) in self.idx]


def check_identity(a=2, N=7):
    """Sanity check: the Bell polynomials reproduce numerical derivatives."""
    mp.mp.dps = 40
    P = bell_polys(N)
    e = mp.mpf("0.37")
    x = 2 * mp.pi * e
    G = lambda z: mp.exp(z / 4 - x * mp.exp(z))
    out = []
    for m in range(N + 1):
        num = mp.diff(G, 0, m)
        ana = mp.exp(-x) * mp.polyval([mp.mpf(c.numerator) / c.denominator for c in reversed(P[m])], x)
        out.append(float(abs(num - ana) / (abs(ana) + 1e-30)))
    return out


if __name__ == "__main__":
    print(check_identity())
    print(index_set(7))
