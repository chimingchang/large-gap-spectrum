"""Problem definitions: spinning U_c^R problem and the spinless benchmark.

A problem exposes
    n                      number of crossing equations
    branches(g)            list of branch labels (spins) to impose
    emin(br, g)            lowest allowed E on a branch for gap g
    col(br, E), dcol(br, E), ddcol(br, E)   crossing column and E-derivatives (lists of arb)
    vac()                  vacuum column
    fpoly(alpha, br)       the functional on a branch as an arb_poly in E
All columns omit the positive factor exp(-2 pi E) (states) / exp(2 pi a) (vacuum), so a
primal weight D corresponds to the multiplicity d = D exp(2 pi (E + a)).
"""
from fractions import Fraction

from flint import arb, arb_poly, fmpq

from .core import Side


def _a(x):
    if isinstance(x, arb):
        return x
    if isinstance(x, Fraction):
        return arb(x.numerator) / arb(x.denominator)
    if isinstance(x, str):
        return arb(x)
    return arb(x)


class Spinning:
    """U_c^R: integer spin, E >= max(gap, |J|), parity-symmetric functionals.

    Branches:
      J = 0..jmax        integer spins, parameter E >= max(g, J)
      ('tail', k)        k = 0..N: Taylor coefficient in the left-moving weight,
                         col_k = (1/k!) d^k/dx_L^k col at spin J0 = jmax + 1, parameter
                         E >= J0 (x_R = pi (E - J0)).  Nonnegativity of the functional
                         on all of them is a sufficient condition for nonnegativity at
                         every real spin >= J0, so the functional is valid for *all*
                         integer spins, not only J <= jmax.
      ('tinf', k)        the E -> infinity limit direction of ('tail', k)
      'inf'              limit directions x_R / x_L = s in [0, 1] at infinite weight
    Everything beyond the integer-spin branches only restricts the functional, so the
    resulting gap is always a valid upper bound for the truncated problem.
    """

    def __init__(self, a, N, jmax, tail=True, Q=None):
        """Q (even, optional): keep only the functionals d_u^p d_v^q with p odd, q even,
        p + q <= N and q <= Q, where u = (z + w)/2, v = (z - w)/2.  Q = 0 is the spinless
        problem; Q >= N - 1 (or None) is the full parity-even set."""
        assert N % 2 == 1
        self.a = _a(a)
        self.N = N
        self.jmax = jmax
        self.tail = tail
        # beyond this E a sign change of the functional on a branch whose limit
        # direction is in the support is recorded, not repaired (see certify)
        self.far_cap = 50.0 * (jmax + 1)
        self.side = Side(N, fmpq(1, 4))
        self.idx = [(m, s - m) for s in range(1, N + 1, 2) for m in range(0, (s + 1) // 2)]
        self.nfull = len(self.idx)
        self.Q = Q
        if Q is None or Q >= N - 1:
            self.T = None
            self.n = self.nfull
        else:
            from flint import fmpz_poly
            pos = {mn: k for k, mn in enumerate(self.idx)}
            self.T = []
            self.pq = []
            for q in range(0, Q + 1, 2):
                for pp in range(1, N - q + 1, 2):
                    s = pp + q
                    poly = fmpz_poly([1, 1]) ** pp * fmpz_poly([-1, 1]) ** q   # (x+1)^p (x-1)^q, y = 1
                    cs = poly.coeffs()
                    cs += [0] * (s + 1 - len(cs))
                    self.T.append([(pos[(m, s - m)], arb(int(cs[m]))) for m in range(0, (s + 1) // 2) if cs[m] != 0])
                    self.pq.append((pp, q))
            self.n = len(self.T)
        self._shift_cache = {}
        self._der = {0: self.side.P}
        self._fac = [arb(1)]
        for k in range(1, N + 3):
            self._fac.append(self._fac[-1] * k)

    def _dpolys(self, k):
        while k not in self._der:
            j = max(self._der)
            self._der[j + 1] = [q.derivative() for q in self._der[j]]
        return self._der[k]

    def branches(self, g=None):
        out = list(range(self.jmax + 1))
        if self.tail:
            out += [("tail", k) for k in range(self.N + 1)]
            out += [("tinf", k) for k in range(1, self.N)]
        return out + ["inf"]

    def domain(self, br, g):
        """(lowest allowed parameter, highest or None, lower end moves with the gap?)."""
        if br == "inf":
            return arb(0), arb(1), False
        if isinstance(br, tuple):
            if br[0] == "tinf":
                return arb(0), arb(0), False
            return arb(self.jmax + 1), None, False
        g = g if isinstance(g, arb) else arb(g)
        if g > br:
            return g, None, True
        return arb(br), None, False

    def emin(self, J, g):
        return self.domain(J, g)[0]

    def _inf(self, s, der):
        s = _a(s)
        out = []
        for m, n in self.idx:
            if m + n != self.N:
                out.append(arb(0))
            elif der == 0:
                out.append(-(s ** m + s ** n))
            elif der == 1:
                out.append(-((m * s ** (m - 1) if m else arb(0)) + n * s ** (n - 1)))
            else:
                out.append(-((m * (m - 1) * s ** (m - 2) if m > 1 else arb(0)) + n * (n - 1) * s ** (n - 2)))
        return out

    def _tinf(self, k):
        from math import comb
        return [arb(-(comb(m, k) + comb(n, k))) if m + n == self.N else arb(0) for m, n in self.idx]

    def _split(self, br):
        """(spin of the base point, order k of the x_L derivative)."""
        if isinstance(br, tuple):
            return self.jmax + 1, br[1]
        return br, 0

    def _gen(self, br, E, der):
        """E-derivative `der` of the column on a spin or tail branch."""
        J, k = self._split(br)
        pi = arb.pi()
        E = _a(E)
        xl, xr = pi * (E + J), pi * (E - J)
        Ls = [[q(xl) for q in self._dpolys(k + i)] for i in range(der + 1)]
        Rs = [[q(xr) for q in self._dpolys(i)] for i in range(der + 1)]
        binom = [[1], [1, 1], [1, 2, 1]][der]
        f = pi ** der / self._fac[k]
        out = []
        for m, n in self.idx:
            s = arb(0)
            for i in range(der + 1):
                s += binom[i] * (Ls[i][m] * Rs[der - i][n] + Ls[i][n] * Rs[der - i][m])
            out.append(f * s)
        return out

    def _tr(self, v):
        if self.T is None:
            return v
        return [sum((c * v[k] for k, c in row), arb(0)) for row in self.T]

    def _trT(self, alpha):
        if self.T is None:
            return alpha
        out = [arb(0)] * self.nfull
        for a_, row in zip(alpha, self.T):
            for k, c in row:
                out[k] += a_ * c
        return out

    def col(self, br, E):
        if br == "inf":
            return self._tr(self._inf(E, 0))
        if isinstance(br, tuple) and br[0] == "tinf":
            return self._tr(self._tinf(br[1]))
        return self._tr(self._gen(br, E, 0))

    def dcol(self, br, E):
        if br == "inf":
            return self._tr(self._inf(E, 1))
        if isinstance(br, tuple) and br[0] == "tinf":
            return [arb(0)] * self.n
        return self._tr(self._gen(br, E, 1))

    def ddcol(self, br, E):
        if br == "inf":
            return self._tr(self._inf(E, 2))
        if isinstance(br, tuple) and br[0] == "tinf":
            return [arb(0)] * self.n
        return self._tr(self._gen(br, E, 2))

    def vac(self):
        pi = arb.pi()
        x0 = -pi * self.a
        p0, p1 = self.side.vals(x0), self.side.vals(x0 + 2 * pi)
        e = (-2 * pi).exp()
        W = [p0[m] - e * p1[m] for m in range(self.N + 1)]
        return self._tr([2 * W[m] * W[n] for m, n in self.idx])

    def fpoly(self, alpha, br):
        """sum_k alpha_k col_k(br, E) as a polynomial in E."""
        alpha = self._trT(alpha)
        if br == "inf":
            cs = [arb(0)] * (self.N + 1)
            for k, (m, n) in enumerate(self.idx):
                if m + n == self.N:
                    cs[m] -= alpha[k]
                    cs[n] -= alpha[k]
            return arb_poly(cs)
        if isinstance(br, tuple) and br[0] == "tinf":
            return arb_poly([sum((a * c for a, c in zip(alpha, self._tinf(br[1]))), arb(0))])
        J, kd = self._split(br)
        key = (J, kd)
        if key not in self._shift_cache:
            pi = arb.pi()
            lin_l = arb_poly([pi * J, pi])
            lin_r = arb_poly([-pi * J, pi])
            A = [q(lin_l) * (1 / self._fac[kd]) for q in self._dpolys(kd)]
            if (J, 0, "R") not in self._shift_cache:
                self._shift_cache[(J, 0, "R")] = [q(lin_r) for q in self.side.P]
            self._shift_cache[key] = (A, self._shift_cache[(J, 0, "R")])
        A, B = self._shift_cache[key]
        zero = arb_poly([0])
        rowL = [zero] * (self.N + 1)
        rowR = [zero] * (self.N + 1)
        for k, (m, n) in enumerate(self.idx):
            rowL[m] = rowL[m] + alpha[k] * B[n]
            rowR[m] = rowR[m] + alpha[k] * A[n]
        out = zero
        for m in range(self.N + 1):
            out = out + A[m] * rowL[m] + B[m] * rowR[m]
        return out


class Spinless:
    """Spinless modular bootstrap for Virasoro primaries: E = Delta - a >= gap (any sign)."""

    def __init__(self, a, N):
        assert N % 2 == 1
        self.a = _a(a)
        self.N = N
        self.side = Side(N, fmpq(1, 2))
        self.idx = list(range(1, N + 1, 2))
        self.n = len(self.idx)
        self._sh = None

    def branches(self, g=None):
        return [0, "inf"]

    def domain(self, br, g):
        if br == "inf":
            return arb(0), arb(0), False
        return (g if isinstance(g, arb) else arb(g)), None, True

    def emin(self, br, g):
        return self.domain(br, g)[0]

    def _inf(self):
        return [arb(-1 if m == self.N else 0) for m in self.idx]

    def col(self, br, E):
        if br == "inf":
            return self._inf()
        v = self.side.vals(2 * arb.pi() * _a(E))
        return [v[m] for m in self.idx]

    def dcol(self, br, E):
        if br == "inf":
            return [arb(0)] * self.n
        v = self.side.dvals(2 * arb.pi() * _a(E))
        return [2 * arb.pi() * v[m] for m in self.idx]

    def ddcol(self, br, E):
        if br == "inf":
            return [arb(0)] * self.n
        x = 2 * arb.pi() * _a(E)
        c = 4 * arb.pi() ** 2
        return [c * self.side.dP[m].derivative()(x) for m in self.idx]

    def vac(self):
        pi = arb.pi()
        x0 = -2 * pi * self.a
        p0, p1, p2 = (self.side.vals(x0 + 2 * pi * k) for k in range(3))
        e = (-2 * pi).exp()
        return [p0[m] - 2 * e * p1[m] + e * e * p2[m] for m in self.idx]

    def fpoly(self, alpha, br):
        if br == "inf":
            return arb_poly([-alpha[-1]])
        if self._sh is None:
            self._sh = self.side.shifted(2 * arb.pi(), arb(0))
        out = arb_poly([0])
        for k, m in enumerate(self.idx):
            out = out + alpha[k] * self._sh[m]
        return out
