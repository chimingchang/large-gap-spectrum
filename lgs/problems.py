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
    """U_c^R: integer spin, E >= max(gap, |J|), parity-symmetric functionals."""

    def __init__(self, a, N, jmax):
        assert N % 2 == 1
        self.a = _a(a)
        self.N = N
        self.jmax = jmax
        self.side = Side(N, fmpq(1, 4))
        self.idx = [(m, s - m) for s in range(1, N + 1, 2) for m in range(0, (s + 1) // 2)]
        self.n = len(self.idx)
        self._shift_cache = {}

    def branches(self, g=None):
        return list(range(self.jmax + 1)) + ["inf"]

    def domain(self, J, g):
        """(lowest allowed parameter, highest or None, lower end moves with the gap?)."""
        if J == "inf":
            return arb(0), arb(1), False
        g = g if isinstance(g, arb) else arb(g)
        if g > J:
            return g, None, True
        return arb(J), None, False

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

    def _sides(self, J, E, der=0):
        pi = arb.pi()
        E = _a(E)
        xl, xr = pi * (E + J), pi * (E - J)
        out = [(self.side.vals(xl), self.side.vals(xr))]
        if der >= 1:
            out.append((self.side.dvals(xl), self.side.dvals(xr)))
        if der >= 2:
            d2 = [p.derivative() for p in self.side.dP]
            out.append(([p(xl) for p in d2], [p(xr) for p in d2]))
        return out

    def col(self, J, E):
        if J == "inf":
            return self._inf(E, 0)
        (L, R), = self._sides(J, E)
        return [L[m] * R[n] + L[n] * R[m] for m, n in self.idx]

    def dcol(self, J, E):
        if J == "inf":
            return self._inf(E, 1)
        (L, R), (dL, dR) = self._sides(J, E, 1)
        pi = arb.pi()
        return [pi * (dL[m] * R[n] + L[m] * dR[n] + dL[n] * R[m] + L[n] * dR[m]) for m, n in self.idx]

    def ddcol(self, J, E):
        if J == "inf":
            return self._inf(E, 2)
        (L, R), (dL, dR), (d2L, d2R) = self._sides(J, E, 2)
        pi2 = arb.pi() ** 2
        return [pi2 * (d2L[m] * R[n] + 2 * dL[m] * dR[n] + L[m] * d2R[n]
                       + d2L[n] * R[m] + 2 * dL[n] * dR[m] + L[n] * d2R[m]) for m, n in self.idx]

    def vac(self):
        pi = arb.pi()
        x0 = -pi * self.a
        p0, p1 = self.side.vals(x0), self.side.vals(x0 + 2 * pi)
        e = (-2 * pi).exp()
        W = [p0[m] - e * p1[m] for m in range(self.N + 1)]
        return [2 * W[m] * W[n] for m, n in self.idx]

    def fpoly(self, alpha, J):
        """sum_k alpha_k col_k(J, E) as a polynomial in E."""
        if J == "inf":
            cs = [arb(0)] * (self.N + 1)
            for k, (m, n) in enumerate(self.idx):
                if m + n == self.N:
                    cs[m] -= alpha[k]
                    cs[n] -= alpha[k]
            return arb_poly(cs)
        if J not in self._shift_cache:
            pi = arb.pi()
            self._shift_cache[J] = (self.side.shifted(pi, pi * J), self.side.shifted(pi, -pi * J))
        A, B = self._shift_cache[J]
        zero = arb_poly([0])
        rowL = [zero] * (self.N + 1)   # sum_n alpha_mn B_n, to multiply A_m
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
