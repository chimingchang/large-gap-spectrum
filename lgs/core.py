"""Crossing vectors for the modular bootstrap of the class U_c^R (real multiplicities).

Conventions (Atlas problem 59):  c_L = c_R = c,  a = (c-1)/12,
    e_L = h - a/2,  e_R = hbar - a/2,  E = e_L + e_R = Delta - a,  J = e_L - e_R.
Nonvacuum primaries of U_c have e_L, e_R >= 0 (E >= |J|) and integer J.

Reduced partition function, tau and taubar independent, tau = i e^z, -taubar = i e^w:
    Zhat = sum_states d * G_{e_L}(z) G_{e_R}(w)  +  V(z) V(w),
    G_e(z) = exp(z/4 - 2 pi e e^z),   V = G_{-a/2} - G_{1-a/2},
and modular S is (z, w) -> (-z, -w).  Derivatives at z = w = 0:
    d^m G_e / dz^m (0) = e^{-x} P_m(x),   x = 2 pi e,
with P_m polynomials of degree m with rational coefficients.

Crossing equations: for every (m, n) with m + n odd,
    sum d e^{-2 pi E} P_m(x_L) P_n(x_R) + e^{2 pi a} W_m W_n = 0,
    W_m = P_m(-pi a) - e^{-2 pi} P_m(2 pi - pi a).
We use parity-symmetric combinations (m, n) + (n, m), m < n.  A primal weight D at
(E, J >= 0) then stands for the total multiplicity of spins +J and -J (for J > 0), and
    d = D * exp(2 pi (E + a)).

The spinless problem (z = w) uses the same code with weight 1/2:
    exp(z/2 - X e^z), X = 2 pi E,  vacuum  G_{-a} - 2 G_{1-a} + G_{2-a}.
"""
from flint import arb, arb_poly, arb_mat, fmpq, fmpq_poly, ctx


def set_prec(bits):
    ctx.prec = bits


def bell_polys(N, w):
    """P_m(x), m = 0..N, with d^m/dz^m exp(w z - x e^z) at 0 = e^{-x} P_m(x).

    Recursion from G' = (w - x e^z) G:  P_{m+1} = w P_m - x sum_k C(m,k) P_k."""
    w = fmpq(w.numerator, w.denominator) if not isinstance(w, fmpq) else w
    x = fmpq_poly([0, 1])
    P = [fmpq_poly([1])]
    binom = [1]
    for m in range(N):
        s = fmpq_poly([0])
        for k in range(m + 1):
            s += binom[k] * P[k]
        P.append(w * P[m] - x * s)
        binom = [1] + [binom[i] + binom[i + 1] for i in range(m)] + [1]
    return P


def to_arb_poly(p):
    return arb_poly([arb(c.p) / arb(c.q) for c in p.coeffs()])


class Side:
    """One chiral half: evaluates P_m and P_m' for m = 0..N."""

    def __init__(self, N, w):
        self.N = N
        self.Pq = bell_polys(N, w)
        self.refresh()

    def refresh(self):
        self.P = [to_arb_poly(p) for p in self.Pq]
        self.dP = [p.derivative() for p in self.P]

    def vals(self, x):
        return [p(x) for p in self.P]

    def dvals(self, x):
        return [p(x) for p in self.dP]

    def shifted(self, scale, shift):
        """Polynomials P_m(scale * t + shift) in t."""
        lin = arb_poly([shift, scale])
        return [p(lin) for p in self.P]
