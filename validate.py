"""Validation of crossing vectors on exactly modular-invariant partition functions."""
import sys
from flint import arb, ctx, fmpz_poly, fmpq
from lgs.core import Side
from lgs.problems import Spinning, Spinless

ctx.prec = 400


def boson(R, N=15, cut=14):
    """c = 1 compact boson at radius R: |tau|^{1/2} |eta|^2 Z = sum G_{pL^2/2} G_{pR^2/2}."""
    side = Side(N, fmpq(1, 4))
    R = arb(R)
    tot = {(m, n): arb(0) for m in range(N + 1) for n in range(N + 1) if (m + n) % 2 == 1 and m + n <= N}
    ref = {k: arb(0) for k in tot}
    for nn in range(-cut, cut + 1):
        for w in range(-cut, cut + 1):
            pl = nn / R + w * R / 2
            pr = nn / R - w * R / 2
            xl, xr = arb.pi() * pl * pl, arb.pi() * pr * pr
            L, Rr = side.vals(xl), side.vals(xr)
            f = (-xl - xr).exp()
            for (m, n) in tot:
                t = f * L[m] * Rr[n]
                tot[(m, n)] += t
                ref[(m, n)] += abs(t)
    return max(float((abs(tot[k]) / ref[k]).upper()) for k in tot)


def e8(N=21, cut=60):
    """c = 8: Z = |E_4/eta^8|^2; one chiral half F = V + sum_h p_h G_{h - a/2} is S-even."""
    # coefficients of E_4 / prod (1-q^k)^7
    e4 = [1] + [240 * sum(d ** 3 for d in range(1, k + 1) if k % d == 0) for k in range(1, cut + 1)]
    ser = e4[:]
    for k in range(1, cut + 1):
        for _ in range(7):
            for i in range(k, cut + 1):
                ser[i] += ser[i - k]
    p = ser[:]
    p[1] += 1   # vacuum character is (1 - q) q^{-a/2}
    a = arb(7) / 12
    side = Side(N, fmpq(1, 4))
    pi = arb.pi()
    x0 = -pi * a
    p0, p1 = side.vals(x0), side.vals(x0 + 2 * pi)
    worst = 0.0
    tot = [(-x0).exp() * (p0[m] - (-2 * pi).exp() * p1[m]) for m in range(N + 1)]
    ref = [abs(t) for t in tot]
    for h in range(1, cut + 1):
        x = 2 * pi * (h - a / 2)
        v = side.vals(x)
        f = (-x).exp() * p[h]
        for m in range(N + 1):
            tot[m] += f * v[m]
            ref[m] += abs(f * v[m])
    return max(float((abs(tot[m]) / ref[m]).upper()) for m in range(1, N + 1, 2)), \
        min(float((abs(tot[m]) / ref[m]).lower()) for m in range(0, N + 1, 2))


def e8_spinning_vac(N=11, cut=40):
    """Same c = 8 function through Spinning.col / Spinning.vac (tests index set, symmetrization, vacuum)."""
    e4 = [1] + [240 * sum(d ** 3 for d in range(1, k + 1) if k % d == 0) for k in range(1, cut + 1)]
    ser = e4[:]
    for k in range(1, cut + 1):
        for _ in range(7):
            for i in range(k, cut + 1):
                ser[i] += ser[i - k]
    p = ser[:]
    p[1] += 1
    a = arb(7) / 12
    P = Spinning(a, N, 0)
    pi = arb.pi()
    tot = [(2 * pi * a).exp() * v for v in P.vac()]
    ref = [abs(t) for t in tot]
    # states (h, hb): h, hb >= 1 nondegenerate; h = 0 or hb = 0 are vacuum-type on one side
    side = P.side
    x0 = -pi * a
    W = [(-x0).exp() * (u - (-2 * pi).exp() * v) for u, v in zip(side.vals(x0), side.vals(x0 + 2 * pi))]
    for h in range(1, cut + 1):
        x = 2 * pi * (h - a / 2)
        vh = [(-x).exp() * t for t in side.vals(x)]
        # current: vacuum on the other side, both orderings
        for k, (m, n) in enumerate(P.idx):
            t = p[h] * 2 * (W[m] * vh[n] + W[n] * vh[m])
            tot[k] += t; ref[k] += abs(t)
        for hb in range(1, h + 1):
            E = (h + hb) - a
            J = h - hb
            f = (-2 * pi * E).exp() * p[h] * p[hb] * (1 if J == 0 else 2)
            c = P.col(J, E)
            for k in range(P.n):
                tot[k] += f * c[k]; ref[k] += abs(f * c[k])
    return max(float((abs(tot[k]) / ref[k]).upper()) for k in range(P.n))


if __name__ == "__main__":
    print("boson R=1.3   max relative crossing residual:", boson("1.3"))
    print("boson R=sqrt2 max relative crossing residual:", boson(arb(2).sqrt()))
    print("E8 chiral: odd residual (should vanish), even (should not):", e8())
    print("E8 through Spinning.col/vac:", e8_spinning_vac())
