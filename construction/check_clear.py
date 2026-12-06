"""Modular invariance of the complete F_B^clear (vacuum + cleared continuum above B)."""
import sys, numpy as np
from clear import Clear
import clear

def F_clear(c, tau, Jmax, span, n=160):
    x, y = tau.real, tau.imag
    a, B = c.a, c.B
    q = np.exp(2j * np.pi * tau)
    val = np.sqrt(y) * np.exp(2 * np.pi * a * y) * abs(1 - q) ** 2
    xg, wg = np.polynomial.legendre.leggauss(n)
    for J in range(0, Jmax + 1):
        lo = max(B, J)
        cuts = [lo, lo + span]
        if J == 0:
            cuts = [lo, 2 * B, 3 * B, lo + span]
        tot = 0.0
        for e0, e1 in zip(cuts[:-1], cuts[1:]):
            s0, s1 = np.sqrt(e0 - lo), np.sqrt(e1 - lo)
            s = 0.5 * (s1 - s0) * (xg + 1) + s0; ws = 0.5 * (s1 - s0) * wg
            E = lo + s * s
            jac = 2 * s / np.sqrt(E * E - J * J)
            tot += np.sum(ws * jac * np.exp(-2 * np.pi * y * E) * c.density(J, E))
        val += np.sqrt(y) * tot * (1 if J == 0 else 2 * np.cos(2 * np.pi * x * J))
    return val

if __name__ == "__main__":
    a, B = float(sys.argv[1]), float(sys.argv[2])
    clear.M_SUM = 3000
    c = Clear(a, B)
    for tau in [1.25j, 0.3 + 1.1j]:
        f1 = F_clear(c, tau, 20, 40); f2 = F_clear(c, -1 / tau, 20, 40)
        print("a", a, "B", B, "tau", tau, f1, f2, "rel diff", abs(f1 - f2) / abs(f1))
