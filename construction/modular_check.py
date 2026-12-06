"""Numerical check of modular invariance of completed seeds (validates kernel.py)."""
import numpy as np, kernel as k

def row_quad(J, Emax, n=200):
    """nodes E and weights for d omega_J on (|J|, Emax)."""
    x, w = np.polynomial.legendre.leggauss(n)
    smax = np.sqrt(Emax - abs(J))
    s = 0.5 * smax * (x + 1); ws = 0.5 * smax * w
    E = abs(J) + s * s
    wt = 2 * ws / (s if J == 0 else np.sqrt(s * s + 2 * abs(J)))
    return E, wt

def F_completed(seeds, tau, Jmax, span, use_R=False):
    """seeds: list (E', J', w). Returns direct + induced + threshold."""
    x, y = tau.real, tau.imag
    val = sum(w * np.sqrt(y) * np.exp(-2 * np.pi * y * Ep + 2j * np.pi * x * Jp) for Ep, Jp, w in seeds)
    val += np.sqrt(y) * sum(w * k.c_thr(Jp) for Ep, Jp, w in seeds)
    for J in range(-Jmax, Jmax + 1):
        E, wt = row_quad(J, abs(J) + span)
        dens = np.zeros_like(E)
        for Ep, Jp, w in seeds:
            dens += w * (k.R if use_R else k.Q)(J, E, Jp, [Ep], 4000)[:, 0]
        val += np.sqrt(y) * np.exp(2j * np.pi * x * J) * np.sum(wt * np.exp(-2 * np.pi * y * E) * dens)
    return val

if __name__ == "__main__":
    import sys
    tests = {"pos0": ([(1.3, 0, 1.0)], 8, 10), "pos1": ([(1.7, 1, 1.0)], 8, 10),
             "pos2": ([(2.5, -2, 1.0)], 8, 10), "vac1": (k.vacuum_seeds(1.0), 22, 45)}
    for name in sys.argv[1:]:
        seeds, Jmax, span = tests[name]
        for tau in [1.0j * 1.25, 0.3 + 1.1j, -0.45 + 0.95j]:
            f1 = F_completed(seeds, tau, Jmax, span); f2 = F_completed(seeds, -1 / tau, Jmax, span)
            print(name, tau, f1, f2, abs(f1 - f2))
