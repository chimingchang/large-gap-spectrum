"""Round the atom weights of an inserted-level solution to integers.

Integer weights cannot satisfy the scalar-threshold equation exactly, so one scalar atom's
energy is moved slightly (1-d root find).  The band seed w follows linearly.  The continuum
above g stays real; it is re-verified on the fine grid.
"""
import sys, pickle, numpy as np
import inserted as I, verify_ins as V, kernel as k
from clear import band_nodes, kern


def build(a, g, aJ, aE, d, nb=40):
    """Exact band clearing for given atoms: returns solution dict usable by verify_ins.density."""
    bJ, bE, bw = band_nodes(g, nb)
    cthr = np.array([k.c_thr(int(j)) for j in bJ])
    P = np.eye(len(bJ)) + kern(bJ, bE, bJ, bE) * bw[None, :]
    mB = np.zeros(len(bJ))
    for Ep, Jp, wt in k.vacuum_seeds(a):
        mB += wt * kern(bJ, bE, [Jp], [Ep], fn=k.Q)[:, 0]
    BA = V.pair(bJ, bE, aJ, aE)
    w0 = -np.linalg.solve(P, mB); WA = -np.linalg.solve(P, BA)
    mult = np.where(aJ > 0, 2.0, 1.0)
    zeta = mult * np.array([k.c_thr(int(j)) for j in aJ]) + (cthr * bw) @ WA
    thr = -6.0 + np.sum(cthr * bw * w0) + zeta @ d
    return {"a": a, "g": g, "aJ": aJ, "aE": aE, "d": d, "w": w0 + WA @ d, "band": (bJ, bE, bw),
            "thr": thr, "zeta": zeta, "kerr": I.KERR * (mult @ d)}


def check(r, Jmax=13):
    worst = []
    for J in range(Jmax + 1):
        E = V.fine_grid(r["g"], J)
        rho, mwk = V.density(r, J, E)
        sc = np.maximum(np.abs(mwk), np.exp(4 * np.pi * np.sqrt(r["a"] * r["g"])))
        worst.append(float(((rho - r["kerr"]) / sc).min()))
    return worst


if __name__ == "__main__":
    a, g = float(sys.argv[1]), float(sys.argv[2])
    K = I.Kernels()
    I.KERR = 6e-5                                   # solve with doubled allowance to leave room for rounding
    r, worst = V.refine(a, g, K, verbose=False)
    assert worst, "real solution not verified"
    I.KERR = 3e-5
    nz = r["d"] > 0.5
    aJ, aE, d = r["aJ"][nz], r["aE"][nz], r["d"][nz]
    dint = np.rint(d)
    r1 = build(a, g, aJ, aE, dint)
    print("a", a, "g", g, "atoms", len(d), "max |d - round d| / d = %.1e" % np.abs(d - dint).max() if False else "", flush=True)
    print("  threshold residual after rounding: %.3e (before: %.1e)" % (r1["thr"], build(a, g, aJ, aE, d)["thr"]))
    # move one scalar atom: pick the one with the largest |d * d zeta/dE|
    sc_idx = np.where(aJ == 0)[0]
    h = 1e-4
    sens = []
    for i in sc_idx:
        E2 = aE.copy(); E2[i] += h
        sens.append((build(a, g, aJ, E2, dint)["thr"] - r1["thr"]) / h)
    i = sc_idx[int(np.argmax(np.abs(sens)))]; s = sens[int(np.argmax(np.abs(sens)))]
    E2 = aE.copy(); delta = 0.0
    for it in range(6):                              # Newton on the atom energy
        delta -= build(a, g, aJ, E2, dint)["thr"] / s
        E2 = aE.copy(); E2[i] += delta
    r2 = build(a, g, aJ, E2, dint)
    print("  moved scalar atom at E=%.4f by %.3e ; threshold residual %.2e" % (aE[i], delta, r2["thr"]))
    w2 = check(r2)
    print("  fine-grid min (rho - kernel allowance)/scale per J:", ["%.1e" % x for x in w2])
    print("  VERIFIED" if min(w2) > 0 else "  NOT verified")
    # continuum mass per row in the first unit of energy above the lower edge
    for J in [0, 1, 2, 3]:
        lo = max(g, J); x, wq = np.polynomial.legendre.leggauss(200)
        s_ = 0.5 * (x + 1); E = lo + s_ ** 2
        rho, _ = V.density(r2, J, E)
        print("  J=%d continuum mass in (%.2f, %.2f): %.4e" % (J, lo, lo + 1, np.sum(0.5 * wq * 2 * s_ / np.sqrt(E * E - J * J) * rho)))
    pickle.dump({kk: r2[kk] for kk in ["a", "g", "aJ", "aE", "d", "w", "band", "thr", "kerr"]}, open("solint_a%g_g%g.pkl" % (a, g), "wb"))
    for j, e, dd in sorted(zip(aJ, E2, dint)):
        print("    J=%d E=%.10f d=%d" % (j, e, int(dd)))
