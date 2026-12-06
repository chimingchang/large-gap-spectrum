"""Independent checks of an inserted-level solution: off-grid positivity and modular invariance."""
import sys, json, numpy as np, inserted as I, kernel as k
from clear import kern

def pair(Jo, Eo, Ja, Ea):
    M = kern(Jo, Eo, Ja, Ea)
    pos = np.asarray(Ja) > 0
    if pos.any():
        M[:, pos] += kern(Jo, Eo, -np.asarray(Ja)[pos], np.asarray(Ea)[pos])
    return M

def density(r, J, E):
    nz = r["d"] > 0
    bJ, bE, bw = r["band"]
    Jo = np.full(len(E), J)
    mwk = np.zeros(len(E))
    for Ep, Jp, wt in k.vacuum_seeds(r["a"]):
        mwk += wt * kern(Jo, E, [Jp], [Ep], fn=k.Q)[:, 0]
    rho = mwk + kern(Jo, E, bJ, bE) @ (bw * r["w"]) + pair(Jo, E, r["aJ"][nz], r["aE"][nz]) @ r["d"][nz]
    return rho, mwk

def offgrid(r, Jmax=13, span=24.0, n=500, seed=1):
    rng = np.random.default_rng(seed)
    worst = []
    for J in range(Jmax + 1):
        lo = max(r["g"], J)
        E = lo + np.sort(np.concatenate([10 ** rng.uniform(-7, -1, 60), rng.uniform(0.1, span, n)]))
        rho, mwk = density(r, J, E)
        sc = np.maximum(np.abs(mwk), np.exp(4 * np.pi * np.sqrt(r["a"] * r["g"])))
        i = np.argmin(rho / sc)
        worst.append((J, float(E[i]), float(rho[i] / sc[i]), float(np.abs(rho - mwk)[-50:].max() / mwk[-50:].min())))
    return worst

def F(r, tau, Jmax=22, span=40.0, n=220):
    x, y = tau.real, tau.imag
    a, g = r["a"], r["g"]
    q = np.exp(2j * np.pi * tau)
    val = np.sqrt(y) * np.exp(2 * np.pi * a * y) * abs(1 - q) ** 2
    nz = r["d"] > 0
    for J_, E_, d_ in zip(r["aJ"][nz], r["aE"][nz], r["d"][nz]):
        val += np.sqrt(y) * d_ * np.exp(-2 * np.pi * y * E_) * (1 if J_ == 0 else 2 * np.cos(2 * np.pi * x * J_))
    xg, wg = np.polynomial.legendre.leggauss(n)
    for J in range(Jmax + 1):
        lo = max(g, J)
        s1 = np.sqrt(span); s = 0.5 * s1 * (xg + 1); ws = 0.5 * s1 * wg
        E = lo + s * s
        rho, _ = density(r, J, E)
        val += np.sqrt(y) * np.sum(ws * 2 * s / np.sqrt(E * E - J * J) * np.exp(-2 * np.pi * y * E) * rho) * (1 if J == 0 else 2 * np.cos(2 * np.pi * x * J))
    return val

def fine_grid(g, J, span=24.0):
    lo = max(g, J)
    return lo + np.concatenate([[0.0] if J >= g and J > 0 else [], np.geomspace(1e-10, 5e-3, 40),
                                np.arange(0.0075, 3.0, 0.005), np.arange(3.0, span, 0.02)])

def refine(a, g, K, margin=0.05, Jmax=13, rounds=25, tol=0.0, verbose=True):
    """Cutting planes: add off-grid violators as LP rows until the fine grid is nonnegative."""
    xJ, xE = np.zeros(0, int), np.zeros(0)
    for it in range(rounds):
        r = I.solve(a, g, K, extra_out=(xJ, xE), margin=margin)
        if r["status"] != 0 or r["sigma"] > 1e-9:
            return r, None
        worst, nJ, nE = [], [], []
        for J in range(Jmax + 1):
            E = fine_grid(g, J)
            rho, mwk = density(r, J, E)
            sc = np.maximum(np.abs(mwk), np.exp(4 * np.pi * np.sqrt(a * g)))
            ratio = rho / sc
            worst.append(float(ratio.min()))
            rho = rho - r["kerr"]                          # worst case under kernel error
            ratio = rho / sc
            worst[-1] = float(ratio.min())
            bad = np.where(rho < tol)[0]
            # keep local minima of each violating run
            for run in np.split(bad, np.where(np.diff(bad) > 1)[0] + 1):
                if len(run):
                    i = run[np.argmin(ratio[run])]
                    nJ.append(J); nE.append(E[i])
        if verbose:
            print("   round %d: atoms %d, min ratio %.2e, new cuts %d" % (it, (r["d"] > 0).sum(), min(worst), len(nJ)), flush=True)
        if not nJ:
            return r, worst
        xJ, xE = np.concatenate([xJ, nJ]).astype(int), np.concatenate([xE, nE])
    return r, None

if __name__ == "__main__":
    a, g, tag = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    K = I.Kernels() if tag == "A" else I.Kernels(Jout=10, Jatom=8, Emax_out=16.0, Emax_atom=10.0, datom=0.05, dout=0.05, tag="B")
    r = I.solve(a, g, K, margin=float(sys.argv[4]) if len(sys.argv) > 4 else 0.0)
    nz = r["d"] > 0
    print("a", a, "g", g, "status", r["status"], "sigma", r["sigma"], "atoms", nz.sum(), "thr", r["thr"])
    for J, E, m, tail in offgrid(r):
        print("  J=%2d worst rho/scale=%.3e at E=%.5f ; |corr|/mwk at top=%.1e" % (J, m, E, tail))
    if "--mod" in sys.argv:
        for tau in [1.25j, 0.3 + 1.1j]:
            f1, f2 = F(r, tau), F(r, -1 / tau)
            print("  tau", tau, f1, f2, "rel", abs(f1 - f2) / abs(f1))
