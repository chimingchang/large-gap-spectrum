"""Fine-grid verification, cutting planes and modular-invariance check for inserted2 solutions."""
import sys, pickle, numpy as np
import inserted2 as I2, kernel2 as k2


def fine_grid(g, J, span=24.0):
    lo = max(g, J)
    return lo + np.concatenate([[0.0] if J >= g and J > 0 else [], np.geomspace(1e-10, 5e-3, 40),
                                np.arange(0.0075, 3.0, 0.005), np.arange(3.0, span, 0.02)])


def check(a, g, aJ, aE, d, Jmax=13, nb=40):
    oJ = np.concatenate([np.full(len(fine_grid(g, J)), J) for J in range(Jmax + 1)])
    oE = np.concatenate([fine_grid(g, J) for J in range(Jmax + 1)])
    rho, mO, thr, kerr = I2.evaluate(a, g, aJ, aE, d, oJ, oE, nb=nb)
    sc = np.maximum(np.abs(mO), np.exp(4 * np.pi * np.sqrt(a * g)))
    return oJ, oE, (rho - kerr) / sc, rho, thr


def refine(a, g, K, margin=0.05, Jmax=13, rounds=25, verbose=True):
    xJ, xE = np.zeros(0, int), np.zeros(0)
    for it in range(rounds):
        r = I2.solve(a, g, K, extra_out=(xJ, xE), margin=margin)
        if r["status"] != 0 or r["sigma"] > 1e-9:
            return r, None
        oJ, oE, ratio, rho, thr = check(a, g, r["aJ"], r["aE"], r["d"], Jmax)
        nJ, nE = [], []
        for J in range(Jmax + 1):
            idx = np.where(oJ == J)[0]
            bad = idx[ratio[idx] < 0]
            for run in np.split(bad, np.where(np.diff(bad) > 1)[0] + 1):
                if len(run):
                    i = run[np.argmin(ratio[run])]; nJ.append(J); nE.append(oE[i])
        if verbose:
            print("   round %d: atoms %d, min ratio %.2e, thr %.1e, new cuts %d" % (it, len(r["d"]), ratio.min(), thr, len(nJ)), flush=True)
        if not nJ:
            r["worst"] = [float(ratio[oJ == J].min()) for J in range(Jmax + 1)]; r["thr"] = thr
            return r, r["worst"]
        xJ, xE = np.concatenate([xJ, nJ]).astype(int), np.concatenate([xE, nE])
    return r, None


def F(a, g, aJ, aE, d, tau, Jmax=22, span=40.0, n=240, nb=40):
    x, y = tau.real, tau.imag
    q = np.exp(2j * np.pi * tau)
    val = np.sqrt(y) * np.exp(2 * np.pi * a * y) * abs(1 - q) ** 2
    for J_, E_, d_ in zip(aJ, aE, d):
        val += np.sqrt(y) * d_ * np.exp(-2 * np.pi * y * E_) * (1 if J_ == 0 else 2 * np.cos(2 * np.pi * x * J_))
    xg, wg = np.polynomial.legendre.leggauss(n)
    s1 = np.sqrt(span); s = 0.5 * s1 * (xg + 1); ws = 0.5 * s1 * wg
    oJ = np.concatenate([np.full(n, J) for J in range(Jmax + 1)])
    oE = np.concatenate([max(g, J) + s * s for J in range(Jmax + 1)])
    rho, mO, thr, kerr = I2.evaluate(a, g, aJ, aE, d, oJ, oE, nb=nb)
    for J in range(Jmax + 1):
        E = oE[oJ == J]
        val += np.sqrt(y) * np.sum(ws * 2 * s / np.sqrt(E * E - J * J) * np.exp(-2 * np.pi * y * E) * rho[oJ == J]) * (1 if J == 0 else 2 * np.cos(2 * np.pi * x * J))
    return val


def _opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if __name__ == "__main__":
    a, g = float(sys.argv[1]), float(sys.argv[2])
    K = I2.Tables() if "--small" not in sys.argv else I2.Tables(Jout=8, Jatom=5, Emax_out=14.0, Emax_atom=6.0, tag="K3s")
    Jmax, margin = _opt("--Jmax", 13), _opt("--margin", 0.05)
    r, worst = refine(a, g, K, margin=margin, Jmax=Jmax)
    print("a", a, "g", g, "cond %.1e" % r["cond"], "status", r["status"], "sigma", r["sigma"], "VERIFIED" if worst else "NOT verified",
          worst and ["%.1e" % w for w in worst])
    if worst:
        r["Jmax"] = Jmax
        pickle.dump({kk: r[kk] for kk in ["a", "g", "d", "aJ", "aE", "thr", "cond", "worst", "Jmax"]}, open("sol2_a%g_g%g.pkl" % (a, g), "wb"))
        print("  atoms %d, max spin %d, max E %.2f, max weight %.3e" % (len(r["d"]), r["aJ"].max(), r["aE"].max(), r["d"].max()))
        if "--mod" in sys.argv:
            mJ = _opt("--modJ", 14)
            for tau in [1.1j, 0.25 + 1.05j]:
                f1, f2 = F(a, g, r["aJ"], r["aE"], r["d"], tau, Jmax=mJ), F(a, g, r["aJ"], r["aE"], r["d"], -1 / tau, Jmax=mJ)
                print("  tau", tau, f1, f2, "rel", abs(f1 - f2) / abs(f1), flush=True)
