"""Fine-grid verification (double-double), cutting planes, band-residual and modular-invariance checks
for inserted3 solutions.   python3 verify3.py <a> <g> [--margin 0.02] [--Jmax 13] [--mod] [--nb 40]"""
import sys, pickle, numpy as np
import inserted3 as I3
from verify2 import fine_grid, _opt

DDEPS = 1e-30


def check(a, g, aJ, aE, d, Jmax=13, nb=40):
    oJ = np.concatenate([np.full(len(fine_grid(g, J)), J) for J in range(Jmax + 1)])
    oE = np.concatenate([fine_grid(g, J) for J in range(Jmax + 1)])
    ev = I3.evaluate(a, g, aJ, aE, d, oJ, oE, nb=nb)
    sc = np.maximum(np.abs(ev["mO"]), np.exp(4 * np.pi * np.sqrt(a * g)))
    ratio = (ev["rho"] - ev["kerr"] - DDEPS * ev["mag"]) / sc
    return oJ, oE, ratio, ev, sc


def refine(a, g, K, margin=0.02, Jmax=13, rounds=30, nb=40, verbose=True):
    xJ, xE = np.zeros(0, int), np.zeros(0)
    for it in range(rounds):
        r = I3.solve(a, g, K, extra_out=(xJ, xE), margin=margin, nb=nb)
        if r["status"] != 0 or r["sigma"] > 1e-9:
            return r, None
        oJ, oE, ratio, ev, sc = check(a, g, r["aJ"], r["aE"], r["d"], Jmax, nb)
        nJ, nE = [], []
        for J in range(Jmax + 1):
            idx = np.where(oJ == J)[0]
            bad = idx[ratio[idx] < 0]
            for run in np.split(bad, np.where(np.diff(bad) > 1)[0] + 1):
                if len(run):
                    i = run[np.argmin(ratio[run])]; nJ.append(J); nE.append(oE[i])
        if verbose:
            print("   round %d: atoms %d, min ratio %.2e, thr %.1e, new cuts %d" % (it, len(r["d"]), ratio.min(), ev["thr"], len(nJ)), flush=True)
        if not nJ:
            r["worst"] = [float(ratio[oJ == J].min()) for J in range(Jmax + 1)]
            r.update(thr=ev["thr"], d=ev["d"], d_lo=ev["d_lo"], i0=ev["i0"], Jmax=Jmax,
                     kerr_rel=float((ev["kerr"] / sc).max()), dd_rel=float((DDEPS * ev["mag"] / sc).max()),
                     seedmax=float(np.abs(ev["seed"][0][:, 0] + ev["seed"][0][:, 1:] @ ev["d"]).max()))
            return r, r["worst"]
        xJ, xE = np.concatenate([xJ, nJ]).astype(int), np.concatenate([xE, nE])
    return r, None


def nb_convergence(a, g, aJ, aE, d, nb=40, Jmax=13):
    """max change of density / scale on a sample of points when the band quadrature goes from nb to nb + 24 nodes."""
    oJ = np.concatenate([np.full(12, J) for J in range(Jmax + 1)])
    oE = np.concatenate([max(g, J) + np.array([0.0 if J >= g else 1e-9, 1e-6, 1e-3, 0.01, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0]) for J in range(Jmax + 1)])
    e1 = I3.evaluate(a, g, aJ, aE, d, oJ, oE, nb=nb, fix=False)
    e2 = I3.evaluate(a, g, aJ, aE, d, oJ, oE, nb=nb + 24, fix=False)
    sc = np.maximum(np.abs(e1["mO"]), np.exp(4 * np.pi * np.sqrt(a * g)))
    diff = (e2["rho"] - e1["rho"]) + (e2["rho_lo"] - e1["rho_lo"])
    return float(np.abs(diff / sc).max()), abs(e1["thr"] - e2["thr"])


def F(a, g, aJ, aE, d, tau, Jmax=14, span=40.0, n=240, nb=40):
    x, y = tau.real, tau.imag
    q = np.exp(2j * np.pi * tau)
    val = np.sqrt(y) * np.exp(2 * np.pi * a * y) * abs(1 - q) ** 2
    for J_, E_, d_ in zip(aJ, aE, d):
        val += np.sqrt(y) * d_ * np.exp(-2 * np.pi * y * E_) * (1 if J_ == 0 else 2 * np.cos(2 * np.pi * x * J_))
    xg, wg = np.polynomial.legendre.leggauss(n)
    s1 = np.sqrt(span); s = 0.5 * s1 * (xg + 1); ws = 0.5 * s1 * wg
    oJ = np.concatenate([np.full(n, J) for J in range(Jmax + 1)])
    oE = np.concatenate([max(g, J) + s * s for J in range(Jmax + 1)])
    ev = I3.evaluate(a, g, aJ, aE, d, oJ, oE, nb=nb, fix=False)
    rho = ev["rho"]
    for J in range(Jmax + 1):
        E = oE[oJ == J]
        val += np.sqrt(y) * np.sum(ws * 2 * s / np.sqrt(E * E - J * J) * np.exp(-2 * np.pi * y * E) * rho[oJ == J]) * (1 if J == 0 else 2 * np.cos(2 * np.pi * x * J))
    return val


if __name__ == "__main__":
    a, g = float(sys.argv[1]), float(sys.argv[2])
    Jmax, margin, nb = _opt("--Jmax", 13), _opt("--margin", 0.02), _opt("--nb", 40)
    K = I3.Tables()
    r, worst = refine(a, g, K, margin=margin, Jmax=Jmax, nb=nb)
    print("a", a, "g", g, "cond %.1e" % r["cond"], "status", r["status"], "sigma", r["sigma"], "VERIFIED" if worst else "NOT verified",
          worst and ["%.1e" % w for w in worst])
    if worst:
        print("  atoms %d, max spin %d, max E %.2f, max weight %.3e, band seed max %.2e, thr %.1e, allowance/scale %.1e, dd roundoff/scale %.1e"
              % (len(r["d"]), r["aJ"].max(), r["aE"].max(), r["d"].max(), r["seedmax"], r["thr"], r["kerr_rel"], r["dd_rel"]))
        r["band_res"], dthr = nb_convergence(a, g, r["aJ"], r["aE"], r["d"], nb)
        print("  change when band quadrature goes %d -> %d nodes: density/scale %.2e, threshold %.1e" % (nb, nb + 24, r["band_res"], dthr), flush=True)
        pickle.dump({kk: r[kk] for kk in ["a", "g", "d", "d_lo", "aJ", "aE", "thr", "cond", "worst", "Jmax", "band_res", "kerr_rel", "dd_rel"]},
                    open("sol3_a%g_g%g.pkl" % (a, g), "wb"))
        if "--mod" in sys.argv:
            for tau in [1.1j, 0.25 + 1.05j]:
                f1, f2 = F(a, g, r["aJ"], r["aE"], r["d"], tau, nb=nb), F(a, g, r["aJ"], r["aE"], r["d"], -1 / tau, nb=nb)
                print("  tau", tau, f1, f2, "rel", abs(f1 - f2) / abs(f1), flush=True)
