"""Solve and verify on the fine grid directly (double-double pipeline).

For one (a, g) the full fine-grid system  rho = rho0 + Rk d  (rows: fine grid of all spins J <= Jmax) is built once;
the LP then runs on a subset of rows and violated rows are added until none is left, so that the final check on
every fine-grid row is a matrix-vector product in double-double.
   python3 fine3.py <a> <g> [--margin 0.02] [--Jmax 13] [--nb 40] [--mod]
"""
import os, sys, pickle, time
import numpy as np
from scipy.optimize import linprog
from flint import arb
import inserted3 as I3, kernel2 as k2
from verify2 import fine_grid, _opt

DDEPS = 1e-30
JMAX = 13


def atoms(Jatom=8, Emax=10.0, datom=0.05):
    aJ, aE = [], []
    for J in range(Jatom + 1):
        E = np.arange(max(J, datom), Emax + 1e-9, datom)
        aJ.append(np.full(len(E), J)); aE.append(E)
    return np.concatenate(aJ), np.concatenate(aE)


def high_rows(Jmax=JMAX):
    """g-independent fine-grid rows (spins 2..Jmax, valid for g < 2)."""
    oJ = np.concatenate([np.full(len(fine_grid(1.5, J)), J) for J in range(2, Jmax + 1)])
    oE = np.concatenate([fine_grid(1.5, J) for J in range(2, Jmax + 1)])
    return oJ, oE


def high_table():
    fn = os.path.join(k2.CACHE, "fine3_high_%d.pkl" % JMAX)
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    oJ, oE = high_rows(); aJ, aE = atoms()
    T = I3.pair(oJ, oE, aJ, aE)
    pickle.dump(T, open(fn, "wb"), protocol=4)
    return T


def build(a, g, nb=40, verbose=True):
    t0 = time.time()
    aJ0, aE0 = atoms()
    asel = aE0 >= g + 1e-9
    hJ, hE = high_rows(); TH = high_table()
    lJ = np.concatenate([np.full(len(fine_grid(g, J)), J) for J in (0, 1)])
    lE = np.concatenate([fine_grid(g, J) for J in (0, 1)])
    gJ = np.arange(0, 2); gE = np.full(2, g)                       # gap atoms (spin 0 and +-1), g > 1
    if g <= 1:
        gJ, gE = gJ[:1], gE[:1]
    aJ = np.concatenate([gJ, aJ0[asel]]); aE = np.concatenate([gE, aE0[asel]])
    low = I3.pair(lJ, lE, aJ, aE)
    hg = I3.pair(hJ, hE, gJ, gE)
    OA = tuple(np.ascontiguousarray(np.vstack([low[i], np.hstack([hg[i], TH[i][:, asel]])])) for i in range(3))
    oJ = np.concatenate([lJ, hJ]); oE = np.concatenate([lE, hE])
    if verbose:
        print("   tables %.0fs" % (time.time() - t0), flush=True)
    A = I3.assemble(a, g, oJ, oE, aJ, aE, OA=OA, nb=nb)
    A.update(oJ=oJ, oE=oE, aJ=aJ, aE=aE, a=a, g=g)
    if verbose:
        print("   assembled %.0fs, cond %.1e" % (time.time() - t0, A["cond"]), flush=True)
    return A


def lp(A, rows, margin, tl=300):
    a, g = A["a"], A["g"]
    mO = A["mO"][rows]
    scale = np.maximum(np.abs(mO), np.exp(4 * np.pi * np.sqrt(a * g)))
    Rs = (A["Rk"][0][rows] - A["err"][rows]) / scale[:, None]
    cs = 1.0 / np.abs(Rs).max(axis=0)
    n = Rs.shape[1]
    A_ub = np.hstack([-(Rs * cs[None, :]), -np.ones((len(rows), 1))])
    b_ub = A["rho0"][0][rows] / scale - margin * np.minimum(1.0, np.abs(mO) / scale)
    zs = np.array([float(z) for z in A["zeta"]]) * cs; zn = np.abs(zs).max()
    c = np.zeros(n + 1); c[-1] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.concatenate([zs / zn, [0.0]])[None, :], b_eq=[-float(A["thr0"]) / zn],
                  bounds=[(0, None)] * (n + 1), method="highs", options={"time_limit": tl})
    if res.status != 0:
        return res.status, None, None
    return 0, res.x[-1], res.x[:-1] * cs


def evaluate(A, d):
    """threshold-fixed weights (Arb) and the density on all rows (double-double)."""
    n = len(d)
    dl = [arb(float(x)) for x in d]
    nz = [k for k in range(n) if d[k] > 0]
    cand = [k for k in nz if A["aJ"][k] == 0]
    i0 = max(cand, key=lambda k: abs(float(A["zeta"][k])) * d[k])
    rest = A["thr0"] + sum((A["zeta"][k] * dl[k] for k in nz if k != i0), arb(0))
    dl[i0] = -rest / A["zeta"][i0]
    thr = A["thr0"] + sum((A["zeta"][k] * dl[k] for k in nz), arb(0))
    dh = np.zeros((n, 1)); dlo = np.zeros((n, 1))
    for k in nz:
        dh[k, 0], dlo[k, 0] = I3.to_dd(dl[k])
    sel = np.array(nz)
    ph, pl = I3.dd_matmul(np.ascontiguousarray(A["Rk"][0][:, sel]), np.ascontiguousarray(A["Rk"][1][:, sel]), dh[sel], dlo[sel])
    rh, rl = I3.dd_addm(A["rho0"][0][:, None], A["rho0"][1][:, None], ph, pl)
    kerr = A["err"][:, sel] @ np.abs(dh[sel, 0])
    mag = np.abs(A["rho0"][0]) + np.abs(A["Rk"][0][:, sel]) @ np.abs(dh[sel, 0])
    sc = np.maximum(np.abs(A["mO"]), np.exp(4 * np.pi * np.sqrt(A["a"] * A["g"])))
    ratio = (rh[:, 0] - kerr - DDEPS * mag) / sc
    return dict(ratio=ratio, rho=rh[:, 0], thr=float(thr), d=dh[:, 0], d_lo=dlo[:, 0], i0=i0, rel_change=float(abs(dh[i0, 0] - d[i0]) / d[i0]),
                kerr_rel=float((kerr / sc).max()), dd_rel=float((DDEPS * mag / sc).max()), sc=sc)


def run(a, g, margin=0.02, nb=40, rounds=40, verbose=True):
    A = build(a, g, nb, verbose)
    oJ, oE = A["oJ"], A["oE"]
    m = len(oJ)
    active = np.zeros(m, bool)
    active[::4] = True
    for J in np.unique(oJ):
        idx = np.where(oJ == J)[0]
        active[idx[:42:3]] = True; active[idx[0]] = True
    for it in range(rounds):
        t = time.time()
        st, sigma, d = lp(A, np.where(active)[0], margin)
        if st != 0 or sigma > 1e-9:
            return A, dict(status=st, sigma=sigma, verified=False)
        ev = evaluate(A, d)
        bad = np.where(ev["ratio"] < 0)[0]
        if verbose:
            print("   round %d: rows %d, atoms %d, min ratio %.2e, thr %.1e, violated rows %d  (%.0fs)" % (it, active.sum(), (d > 0).sum(), ev["ratio"].min(), ev["thr"], len(bad), time.time() - t), flush=True)
        if len(bad) == 0:
            keep = ev["d"] > 0
            out = dict(status=0, sigma=sigma, verified=True, a=a, g=g, d=ev["d"][keep], d_lo=ev["d_lo"][keep], aJ=A["aJ"][keep], aE=A["aE"][keep], thr=ev["thr"],
                       cond=A["cond"], worst=[float(ev["ratio"][oJ == J].min()) for J in range(JMAX + 1)], Jmax=JMAX, kerr_rel=ev["kerr_rel"], dd_rel=ev["dd_rel"],
                       rel_change=ev["rel_change"])
            return A, out
        # add the worst point of each violated run, plus neighbours
        for run_ in np.split(bad, np.where(np.diff(bad) > 1)[0] + 1):
            i = run_[np.argmin(ev["ratio"][run_])]
            active[max(i - 1, 0):i + 2] = True
            active[run_[::3]] = True
    return A, dict(status=0, sigma=sigma, verified=False)


if __name__ == "__main__":
    a, g = float(sys.argv[1]), float(sys.argv[2])
    margin, nb = _opt("--margin", 0.02), _opt("--nb", 40)
    A, r = run(a, g, margin, nb)
    print("a", a, "g", g, "cond %.1e" % A["cond"], "status", r["status"], "sigma", r["sigma"], "VERIFIED" if r["verified"] else "NOT verified",
          r.get("worst") and ["%.1e" % w for w in r["worst"]], flush=True)
    if r["verified"]:
        print("  atoms %d, max spin %d, max E %.2f, max weight %.3e, thr %.1e, allowance/scale %.1e, dd roundoff/scale %.1e, weight change from threshold fix %.1e"
              % (len(r["d"]), r["aJ"].max(), r["aE"].max(), r["d"].max(), r["thr"], r["kerr_rel"], r["dd_rel"], r["rel_change"]), flush=True)
        pickle.dump(r, open("sol3_a%g_g%g.pkl" % (a, g), "wb"))
        import verify3 as V3
        conv, dthr = V3.nb_convergence(a, g, r["aJ"], r["aE"], r["d"], nb)
        print("  change when band quadrature goes %d -> %d nodes: density/scale %.2e, threshold %.1e" % (nb, nb + 24, conv, dthr), flush=True)
        if "--mod" in sys.argv:
            for tau in [1.1j, 0.25 + 1.05j]:
                f1, f2 = V3.F(a, g, r["aJ"], r["aE"], r["d"], tau, nb=nb), V3.F(a, g, r["aJ"], r["aE"], r["d"], -1 / tau, nb=nb)
                print("  tau", tau, f1, f2, "rel", abs(f1 - f2) / abs(f1), flush=True)
