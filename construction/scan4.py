"""Atom-range scan for the spinning inserted-level construction (double-double pipeline).

   python3 scan4.py table <Emax> <Jatom>        build/cache the g-independent high-row table for the extended atom set
   python3 scan4.py run <a> <Emax> <Jatom> <g1> <g2> ... [--thin 4] [--full]
Atoms: base grid of fine3 (J <= 8, E <= 10, step 0.05) plus E in (10, Emax] step 0.1 for J <= 8, plus spins 9..Jatom
(E from J to Emax, step 0.1).  --thin k keeps every k-th fine-grid row (screening); --full runs the cutting loop on all rows.
"""
import os, sys, pickle, time
import numpy as np
import inserted3 as I3, kernel2 as k2, fine3 as F3
from verify2 import fine_grid

EXT = 0.1
EXTMAX = 24.0
STEPS = (0.1, 0.05)


def ext_atoms(Emax, Jatom):
    aJ, aE = [], []
    for J in range(Jatom + 1):
        lo = 10.0 + EXT if J <= 8 else max(J, EXT)
        E = np.arange(lo, Emax + 1e-9, EXT)
        aJ.append(np.full(len(E), J)); aE.append(E)
    return np.concatenate(aJ), np.concatenate(aE)


def ext_table(Emax, Jatom):
    """high rows x extension atoms, computed per atom spin and cached."""
    hJ, hE = F3.high_rows()
    aJ, aE = ext_atoms(Emax, Jatom)
    out = [np.zeros((len(hJ), len(aJ))) for _ in range(3)]
    for J in range(Jatom + 1):
        fn = os.path.join(k2.CACHE, "scan4_high_%d_J%d_%g.pkl" % (F3.JMAX, J, Emax))
        sel = aJ == J
        if not sel.any():
            continue
        if os.path.exists(fn):
            T = pickle.load(open(fn, "rb"))
        else:
            t = time.time()
            T = I3.pair(hJ, hE, aJ[sel], aE[sel])
            pickle.dump(T, open(fn, "wb"), protocol=4)
            print("   ext table J=%d: %d cols, %.0fs" % (J, sel.sum(), time.time() - t), flush=True)
        for i in range(3):
            out[i][:, sel] = T[i]
    return aJ, aE, out


def build(a, g, Emax, Jatom, thin=1, nb=40, span=None, verbose=True):
    t0 = time.time()
    aJ0, aE0 = F3.atoms(); TH = F3.high_table()
    hJ, hE = F3.high_rows()
    cols = [TH]
    if Emax > 10 or Jatom > 8:
        xJ, xE, TX = ext_table(EXTMAX, Jatom)
        aJ0 = np.concatenate([aJ0, xJ]); aE0 = np.concatenate([aE0, xE])
        TH = tuple(np.hstack([TH[i], TX[i]]) for i in range(3))
    asel = (aE0 >= g + 1e-9) & (aE0 <= Emax + 1e-9)
    span = span or max(24.0, Emax + 8.0)
    lJ = np.concatenate([np.full(len(fine_grid(g, J, span)), J) for J in (0, 1)])
    lE = np.concatenate([fine_grid(g, J, span) for J in (0, 1)])
    # row thinning: keep thresholds and the first 42 points of each spin on a 3-step, then every thin-th row
    def keep(J_):
        k = np.zeros(len(J_), bool); k[::thin] = True
        for J in np.unique(J_):
            idx = np.where(J_ == J)[0]; k[idx[:42:3]] = True; k[idx[0]] = True
        return k
    if thin > 1:
        kl, kh = keep(lJ), keep(hJ)
        lJ, lE = lJ[kl], lE[kl]; hJ, hE = hJ[kh], hE[kh]
        TH = tuple(T[kh] for T in TH)
    gJ = np.arange(0, 2); gE = np.full(2, g)
    if g <= 1:
        gJ, gE = gJ[:1], gE[:1]
    aJ = np.concatenate([gJ, aJ0[asel]]); aE = np.concatenate([gE, aE0[asel]])
    low = I3.pair(lJ, lE, aJ, aE)
    hg = I3.pair(hJ, hE, gJ, gE)
    OA = tuple(np.ascontiguousarray(np.vstack([low[i], np.hstack([hg[i], TH[i][:, asel]])])) for i in range(3))
    oJ = np.concatenate([lJ, hJ]); oE = np.concatenate([lE, hE])
    if verbose:
        print("   tables %.0fs (%d rows x %d atoms)" % (time.time() - t0, len(oJ), len(aJ)), flush=True)
    A = I3.assemble(a, g, oJ, oE, aJ, aE, OA=OA, nb=nb)
    A.update(oJ=oJ, oE=oE, aJ=aJ, aE=aE, a=a, g=g)
    if verbose:
        print("   assembled %.0fs, cond %.1e" % (time.time() - t0, A["cond"]), flush=True)
    return A


def lp(A, rows, margin, cols=None, tl=200):
    """min sigma s.t. density >= margin - sigma on the given rows, threshold equation, d >= 0.
    Rows are rescaled by their largest coefficient (they differ by 1e38 otherwise and HiGHS fails); rows that weights
    cannot violate are dropped (they are still checked afterwards in double-double)."""
    from scipy.optimize import linprog
    a, g = A["a"], A["g"]
    n0 = len(A["aJ"])
    cols = np.arange(n0) if cols is None else cols
    mO = A["mO"][rows]
    scale = np.maximum(np.abs(mO), np.exp(4 * np.pi * np.sqrt(a * g)))
    Rs = (A["Rk"][0][np.ix_(rows, cols)] - A["err"][np.ix_(rows, cols)]) / scale[:, None]
    b = -A["rho0"][0][rows] / scale + margin * np.minimum(1.0, np.abs(mO) / scale)       # need Rs d >= b
    cs = 1.0 / np.abs(Rs).max(axis=0); M = Rs * cs
    r = np.abs(M).max(axis=1); kp = b / r > -1e6
    M = M[kp] / r[kp, None]; b = b[kp] / r[kp]
    cs2 = 1.0 / np.abs(M).max(axis=0); M = M * cs2; cs = cs * cs2
    zs = np.array([float(A["zeta"][k]) for k in cols]) * cs; zn = np.abs(zs).max(); n = len(cols)
    c = np.zeros(n + 1); c[-1] = 1.0
    res = linprog(c, A_ub=np.hstack([-M, -np.ones((len(b), 1))]), b_ub=-b, A_eq=np.concatenate([zs / zn, [0.0]])[None, :], b_eq=[-float(A["thr0"]) / zn],
                  bounds=[(0, None)] * (n + 1), method="highs", options={"time_limit": tl})
    if res.status == 2:
        return 0, 1.0, None
    if res.status != 0:
        return res.status, None, None
    d = np.zeros(n0); d[cols] = res.x[:-1] * cs
    return 0, res.x[-1], d


def cut_loop(A, margin=0.02, rounds=40, verbose=True, cols=None, rowmask=None):
    oJ = A["oJ"]; m = len(oJ)
    rowmask = np.ones(m, bool) if rowmask is None else rowmask
    active = np.zeros(m, bool); active[::4] = True
    for J in np.unique(oJ):
        idx = np.where(oJ == J)[0]; active[idx[:42:3]] = True; active[idx[0]] = True
    active &= rowmask
    sigma = None
    for it in range(rounds):
        st, sigma, d = lp(A, np.where(active)[0], margin, cols)
        if st != 0 or sigma > 1e-9:
            return dict(status=st, sigma=sigma, verified=False, rounds=it)
        ev = F3.evaluate(A, d)
        bad = np.where((ev["ratio"] < 0) & rowmask)[0]
        if verbose:
            print("   round %d: rows %d, atoms %d, min ratio %.2e, violated %d" % (it, active.sum(), (d > 0).sum(), ev["ratio"].min(), len(bad)), flush=True)
        if len(bad) == 0:
            kp = ev["d"] > 0
            return dict(status=0, sigma=sigma, verified=True, rounds=it, a=A["a"], g=A["g"], d=ev["d"][kp], d_lo=ev["d_lo"][kp], aJ=A["aJ"][kp], aE=A["aE"][kp],
                        thr=ev["thr"], cond=A["cond"], kerr_rel=ev["kerr_rel"], minratio=float(ev["ratio"].min()),
                        worst=[float(ev["ratio"][oJ == J].min()) for J in np.unique(oJ)])
        for run_ in np.split(bad, np.where(np.diff(bad) > 1)[0] + 1):
            i = run_[np.argmin(ev["ratio"][run_])]
            active[max(i - 1, 0):i + 2] = True; active[run_[::3]] = True
    return dict(status=0, sigma=sigma, verified=False, rounds=rounds)


if __name__ == "__main__":
    def opt(name, default):
        return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    if sys.argv[1] == "table":
        ext_table(float(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "scan":
        # python3 scan4.py scan <a> <Jatom> <g1> <g2> ...   : one build at Emax = EXTMAX per g, LP for each energy cap
        import json
        a, Jatom = float(sys.argv[2]), int(sys.argv[3])
        for g in [float(x) for x in sys.argv[4:]]:
            t = time.time()
            A = build(a, g, EXTMAX, Jatom, thin=4)
            for Emax in (10.0, 14.0, 18.0, 24.0):
                for Jc in sorted(set([min(8, Jatom), Jatom])):
                    cols = np.where((A["aE"] <= Emax + 1e-9) & (A["aJ"] <= Jc))[0]
                    r = cut_loop(A, cols=cols, verbose=False)
                    tag = "feasible" if r["verified"] else ("infeasible" if r["status"] == 0 and r["sigma"] is not None and r["sigma"] > 1e-9 else "undecided(%s)" % r["status"])
                    print("SCAN a %g g %g Emax %g Jcap %d cond %.1e: %s rounds %s" % (a, g, Emax, Jc, A["cond"], tag, r.get("rounds"))
                          + (" atoms %d topE %.2f topJ %d maxw %.1e" % (len(r["d"]), r["aE"].max(), r["aJ"].max(), r["d"].max()) if r["verified"] else ""), flush=True)
                    with open("scan4_results.jsonl", "a") as f:
                        f.write(json.dumps(dict(a=a, g=g, Emax=Emax, Jcap=Jc, thin=4, cond=float(A["cond"]), result=tag,
                                                n_atoms=len(r["d"]) if r["verified"] else None, topE=float(r["aE"].max()) if r["verified"] else None,
                                                topJ=int(r["aJ"].max()) if r["verified"] else None, maxw=float(r["d"].max()) if r["verified"] else None)) + "\n")
            print("   (%.0fs)" % (time.time() - t), flush=True)
    elif sys.argv[1] == "scan2":
        # python3 scan4.py scan2 <a> <Jatom> <g1> ...  : as scan, also over the atom spacing (coarser grids are better conditioned)
        import json
        a, Jatom = float(sys.argv[2]), int(sys.argv[3])
        for g in [float(x) for x in sys.argv[4:]]:
            t = time.time()
            A = build(a, g, EXTMAX, Jatom, thin=4)
            isgap = np.zeros(len(A["aJ"]), bool); isgap[:(2 if g > 1 else 1)] = True
            for step in STEPS:
                ongrid = np.abs(A["aE"] / step - np.round(A["aE"] / step)) < 1e-6
                for Emax in (10.0, 14.0, 18.0, 24.0):
                    cols = np.where(((A["aE"] <= Emax + 1e-9) & ongrid) | isgap)[0]
                    r = cut_loop(A, cols=cols, verbose=False)
                    tag = "feasible" if r["verified"] else ("infeasible" if r["status"] == 0 and r["sigma"] is not None and r["sigma"] > 1e-9 else "undecided(%s)" % r["status"])
                    print("SCAN a %g g %g step %g Emax %g cols %d cond %.1e: %s rounds %s" % (a, g, step, Emax, len(cols), A["cond"], tag, r.get("rounds"))
                          + (" atoms %d topE %.2f topJ %d maxw %.1e" % (len(r["d"]), r["aE"].max(), r["aJ"].max(), r["d"].max()) if r["verified"] else ""), flush=True)
                    with open("scan4_results.jsonl", "a") as f:
                        f.write(json.dumps(dict(a=a, g=g, Emax=Emax, Jcap=Jatom, step=step, thin=4, cond=float(A["cond"]), result=tag,
                                                n_atoms=len(r["d"]) if r["verified"] else None, topE=float(r["aE"].max()) if r["verified"] else None,
                                                topJ=int(r["aJ"].max()) if r["verified"] else None, maxw=float(r["d"].max()) if r["verified"] else None)) + "\n")
            print("   (%.0fs)" % (time.time() - t), flush=True)
    elif sys.argv[1] == "diag":
        # python3 scan4.py diag <a> <g1> ... : which output spins obstruct, and dependence on the atom spin cap (Emax 10 and 24)
        import json
        a = float(sys.argv[2])
        for g in [float(x) for x in sys.argv[3:]]:
            A = build(a, g, EXTMAX, 8, thin=4)
            oJ = A["oJ"]
            masks = [("all rows", np.ones(len(oJ), bool))] + [("rows J<=%d" % k, oJ <= k) for k in (1, 2, 3, 4, 6, 9)] + [("rows J!=1", oJ != 1), ("rows J!=0", oJ != 0), ("rows J>=2", oJ >= 2)]
            for Emax in (10.0, 24.0):
                for Jc in (8, 4, 2):
                    cols = np.where((A["aE"] <= Emax + 1e-9) & (A["aJ"] <= Jc))[0]
                    for name, mk in masks:
                        if Jc < 8 and name != "all rows":
                            continue
                        try:
                            r = cut_loop(A, cols=cols, verbose=False, rowmask=mk)
                        except Exception as ex:
                            print("DIAG error", name, repr(ex)[:200], flush=True); continue
                        tag = "feasible" if r["verified"] else ("infeasible sigma %.2e" % r["sigma"] if r["status"] == 0 and r["sigma"] is not None and r["sigma"] > 1e-9 else "undecided(%s)" % r["status"])
                        print("DIAG a %g g %g Emax %g Jcap %d %-14s: %s" % (a, g, Emax, Jc, name, tag), flush=True)
                        with open("scan4_diag.jsonl", "a") as f:
                            f.write(json.dumps(dict(a=a, g=g, Emax=Emax, Jcap=Jc, rows=name, result=tag)) + "\n")
    elif sys.argv[1] == "dump":
        # python3 scan4.py dump <a> <g> [thin]: save the assembled system (double-double) for mpcut.py
        a, g = float(sys.argv[2]), float(sys.argv[3]); thin = int(sys.argv[4]) if len(sys.argv) > 4 else 4
        A = build(a, g, EXTMAX, 8, thin=thin)
        zd = np.array([I3.to_dd(z) for z in A["zeta"]]); td = np.array(I3.to_dd(A["thr0"]))
        np.savez("/tmp/A_%g_%g_%d.npz" % (a, g, thin), Rh=A["Rk"][0], Rl=A["Rk"][1], err=A["err"], r0h=A["rho0"][0], r0l=A["rho0"][1], mO=A["mO"], zeta=zd, thr0=td,
                 oJ=A["oJ"], oE=A["oE"], aJ=A["aJ"], aE=A["aE"], a=a, g=g, cond=A["cond"])
    else:
        a, Emax, Jatom = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
        gs = [float(x) for x in sys.argv[5:] if not x.startswith("--") and sys.argv[sys.argv.index(x) - 1] != "--thin"]
        thin = 1 if "--full" in sys.argv else opt("--thin", 4)
        for g in gs:
            t = time.time()
            A = build(a, g, Emax, Jatom, thin=thin)
            r = cut_loop(A)
            tag = "VERIFIED" if r["verified"] else ("infeasible sigma %.3g" % r["sigma"] if r["status"] == 0 and r["sigma"] is not None and r["sigma"] > 1e-9 else "undecided status %s" % r["status"])
            print("RESULT a %g Emax %g Jatom %d g %g thin %d cond %.1e: %s" % (a, Emax, Jatom, g, thin, A["cond"], tag)
                  + (" atoms %d maxE %.2f maxJ %d maxw %.2e allowance %.1e minratio %.1e" % (len(r["d"]), r["aE"].max(), r["aJ"].max(), r["d"].max(), r["kerr_rel"], r["minratio"]) if r["verified"] else "")
                  + " (%.0fs)" % (time.time() - t), flush=True)
            with open("scan4_results.jsonl", "a") as f:
                import json
                f.write(json.dumps(dict(a=a, Emax=Emax, Jatom=Jatom, g=g, thin=thin, cond=float(A["cond"]), verified=bool(r["verified"]), status=int(r["status"]),
                                        sigma=None if r["sigma"] is None else float(r["sigma"]),
                                        n_atoms=len(r["d"]) if r["verified"] else None, topE=float(r["aE"].max()) if r["verified"] else None,
                                        topJ=int(r["aJ"].max()) if r["verified"] else None)) + "\n")
            if r["verified"] and thin == 1:
                pickle.dump(r, open("sol4_a%g_E%g_J%d_g%g.pkl" % (a, Emax, Jatom, g), "wb"))
