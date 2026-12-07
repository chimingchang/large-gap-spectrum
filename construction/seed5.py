"""a = 1 test: add signed continuous seeds above the J = +-1 threshold and above the scalar gap.

A continuous seed u(E) d omega on spin J over [lo + 0.002, lo + W] (piecewise linear, free sign) is completed like any
other seed (Gauss quadrature of the kernel) and adds u itself to the density where it sits.  Positivity of the total
density is still required on every row.
   python3 seed5.py <a> <g> [--W 3] [--margin 0.02] [--Emax 24]
"""
import sys, time, json, numpy as np
from scipy.optimize import linprog
import scan4 as S, fine3 as F3, inserted3 as I3
from verify2 import fine_grid


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


a, g = float(sys.argv[1]), float(sys.argv[2])
W, margin, Emax = opt("--W", 3.0), opt("--margin", 0.02), opt("--Emax", 24.0)
t0 = time.time()
A = S.build(a, g, S.EXTMAX, 8, thin=4)
oJ, oE = A["oJ"], A["oE"]
# continuous seeds: piecewise linear in theta = arccosh(E) (J = 1) or t = log(E) (J = 0), where d omega = d theta or dt;
# panels have dE <= 0.04; 3-point Gauss-Legendre per panel (kernel phase per panel <= 0.6 rad: relative error ~1e-8)
GX = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]); GW = np.array([5.0, 8.0, 5.0]) / 9.0
fwd = {0: np.log, 1: np.arccosh}; inv = {0: np.exp, 1: np.cosh}
grids = {}
for J in (0, 1):
    lo = max(g, J)
    x = [float(fwd[J](lo + 0.002))]; xend = float(fwd[J](lo + W))
    while x[-1] < xend - 1e-12:
        E = float(inv[J](x[-1])); dEdx = E if J == 0 else np.sqrt(E * E - 1)
        x.append(min(x[-1] + min(0.04 / dEdx, 0.05), xend))
    grids[J] = np.array(x)
# extra output rows at the hat nodes and at 1/4, 1/2, 3/4 of every panel: u + (smooth part) is checked where u has its kinks
xJ, xE = [], []
for J in (0, 1):
    x = grids[J]
    pts = np.concatenate([x] + [x[:-1] + f * np.diff(x) for f in (0.25, 0.5, 0.75)])
    xJ.append(np.full(len(pts), J)); xE.append(inv[J](np.sort(pts)))
xJ = np.concatenate(xJ); xE = np.concatenate(xE)
AX = I3.assemble(a, g, xJ, xE, A["aJ"], A["aE"])
oJ = np.concatenate([oJ, xJ]); oE = np.concatenate([oE, xE])
A["Rk"] = tuple(np.vstack([A["Rk"][i], AX["Rk"][i]]) for i in range(2)); A["err"] = np.vstack([A["err"], AX["err"]])
A["rho0"] = tuple(np.concatenate([A["rho0"][i], AX["rho0"][i]]) for i in range(2)); A["mO"] = np.concatenate([A["mO"], AX["mO"]])
print("   extra rows at seed nodes: %d, %.0fs" % (len(xJ), time.time() - t0), flush=True)
seeds = {}
for J in (0, 1):
    x = grids[J]
    xg = (0.5 * (x[1:] + x[:-1])[:, None] + 0.5 * np.diff(x)[:, None] * GX[None, :]).ravel()
    wg = (0.5 * np.diff(x)[:, None] * GW[None, :]).ravel()

    def hats(xx, x=x):
        """matrix (len(xx), len(x)) of hat-function values; zero outside [x0, xend]."""
        H = np.zeros((len(xx), len(x)))
        k = np.clip(np.searchsorted(x, xx, side="right") - 1, 0, len(x) - 2)
        t = (xx - x[k]) / (x[k + 1] - x[k])
        ins = (xx >= x[0] - 1e-13) & (xx <= x[-1] + 1e-13)
        H[np.arange(len(xx)), k] = np.where(ins, 1 - t, 0.0); H[np.arange(len(xx)), k + 1] += np.where(ins, t, 0.0)
        return H
    rows = np.where(oJ == J)[0]
    Hrow = np.zeros((len(oJ), len(x))); Hrow[rows] = hats(fwd[J](oE[rows]))
    seeds[J] = dict(x=x, Eg=inv[J](xg), HG=wg[:, None] * hats(xg), Hrow=Hrow)
gJ = np.concatenate([np.full(len(seeds[J]["Eg"]), J) for J in (0, 1)]); gE = np.concatenate([seeds[J]["Eg"] for J in (0, 1)])
B = I3.assemble(a, g, oJ, oE, gJ, gE)                           # columns of the Gauss points on all rows
n0, n1 = len(seeds[0]["x"]), len(seeds[1]["x"]); nS = n0 + n1; nG = len(gJ)
HG = np.zeros((nG, nS)); HG[:len(seeds[0]["Eg"]), :n0] = seeds[0]["HG"]; HG[len(seeds[0]["Eg"]):, n0:] = seeds[1]["HG"]
sJ = np.concatenate([np.zeros(n0, int), np.ones(n1, int)])
direct = np.hstack([seeds[0]["Hrow"], seeds[1]["Hrow"]])        # density added at the rows by u itself
print("   seed unknowns %d (J=0: %d, J=1: %d), Gauss points %d, %.0fs" % (nS, n0, n1, nG, time.time() - t0), flush=True)
nA = len(A["aJ"])
Cseed = B["Rk"][0] @ HG + direct                                # response of each hat coefficient (float, for the LP)
zseed = np.array([float(z) for z in B["zeta"]]) @ HG
Rh = np.hstack([A["Rk"][0], Cseed]); err = np.hstack([A["err"], np.zeros_like(Cseed)])
zeta = np.concatenate([[float(z) for z in A["zeta"]], zseed]); thr0 = float(A["thr0"])
scale = np.maximum(np.abs(A["mO"]), np.exp(4 * np.pi * np.sqrt(a * g))); scale0 = np.exp(4 * np.pi * np.sqrt(a * g))
atom_ok = A["aE"] <= Emax + 1e-9


if "--dump" in sys.argv:
    np.savez("/tmp/seed5_%g_%g.npz" % (a, g), Rh=Rh, err=err, rho0=A["rho0"][0], mO=A["mO"], zeta=zeta, thr0=thr0, scale=scale, scale0=scale0, atom_ok=atom_ok, sJ=sJ, nA=nA,
             oJ=oJ, oE=oE, aJ=A["aJ"], aE=A["aE"], direct=direct, x0=seeds[0]["x"], x1=seeds[1]["x"])
    print("dumped", flush=True); sys.exit(0)


def lp(use0, use1, margin, U=None):
    cols = np.concatenate([np.where(atom_ok)[0], nA + np.where(((sJ == 0) & use0) | ((sJ == 1) & use1))[0]])
    free = cols >= nA
    M = (Rh[:, cols] - err[:, cols]) / scale[:, None]
    b = -A["rho0"][0] / scale + margin * np.minimum(1.0, np.abs(A["mO"]) / scale)
    cs = 1.0 / np.abs(M).max(axis=0); M = M * cs
    r = np.abs(M).max(axis=1); kp = b / r > -1e6
    M2 = M[kp] / r[kp, None]; bb = b[kp] / r[kp]
    zs = zeta[cols] * cs; zn = np.abs(zs).max(); n = M2.shape[1]
    c = np.zeros(n + 1); c[-1] = 1
    res = linprog(c, A_ub=np.hstack([-M2, -np.ones((len(bb), 1))]), b_ub=-bb, A_eq=np.concatenate([zs / zn, [0.0]])[None, :], b_eq=[-thr0 / zn],
                  bounds=[(((None if U is None else -U * scale0 / cs[k]) if f else 0), (None if (U is None or not f) else U * scale0 / cs[k])) for k, f in enumerate(free)] + [(0, None)],
                  method="highs", options={"time_limit": 300})
    if res.status != 0:
        return "undecided(%d)" % res.status, None
    if res.x[-1] > 1e-9:
        return "infeasible (sigma %.2e)" % res.x[-1], None
    d = res.x[:-1] * cs
    # double-double check of all rows: atoms and Gauss-point weights of the seed
    u = np.zeros(nS); u[cols[free] - nA] = d[free]
    dG = HG @ u
    asel = cols[~free]
    wh = np.concatenate([d[~free], dG])[:, None]
    ph, pl = I3.dd_matmul(np.ascontiguousarray(np.hstack([A["Rk"][0][:, asel], B["Rk"][0]])), np.ascontiguousarray(np.hstack([A["Rk"][1][:, asel], B["Rk"][1]])), wh, np.zeros_like(wh))
    rh, _ = I3.dd_addm(A["rho0"][0][:, None], A["rho0"][1][:, None], ph, pl)
    useed = direct @ u                                           # the seed's own density at the rows
    dens = rh[:, 0] + useed - A["err"][:, asel] @ d[~free]
    ratio = (dens - margin * np.minimum(scale, np.abs(A["mO"]))) / scale
    thr = thr0 + zeta[cols] @ d
    info = dict(min_ratio=float(ratio.min()), n_viol=int((ratio < -1e-7).sum()), thr_resid=float(thr), n_atoms=int((d[~free] > 0).sum()), max_atom=float(d[~free].max()),
                u0_min_over_scale=float((u[:n0] / scale[0]).min()), u0_max_over_scale=float((u[:n0] / scale[0]).max()),
                u1_min_over_scale=float((u[n0:] / scale[0]).min()), u1_max_over_scale=float((u[n0:] / scale[0]).max()),
                seed_share_of_density_max=float(np.max(useed / np.maximum(dens, 1e-300))), seed_density_min_over_scale=float((useed / scale).min()))
    if use0 and use1 and margin > 0:
        import pickle
        pickle.dump(dict(a=a, g=g, W=W, aJ=A["aJ"][asel], aE=A["aE"][asel], d=d[~free], x0=seeds[0]["x"], x1=seeds[1]["x"], u0=u[:n0], u1=u[n0:], oJ=oJ, oE=oE, dens=dens, scale=scale, useed=useed),
                    open("seed5_a%g_g%g.pkl" % (a, g), "wb"))
    return "feasible", info


for name, u0, u1 in [("no seeds", False, False), ("J=+-1 seed", False, True), ("scalar seed", True, False), ("both seeds", True, True)]:
    for U in ((None,) if name == "no seeds" else (1.0, 10.0, 1000.0, None)):
        for mg in (margin, 0.0):
            t = time.time()
            tag, info = lp(u0, u1, mg, U)
            print("SEED a %g g %g W %g Emax %g margin %g %-12s |u|<=%s: %s %s (%.0fs)" % (a, g, W, Emax, mg, name, U, tag, json.dumps(info) if info else "", time.time() - t), flush=True)
            with open("seed5_results.jsonl", "a") as f:
                f.write(json.dumps(dict(a=a, g=g, W=W, Emax=Emax, margin=mg, seeds=name, U=U, node_rows=True, result=tag, info=info)) + "\n")
