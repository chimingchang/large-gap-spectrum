"""Leverage of J != 0 homogeneous directions (density a_J cos(t arccosh(E/|J|)) d omega on spin J, no scalar part: the shape of a
Maass cusp form) against the dual certificate of the no-seed LP.   python3 maasstest.py /tmp/seed5_1_0.7.npz"""
import sys, numpy as np
from scipy.optimize import linprog
D = dict(np.load(sys.argv[1])); nA = int(D["nA"]); scale = D["scale"]; oJ, oE = D["oJ"], D["oE"]
ongrid = (np.abs(D["aE"] / 0.1 - np.round(D["aE"] / 0.1)) < 1e-6) | (np.arange(nA) < 1)
cols = np.where((D["aE"] <= 10 + 1e-9) & ongrid)[0]
M = (D["Rh"][:, cols] - D["err"][:, cols]) / scale[:, None]; b = -D["rho0"] / scale
cs = 1.0 / np.abs(M).max(axis=0); M = M * cs; r = np.abs(M).max(axis=1); kp = np.where(b / r > -1e6)[0]
M2 = M[kp] / r[kp, None]; bb = b[kp] / r[kp]; zs = D["zeta"][cols] * cs; zn = np.abs(zs).max(); n = M2.shape[1]
c = np.zeros(n + 1); c[-1] = 1
res = linprog(c, A_ub=np.hstack([-M2, -np.ones((len(bb), 1))]), b_ub=-bb, A_eq=np.concatenate([zs / zn, [0.0]])[None, :], b_eq=[-float(D["thr0"]) / zn], bounds=[(0, None)] * (n + 1), method="highs")
print("status", res.status, "sigma", res.x[-1])
y = -res.ineqlin.marginals; rows = kp; yy = y / r[rows] / scale[rows]
for J in range(0, 6):
    print("  dual weight on J=%d rows: %.4f" % (J, y[oJ[rows] == J].sum()))
ts = np.arange(0.0, 40.001, 0.05)
for J in (1, 2, 3):
    sel = oJ[rows] == J
    th = np.arccosh(np.maximum(oE[rows][sel] / J, 1.0))
    C = np.cos(np.outer(ts, th))
    rc = C @ yy[sel]; nrm = np.abs(C) @ yy[sel]
    # in units of sigma: column normalised to density = scale0 at threshold
    eff = rc * float(D["scale0"])
    k = np.argsort(-np.abs(rc / nrm))[:5]
    print("J=%d: max |rel reduced cost| over t in [0,40]: %.3f at t=%.2f; values at Maass even eigenvalues 13.78, 17.74, 19.42: %s; at t=0: %.3f"
          % (J, np.abs(rc / nrm).max(), ts[np.argmax(np.abs(rc / nrm))], np.round([(rc / nrm)[np.argmin(np.abs(ts - t))] for t in (13.78, 17.74, 19.42)], 3), (rc / nrm)[0]))
    print("      sigma change per unit (threshold density = e^{4 pi sqrt(a g)}): at t=13.78: %.3f, 17.74: %.3f, 19.42: %.3f; max over t %.3f"
          % tuple([eff[np.argmin(np.abs(ts - t))] for t in (13.78, 17.74, 19.42)] + [np.abs(eff).max()]))
