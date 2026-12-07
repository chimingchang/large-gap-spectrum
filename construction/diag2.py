"""Dual analysis of an infeasible point: robustness (no allowance, no margin), which rows carry the dual certificate,
and whether atoms outside the range (higher energy, spins up to 13) could break it (reduced costs).
   python3 diag2.py <a> <g> [Emax=24]
"""
import sys, time, json, numpy as np
from scipy.optimize import linprog
import scan4 as S, inserted3 as I3

a, g = float(sys.argv[1]), float(sys.argv[2]); Emax = float(sys.argv[3]) if len(sys.argv) > 3 else 24.0
A = S.build(a, g, S.EXTMAX, 8, thin=4)
oJ, oE = A["oJ"], A["oE"]; cols = np.where(A["aE"] <= Emax + 1e-9)[0]
scale = np.maximum(np.abs(A["mO"]), np.exp(4 * np.pi * np.sqrt(a * g)))
zeta = np.array([float(z) for z in A["zeta"]]); thr0 = float(A["thr0"])
print("thr0 %.6g; zeta by spin (first atom of each):" % thr0, {int(J): round(float(zeta[np.where(A["aJ"] == J)[0][1]]), 4) for J in np.unique(A["aJ"])}, flush=True)

def lp(margin, use_err, colsel):
    R = (A["Rk"][0][:, colsel] - (A["err"][:, colsel] if use_err else 0.0)) / scale[:, None]
    b = -A["rho0"][0] / scale + margin * np.minimum(1.0, np.abs(A["mO"]) / scale)
    cs = 1.0 / np.abs(R).max(axis=0); M = R * cs
    r = np.abs(M).max(axis=1); kp = np.where(b / r > -1e6)[0]
    M = M[kp] / r[kp, None]; bb = b[kp] / r[kp]
    zs = zeta[colsel] * cs; zn = np.abs(zs).max(); n = M.shape[1]
    c = np.zeros(n + 1); c[-1] = 1
    res = linprog(c, A_ub=np.hstack([-M, -np.ones((len(bb), 1))]), b_ub=-bb, A_eq=np.concatenate([zs / zn, [0.0]])[None, :], b_eq=[-thr0 / zn],
                  bounds=[(0, None)] * (n + 1), method="highs", options={"time_limit": 200})
    return res, kp, r, zn

for margin, use_err in [(0.02, True), (0.0, True), (0.0, False), (-0.05, False), (-0.2, False)]:
    res, kp, r, zn = lp(margin, use_err, cols)
    print("LP margin %g allowance %s: status %d sigma %s" % (margin, use_err, res.status, None if res.status else "%.3e" % res.x[-1]), flush=True)

res, kp, r, zn = lp(0.0, False, cols)
if res.status == 0 and res.x[-1] > 1e-9:
    y = -res.ineqlin.marginals; lam = res.eqlin.marginals[0]
    sup = np.where(y > 1e-7 * y.max())[0]
    print("dual support: %d rows; sum y = %.4f; lambda (threshold) = %.4g" % (len(sup), y.sum(), lam))
    for J in np.unique(oJ[kp[sup]]):
        s_ = sup[oJ[kp[sup]] == J]
        print("   J=%d: weight %.4f, E - max(g,J) in [%.3g, %.3g], %d rows; heaviest at E=%s" % (J, y[s_].sum(), (oE[kp[s_]] - max(g, J)).min(), (oE[kp[s_]] - max(g, J)).max(), len(s_),
              np.round(oE[kp[s_[np.argsort(-y[s_])[:4]]]], 4)), flush=True)
    # price atoms outside the range on the support rows
    rows = kp[sup]; yy = y[sup] / r[rows] / scale[rows]            # multiplies the unscaled density response
    # self-check on the LP's own columns: reduced costs must be >= 0, and = 0 on the basic ones
    Rin = A["Rk"][0][np.ix_(rows, cols)]
    rc_in = -(yy @ Rin) - lam * zeta[cols] / zn
    nrm_in = (yy @ np.abs(Rin)) + np.abs(lam * zeta[cols] / zn)
    dsol = res.x[:-1]
    print("   self-check: in-LP columns rel reduced cost min %.2e, max %.2e; on used atoms (d>0, %d) max |rel rc| %.2e" % ((rc_in / nrm_in).min(), (rc_in / nrm_in).max(), (dsol > 0).sum(), np.abs((rc_in / nrm_in)[dsol > 0]).max()), flush=True)
    # same with the opposite sign convention for lambda
    rc2 = -(yy @ Rin) + lam * zeta[cols] / zn
    print("   (other sign: min %.2e, on used atoms max |rel| %.2e)" % ((rc2 / nrm_in).min(), np.abs((rc2 / nrm_in)[dsol > 0]).max()), flush=True)
    print("   zeta range in LP: %.3e .. %.3e, zn %.3e, lam %.3e" % (zeta[cols].min(), zeta[cols].max(), zn, lam), flush=True)
    out = {}
    for Jp in range(0, 14):
        Ec = np.arange(max(Jp, g) + 0.1, 40.0 + 1e-9, 0.1)
        try:
            B = I3.assemble(a, g, oJ[rows], oE[rows], np.full(len(Ec), Jp), Ec)
        except Exception as ex:
            print("   pricing J'=%d failed: %s" % (Jp, repr(ex)[:120]), flush=True); continue
        Rc = B["Rk"][0]; zc = np.array([float(z) for z in B["zeta"]])
        # reduced cost of a new column in min-sigma LP: -(y.R) - lam*zeta/zn ; negative = entering it lowers sigma
        rc = -(yy @ Rc) - lam * zc / zn
        norm = (yy @ np.abs(Rc)) + abs(lam * zc / zn)
        rel = rc / norm
        inr = Ec <= Emax + 1e-9 if Jp <= 8 else np.zeros(len(Ec), bool)
        o = ~inr
        k = np.argmin(np.where(o, rel, 9.0))
        print("   J'=%2d: in-range min rel rc %s; outside range min rel rc %.3e at E'=%.1f (%d of %d outside candidates negative below -1e-6)"
              % (Jp, ("%.2e" % rel[inr].min()) if inr.any() else "-", rel[k], Ec[k], int((rel[o] < -1e-6).sum()), int(o.sum())), flush=True)
