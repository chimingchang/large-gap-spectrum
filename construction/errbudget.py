"""First-order propagation of kernel-constant errors through the band inversion.

For a pair class {(A,B),(B,A),(-A,-B),(-B,-A)} the uncertain constants are
  n = 0:  Z_{A,B}(1/2)      -> dQ = 2
  n = 1:  T_1 (i.e. Z(3/2)) -> dQ = -(al + be)
response(o) = d rho(o) / d constant, for a given solution (atoms d).
"""
import sys, pickle, numpy as np
import inserted2 as I2, kernel2 as k2, verify2 as V
LD = np.longdouble


def canon(J, Jp):
    a, b = sorted((int(J), int(Jp)))
    if a < 0 and (b <= 0 or -a > b):
        a, b = sorted((-a, -b))
    return a, b


def dK(Jo, Eo, Ji, Ei, cls, n):
    Jo = np.asarray(Jo); Ji = np.asarray(Ji); Eo = np.asarray(Eo, float); Ei = np.asarray(Ei, float)
    out = np.zeros((len(Jo), len(Ji)))
    for a_ in np.unique(Jo):
        for b_ in np.unique(Ji):
            if canon(a_, b_) != cls:
                continue
            ia = np.where(Jo == a_)[0]; ib = np.where(Ji == b_)[0]
            if n == 0:
                v = 2.0 * np.ones((len(ia), len(ib)))
            else:
                v = -(2 * np.pi) ** 2 * (np.outer(Eo[ia] + a_, Ei[ib] + b_) + np.outer(Eo[ia] - a_, Ei[ib] - b_))
            out[np.ix_(ia, ib)] = v
    return out


def dpair(Jo, Eo, Ja, Ea, cls, n):
    M = dK(Jo, Eo, Ja, Ea, cls, n)
    pos = np.asarray(Ja) > 0
    if pos.any():
        M[:, pos] += dK(Jo, Eo, -np.asarray(Ja)[pos], np.asarray(Ea)[pos], cls, n)
    return M


def responses(a, g, aJ, aE, d, oJ, oE, nb=40):
    bJ, bE, bw, cthr, P, mB = I2.band_system(a, g, nb)
    BA = I2.pair(bJ, bE, aJ, aE)
    OB = I2.kern(oJ, oE, bJ, bE)
    Pinv = I2.ld_solve(P, np.eye(len(bJ)))
    w = -Pinv @ (np.array(mB, LD) + np.array(BA, LD) @ np.array(d, LD))
    s = np.array(bw, LD) * w
    G = (np.array(OB, LD) * np.array(bw, LD)[None, :]) @ Pinv          # out <- band rhs
    vac = k2.vacuum_seeds(a)
    vJ = np.array([v[1] for v in vac]); vE = np.array([v[0] for v in vac]); vw = np.array([v[2] for v in vac])
    spins_in = set(aJ.tolist()) | set((-aJ).tolist()) | set(bJ.tolist()) | set(vJ.tolist())
    spins_out = set(oJ.tolist()) | set(bJ.tolist())
    classes = sorted({canon(x, y) for x in spins_out for y in spins_in if x * y != 0 or True})
    res = {}
    dl = np.array(d, LD)
    for cls in classes:
        for n in (0, 1):
            if n == 0 and cls[0] * cls[1] == 0:
                continue
            dOA = dpair(oJ, oE, aJ, aE, cls, n); dOB = dK(oJ, oE, bJ, bE, cls, n)
            dBA = dpair(bJ, bE, aJ, aE, cls, n); dBB = dK(bJ, bE, bJ, bE, cls, n)
            dmB = dK(bJ, bE, vJ, vE, cls, n) @ vw; dmO = dK(oJ, oE, vJ, vE, cls, n) @ vw
            r = dmO + dOA @ dl + dOB @ s - G @ (dmB + dBA @ dl + dBB @ s)
            res[(cls, n)] = np.array(r, float)
    return res, np.array(s, float)


if __name__ == "__main__":
    r = pickle.load(open(sys.argv[1], "rb")); a, g = float(r["a"]), float(r["g"])
    Jmax = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    oJ = np.concatenate([np.full(len(V.fine_grid(g, J)), J) for J in range(Jmax + 1)])
    oE = np.concatenate([V.fine_grid(g, J) for J in range(Jmax + 1)])
    rho, mO, thr, kerr = I2.evaluate(a, g, r["aJ"], r["aE"], r["d"], oJ, oE)
    sc = np.maximum(np.abs(mO), np.exp(4 * np.pi * np.sqrt(a * g)))
    res, s = responses(a, g, r["aJ"], r["aE"], r["d"], oJ, oE)
    print("band seed max |s| %.2e, max d %.2e, min rho/scale %.2e" % (np.abs(s).max(), r["d"].max(), (rho / sc).min()))
    tot = np.zeros(len(oJ)); rows = []
    for (cls, n), v in res.items():
        eps = (k2.zdata(*cls).get("zerr", 0.0) if n == 0 else 1e-14)
        rel = np.abs(v) / np.maximum(rho, 1e-300)       # relative to the density itself
        rows.append((np.max(rel) * eps, cls, n, np.max(rel), eps)); tot += np.abs(v) * eps
    rows.sort(reverse=True)
    print("largest contributions  (max |d rho|/rho per unit error, assumed eps, product):")
    for x in rows[:25]:
        print("  pair %s n=%d  unit response %.2e  eps %.1e  -> %.2e" % (x[1], x[2], x[3], x[4], x[0]))
    print("total first-order bound, max over grid of sum|d rho|/rho: %.3e" % np.max(tot / np.maximum(rho, 1e-300)))
    pickle.dump({"rows": rows}, open("/tmp/budget.pkl", "wb"))
