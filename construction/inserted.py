"""Spinning 'band clearing with inserted levels' (real multiplicities).

F = C[vacuum seeds] + C[w] + sum_k d_k C[delta_{(E_k, +-J_k)}],   d_k >= 0, E_k >= g,
with the band seed density w (on 0<E<g, |J|<g) fixed by requiring zero spectrum in the band.
Spectrum above g: atoms d_k (direct terms) + continuum
    rho_J(E) = rho0_J(E) + sum_k d_k r_k(J,E),
and scalar threshold coefficient  -6 + t(w0) + sum_k d_k zeta_k = 0.
The LP finds d >= 0 making rho >= 0 on a grid.  No anchor is used.
"""
import numpy as np, os, pickle
from scipy.optimize import linprog
import kernel as k
from clear import band_nodes, kern

CACHE = k.CACHE


def e_grid(lo, span, n_near=14, step=0.04):
    near = lo + np.geomspace(1e-4, 0.05, n_near)
    far = lo + np.arange(0.05 + step, span + 1e-9, step)
    return np.concatenate([[lo + 1e-6], near, far])


class Kernels:
    """a- and g-independent kernel tables on absolute energy grids (cached)."""
    def __init__(self, Jout=8, Jatom=5, Emax_out=14.0, Emax_atom=6.0, datom=0.05, dout=0.04, tag="A"):
        self.Jout, self.Jatom = Jout, Jatom
        fn = os.path.join(CACHE, "ins_%s_%d_%d_%g_%g_%g_%g.pkl" % (tag, Jout, Jatom, Emax_out, Emax_atom, datom, dout))
        # outputs: rows J = 0..Jout, energies on a global grid plus near-threshold points
        oJ, oE = [], []
        for J in range(Jout + 1):
            E = np.arange(max(J, 0.02), J + Emax_out, dout)
            if J > 0:
                E = np.concatenate([J + np.geomspace(1e-5, dout, 14)[:-1], E[1:]])
            oJ.append(np.full(len(E), J)); oE.append(E)
        self.oJ, self.oE = np.concatenate(oJ), np.concatenate(oE)
        aJ, aE = [], []
        for J in range(Jatom + 1):
            E = np.arange(max(J, datom), Emax_atom + 1e-9, datom)
            aJ.append(np.full(len(E), J)); aE.append(E)
        self.aJ, self.aE = np.concatenate(aJ), np.concatenate(aE)
        if os.path.exists(fn):
            self.OA = pickle.load(open(fn, "rb"))
        else:
            OA = kern(self.oJ, self.oE, self.aJ, self.aE)
            neg = self.aJ > 0
            OA[:, neg] += kern(self.oJ, self.oE, -self.aJ[neg], self.aE[neg])
            self.OA = OA
            pickle.dump(OA, open(fn, "wb"))


KERR = 3e-5   # absolute accuracy of the kernel for J J' != 0 (per unit seed weight)


def solve(a, g, K, extra_out=None, margin=0.0, nb=40, verbose=False):
    bJ, bE, bw = band_nodes(g, nb)
    cthr = np.array([k.c_thr(int(j)) for j in bJ])
    P = np.eye(len(bJ)) + kern(bJ, bE, bJ, bE) * bw[None, :]
    cond = np.linalg.cond(P)
    # select outputs / atoms above g
    osel = K.oE > np.maximum(g, K.oJ) + 1e-12
    asel = K.aE >= g + 1e-9
    oJ, oE = K.oJ[osel], K.oE[osel]
    aJ, aE = K.aJ[asel], K.aE[asel]
    OA = K.OA[np.ix_(osel, asel)]
    # add an atom row exactly at E = g for every |J| <= g, and outputs just above g
    gJ = np.arange(0, int(np.floor(g + 1e-12)) + 1)
    xJ, xE = [], []
    for J in range(K.Jout + 1):
        if J < g:
            xJ.append(np.full(8, J)); xE.append(g + np.geomspace(1e-5, 0.04, 8))
    for J in range(1, K.Jout + 1):                           # exact twist thresholds E = J and thin windows
        if J >= g:
            xJ.append(np.full(7, J)); xE.append(J + np.array([0.0, 1e-9, 1e-8, 1e-7, 1e-6, 3e-6, 3e-5]))
    if extra_out is not None and len(extra_out[0]):
        xJ.append(np.asarray(extra_out[0], int)); xE.append(np.asarray(extra_out[1], float))
    xJ, xE = np.concatenate(xJ), np.concatenate(xE)
    def pair(Jo, Eo, Ja, Ea):
        M = kern(Jo, Eo, Ja, Ea)
        pos = np.asarray(Ja) > 0
        if pos.any():
            M[:, pos] += kern(Jo, Eo, -np.asarray(Ja)[pos], np.asarray(Ea)[pos])
        return M
    gE = np.full(len(gJ), g)
    OA = np.block([[pair(oJ, oE, gJ, gE), OA], [pair(xJ, xE, gJ, gE), pair(xJ, xE, aJ, aE)]])
    oJ, oE = np.concatenate([oJ, xJ]), np.concatenate([oE, xE])
    aJ, aE = np.concatenate([gJ, aJ]), np.concatenate([gE, aE])
    mult = np.where(aJ > 0, 2.0, 1.0)                       # +-J pair
    # band <- atoms, out <- band
    BA = pair(bJ, bE, aJ, aE)
    OB = kern(oJ, oE, bJ, bE)
    # vacuum
    mB = np.zeros(len(bJ)); mO = np.zeros(len(oJ))
    for Ep, Jp, wt in k.vacuum_seeds(a):
        mB += wt * kern(bJ, bE, [Jp], [Ep], fn=k.Q)[:, 0]
        mO += wt * kern(oJ, oE, [Jp], [Ep], fn=k.Q)[:, 0]
    w0 = -np.linalg.solve(P, mB)                # band seed clearing MWK
    WA = -np.linalg.solve(P, BA)                # band seed per unit atom
    rho0 = mO + OB @ (bw * w0)
    Rk = OA + OB @ (bw[:, None] * WA)
    thr0 = -6.0 + np.sum(cthr * bw * w0)
    zeta = mult * np.array([k.c_thr(int(j)) for j in aJ]) + (cthr * bw) @ WA
    # LP: variables d (>=0) and sigma (>=0); minimise sigma
    scale = np.maximum(np.abs(mO), np.exp(4 * np.pi * np.sqrt(a * g)))
    n = len(aJ)
    Rs = (Rk - KERR * mult[None, :]) / scale[:, None]       # robust against kernel error
    cs = 1.0 / np.abs(Rs).max(axis=0)                       # column scale: d = cs * x
    A_ub = np.hstack([-(Rs * cs[None, :]), -np.ones((len(oJ), 1))])
    b_ub = rho0 / scale - margin * np.minimum(1.0, np.abs(mO) / scale)
    zs = zeta * cs
    zn = np.abs(zs).max()
    A_eq = np.concatenate([zs / zn, [0.0]])[None, :]
    b_eq = [-thr0 / zn]
    c = np.zeros(n + 1); c[-1] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * (n + 1), method="highs")
    out = {"a": a, "g": g, "cond": cond, "status": res.status, "sigma": None, "thr0": thr0, "zmax": np.abs(zeta).max()}
    if res.status == 0:
        d = res.x[:-1] * cs
        out.update(sigma=res.x[-1], d=d, aJ=aJ, aE=aE, rho=rho0 + Rk @ d, kerr=KERR * (mult @ d), oJ=oJ, oE=oE, scale=scale,
                   w=w0 + WA @ d, band=(bJ, bE, bw), thr=thr0 + zeta @ d, mwk=mO)
    return out


if __name__ == "__main__":
    import sys, time
    a = float(sys.argv[1]); gs = [float(x) for x in sys.argv[2:]]
    t = time.time(); K = Kernels(); print("kernels", time.time() - t)
    for g in gs:
        t = time.time(); r = solve(a, g, K)
        s = "a=%g g=%.3f cond=%.1e thr0=%.2e zmax=%.1e status=%d sigma=%s" % (a, g, r["cond"], r["thr0"], r["zmax"], r["status"], r["sigma"])
        if r["status"] == 0:
            nz = r["d"] > 1e-9 * r["d"].max()
            s += " atoms=%d min(rho/scale)=%.2e thr=%.1e" % (nz.sum(), (r["rho"] / r["scale"]).min(), r["thr"])
        print(s, "(%.0fs)" % (time.time() - t)); sys.stdout.flush()
