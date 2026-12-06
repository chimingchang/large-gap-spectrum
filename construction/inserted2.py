"""Inserted-level construction with the high-precision kernel (kernel2) and 80-bit band algebra.

Same construction as inserted.py; works for g > 1 (band rows J = 0, +-1, ...).
"""
import os, pickle
import numpy as np
from scipy.optimize import linprog
import kernel2 as k2
from clear import band_nodes

LD = np.longdouble
KBASE = 1e-12    # base kernel allowance per unit atom weight


def kerr_mat(oJ, aJ):
    """allowance for the error of the constants Z_{J,J'}(1/2): 2 (zerr(Jo,Ja) + zerr(Jo,-Ja)) + KBASE."""
    oJ = np.asarray(oJ); aJ = np.asarray(aJ)
    E = np.zeros((len(oJ), len(aJ)))
    for a_ in np.unique(oJ):
        for b_ in np.unique(aJ):
            e = KBASE * (2 if b_ > 0 else 1)
            if a_ * b_ != 0:
                e += 2 * (k2.zdata(int(a_), int(b_))["zerr"] + k2.zdata(int(a_), -int(b_))["zerr"])
            E[np.ix_(oJ == a_, aJ == b_)] = e
    return E


def kern(Jo, Eo, Ji, Ei, fn=None):
    fn = fn or k2.R
    Jo = np.asarray(Jo); Ji = np.asarray(Ji); Eo = np.asarray(Eo, float); Ei = np.asarray(Ei, float)
    out = np.zeros((len(Jo), len(Ji)))
    for a_ in np.unique(Jo):
        ia = np.where(Jo == a_)[0]
        for b_ in np.unique(Ji):
            ib = np.where(Ji == b_)[0]
            out[np.ix_(ia, ib)] = fn(int(a_), Eo[ia], int(b_), Ei[ib])
    return out


def pair(Jo, Eo, Ja, Ea):
    """kernel for the +-J atom pair (single column for J = 0)."""
    M = kern(Jo, Eo, Ja, Ea)
    pos = np.asarray(Ja) > 0
    if pos.any():
        M[:, pos] += kern(Jo, Eo, -np.asarray(Ja)[pos], np.asarray(Ea)[pos])
    return M


def ld_solve(A, B):
    """Gaussian elimination with partial pivoting in 80-bit floats."""
    A = np.array(A, LD); B = np.array(B, LD)
    if B.ndim == 1:
        B = B[:, None]
    n = len(A)
    for i in range(n):
        p = i + int(np.argmax(np.abs(A[i:, i])))
        if p != i:
            A[[i, p]] = A[[p, i]]; B[[i, p]] = B[[p, i]]
        f = A[i + 1:, i] / A[i, i]
        A[i + 1:, i:] -= f[:, None] * A[i, i:][None, :]
        B[i + 1:] -= f[:, None] * B[i][None, :]
    X = np.zeros_like(B)
    for i in range(n - 1, -1, -1):
        X[i] = (B[i] - A[i, i + 1:] @ X[i + 1:]) / A[i, i]
    return X


class Tables:
    """g- and a-independent kernel tables (out x atoms), cached."""
    def __init__(self, Jout=10, Jatom=8, Emax_out=16.0, Emax_atom=10.0, datom=0.05, dout=0.05, tag="K3"):
        self.Jout, self.Jatom = Jout, Jatom
        fn = os.path.join(k2.CACHE, "ins2_%s_%d_%d_%g_%g_%g_%g.pkl" % (tag, Jout, Jatom, Emax_out, Emax_atom, datom, dout))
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
            self.OA = pair(self.oJ, self.oE, self.aJ, self.aE)
            pickle.dump(self.OA, open(fn, "wb"))


def band_system(a, g, nb=40):
    bJ, bE, bw = band_nodes(g, nb)
    cthr = np.array([k2.c_thr(int(j)) for j in bJ])
    P = np.eye(len(bJ)) + kern(bJ, bE, bJ, bE) * bw[None, :]
    mB = np.zeros(len(bJ))
    for Ep, Jp, wt in k2.vacuum_seeds(a):
        mB += wt * kern(bJ, bE, [Jp], [Ep], fn=k2.Q)[:, 0]
    return bJ, bE, bw, cthr, P, mB


def assemble(a, g, oJ, oE, aJ, aE, OA=None, nb=40):
    """rho0, Rk, thr0, zeta in 80-bit: continuum = rho0 + Rk d, threshold = thr0 + zeta d."""
    bJ, bE, bw, cthr, P, mB = band_system(a, g, nb)
    if OA is None:
        OA = pair(oJ, oE, aJ, aE)
    BA = pair(bJ, bE, aJ, aE)
    OB = kern(oJ, oE, bJ, bE)
    mO = np.zeros(len(oJ))
    for Ep, Jp, wt in k2.vacuum_seeds(a):
        mO += wt * kern(oJ, oE, [Jp], [Ep], fn=k2.Q)[:, 0]
    W = -ld_solve(P, np.column_stack([mB, BA]))            # band seeds: column 0 vacuum, then per unit atom
    OBw = np.array(OB, LD) * np.array(bw, LD)[None, :]
    full = OBw @ W
    rho0 = np.array(mO, LD) + full[:, 0]
    Rk = np.array(OA, LD) + full[:, 1:]
    mult = np.where(aJ > 0, 2.0, 1.0)
    tw = (np.array(cthr * bw, LD)) @ W
    thr0 = LD(-6.0) + tw[0]
    zeta = np.array(mult * np.array([k2.c_thr(int(j)) for j in aJ]), LD) + tw[1:]
    return dict(rho0=rho0, Rk=Rk, thr0=thr0, zeta=zeta, W=W, band=(bJ, bE, bw), mO=mO, mult=mult,
                cond=np.linalg.cond(P))


def solve(a, g, K, extra_out=None, margin=0.05, nb=40, method="highs"):
    osel = K.oE > np.maximum(g, K.oJ) + 1e-12
    asel = K.aE >= g + 1e-9
    oJ, oE = K.oJ[osel], K.oE[osel]
    aJ, aE = K.aJ[asel], K.aE[asel]
    OA = K.OA[np.ix_(osel, asel)]
    gJ = np.arange(0, int(np.floor(g + 1e-12)) + 1); gE = np.full(len(gJ), g)
    xJ, xE = [], []
    for J in range(K.Jout + 1):
        if J < g:
            xJ.append(np.full(8, J)); xE.append(g + np.geomspace(1e-5, 0.04, 8))
        else:
            xJ.append(np.full(7, J)); xE.append(J + np.array([0.0, 1e-9, 1e-8, 1e-7, 1e-6, 3e-6, 3e-5]))
    if extra_out is not None and len(extra_out[0]):
        xJ.append(np.asarray(extra_out[0], int)); xE.append(np.asarray(extra_out[1], float))
    xJ, xE = np.concatenate(xJ), np.concatenate(xE)
    OA = np.block([[pair(oJ, oE, gJ, gE), OA], [pair(xJ, xE, gJ, gE), pair(xJ, xE, aJ, aE)]])
    oJ, oE = np.concatenate([oJ, xJ]), np.concatenate([oE, xE])
    aJ, aE = np.concatenate([gJ, aJ]), np.concatenate([gE, aE])
    A = assemble(a, g, oJ, oE, aJ, aE, OA=OA, nb=nb)
    rho0, Rk, thr0, zeta, mO, mult = [A[x] for x in ("rho0", "Rk", "thr0", "zeta", "mO", "mult")]
    floor = np.exp(4 * np.pi * np.sqrt(a * g))
    scale = np.maximum(np.abs(mO), floor)
    Rs = np.array((Rk - kerr_mat(oJ, aJ)) / scale[:, None], float)
    cs = 1.0 / np.abs(Rs).max(axis=0)
    n = len(aJ)
    A_ub = np.hstack([-(Rs * cs[None, :]), -np.ones((len(oJ), 1))])
    b_ub = np.array(rho0 / scale, float) - margin * np.minimum(1.0, np.abs(mO) / scale)
    zs = np.array(zeta, float) * cs; zn = np.abs(zs).max()
    c = np.zeros(n + 1); c[-1] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.concatenate([zs / zn, [0.0]])[None, :], b_eq=[-float(thr0) / zn],
                  bounds=[(0, None)] * (n + 1), method=method)
    out = {"a": a, "g": g, "cond": A["cond"], "status": res.status, "sigma": None, "thr0": float(thr0)}
    if res.status == 0:
        d = res.x[:-1] * cs
        keep = d > 0
        out.update(sigma=res.x[-1], d=d[keep], aJ=aJ[keep], aE=aE[keep])
    return out


def evaluate(a, g, aJ, aE, d, oJ, oE, nb=40):
    """Continuum density at (oJ,oE) for given atoms, threshold residual, MWK part; 80-bit band algebra."""
    A = assemble(a, g, np.asarray(oJ), np.asarray(oE, float), np.asarray(aJ), np.asarray(aE, float), nb=nb)
    dl = np.array(d, LD)
    rho = A["rho0"] + A["Rk"] @ dl
    return np.array(rho, float), A["mO"], float(A["thr0"] + A["zeta"] @ dl), kerr_mat(oJ, aJ) @ np.asarray(d, float)
