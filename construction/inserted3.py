"""Inserted-level construction with ~30-digit band algebra (g < 2).

Everything that passes through the band inversion (band x band, band x atoms, band x vacuum, out x band,
out x vacuum) uses the double-double kernel3, whose constants come from the modular-invariance fit; the
band system is solved in Arb.  Only out x atom entries with both spins outside {0, +-1} use the float64
kernel2, with an allowance for its constant errors.
"""
import os, pickle
import numpy as np
from numba import njit, prange
from scipy.optimize import linprog
from flint import arb, arb_mat, ctx
import dd, kernel2 as k2, kernel3 as k3
import mpmath as mp

_GL = {}


def gauss_legendre_mp(n):
    """Gauss-Legendre nodes and weights on (-1, 1) to 60 digits."""
    if n not in _GL:
        mp.mp.dps = 60
        x0, _ = np.polynomial.legendre.leggauss(n)
        xs, ws = [], []
        for x in x0:
            x = mp.mpf(float(x))
            for _ in range(6):
                p0, p1 = mp.mpf(1), x
                for k in range(2, n + 1):
                    p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                dp = n * (x * p1 - p0) / (x * x - 1)
                x = x - p1 / dp
            p0, p1 = mp.mpf(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            xs.append(x); ws.append(2 / ((1 - x * x) * dp * dp))
        _GL[n] = (xs, ws)
    return _GL[n]


def band_nodes(g, n):
    """Gauss-Legendre nodes in s = sqrt(E - |J|) for d omega_J on (|J|, g), all |J| < g, to double-double
    accuracy.  Returns J, E (hi), E (lo), weights (list of arb, Jacobian included)."""
    mp.mp.dps = 60
    xs, ws = gauss_legendre_mp(n)
    Js, Eh, El, W = [], [], [], []
    jm = int(np.ceil(g)) - 1
    for J in range(-jm, jm + 1):
        smax = mp.sqrt(mp.mpf(g) - abs(J))
        for x, w in zip(xs, ws):
            s = smax * (x + 1) / 2; wq = smax * w / 2
            E = abs(J) + s * s
            wt = 2 * wq / (s if J == 0 else mp.sqrt(s * s + 2 * abs(J)))
            hi = float(E); Js.append(J); Eh.append(hi); El.append(float(E - mp.mpf(hi)))
            W.append(arb(mp.nstr(wt, 55)))
    return np.array(Js), np.array(Eh), np.array(El), W

BITS = 400
T1ERR = 2e-14      # allowance for the float64 Z(3/2) of pairs not covered by kernel3 (times |al| + |be|)


def kern(Jo, Eo, Ji, Ei, R=True, Eol=None, Eil=None):
    """(hi, lo, err): kernel3 where available, else kernel2 (lo = 0) with err = allowance per unit weight.
    Eol, Eil: optional low parts of double-double energies (band nodes)."""
    Jo = np.asarray(Jo); Ji = np.asarray(Ji); Eo = np.asarray(Eo, float); Ei = np.asarray(Ei, float)
    Eol = np.zeros_like(Eo) if Eol is None else np.asarray(Eol, float)
    Eil = np.zeros_like(Ei) if Eil is None else np.asarray(Eil, float)
    hi = np.zeros((len(Jo), len(Ji))); lo = np.zeros_like(hi); er = np.zeros_like(hi)
    for a_ in np.unique(Jo):
        ia = np.where(Jo == a_)[0]
        for b_ in np.unique(Ji):
            ib = np.where(Ji == b_)[0]
            if k3.available(int(a_), int(b_)):
                h, l = k3.Q(int(a_), Eo[ia], int(b_), Ei[ib], R=R, El=Eol[ia], Epl=Eil[ib])
                hi[np.ix_(ia, ib)] = h; lo[np.ix_(ia, ib)] = l
                er[np.ix_(ia, ib)] = 2 * k3.const_err(int(a_), int(b_))
            else:
                hi[np.ix_(ia, ib)] = (k2.R if R else k2.Q)(int(a_), Eo[ia], int(b_), Ei[ib])
                ab = (2 * np.pi) ** 2 * (np.abs(np.outer(Eo[ia] + a_, Ei[ib] + b_)) + np.abs(np.outer(Eo[ia] - a_, Ei[ib] - b_)))
                er[np.ix_(ia, ib)] = 2 * k2.zdata(int(a_), int(b_))["zerr"] + T1ERR * ab + 1e-15 * np.abs(hi[np.ix_(ia, ib)])
    return hi, lo, er


@njit(parallel=True, cache=True)
def dd_addm(ah, al, bh, bl):
    oh = np.empty_like(ah); ol = np.empty_like(ah)
    for i in prange(ah.shape[0]):
        for j in range(ah.shape[1]):
            s = dd.add((ah[i, j], al[i, j]), (bh[i, j], bl[i, j]))
            oh[i, j] = s[0]; ol[i, j] = s[1]
    return oh, ol


@njit(parallel=True, cache=True)
def dd_matmul(ah, al, bh, bl):
    n, k = ah.shape; m = bh.shape[1]
    oh = np.zeros((n, m)); ol = np.zeros((n, m))
    for i in prange(n):
        for j in range(m):
            s = (0.0, 0.0)
            for t in range(k):
                s = dd.add(s, dd.mul((ah[i, t], al[i, t]), (bh[t, j], bl[t, j])))
            oh[i, j] = s[0]; ol[i, j] = s[1]
    return oh, ol


def pair(Jo, Eo, Ja, Ea, Eol=None):
    """kernel for the +-J atom pair (single column for J = 0)."""
    h, l, e = kern(Jo, Eo, Ja, Ea, Eol=Eol)
    pos = np.asarray(Ja) > 0
    if pos.any():
        h2, l2, e2 = kern(Jo, Eo, -np.asarray(Ja)[pos], np.asarray(Ea)[pos], Eol=Eol)
        hh, ll = dd_addm(np.ascontiguousarray(h[:, pos]), np.ascontiguousarray(l[:, pos]), h2, l2)
        h[:, pos] = hh; l[:, pos] = ll; e[:, pos] += e2
    return h, l, e


def to_arb(h, l):
    return arb(float(h)) + arb(float(l))


def to_dd(v):
    hi = float(v)
    return hi, float(v - arb(hi))


class Tables:
    """g- and a-independent out x atom tables (hi, lo, err), cached."""
    def __init__(self, Jout=10, Jatom=8, Emax_out=16.0, Emax_atom=10.0, datom=0.05, dout=0.05, tag="K4"):
        self.Jout, self.Jatom = Jout, Jatom
        fn = os.path.join(k2.CACHE, "ins3_%s_%d_%d_%g_%g_%g_%g.pkl" % (tag, Jout, Jatom, Emax_out, Emax_atom, datom, dout))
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


def assemble(a, g, oJ, oE, aJ, aE, OA=None, nb=40):
    """continuum = rho0 + Rk d (double-double), threshold = thr0 + zeta d (Arb)."""
    assert g < 2.0, "band rows of spin +-2 need Z_{J,+-2}: not built"
    ctx.prec = BITS
    bJ, bE, bEl, bwa = band_nodes(g, nb)
    bw = np.array([float(w) for w in bwa])
    nB = len(bJ); nA = len(aJ)
    Ph, Pl, _ = kern(bJ, bE, bJ, bE, Eol=bEl, Eil=bEl)
    vac = k3.vacuum_seeds(a)
    def vacsum(Jo, Eo, Eol=None):
        h = np.zeros(len(Jo)); l = np.zeros(len(Jo))
        for Ep, Jp, wt in vac:
            qh, ql, _ = kern(Jo, Eo, [Jp], [Ep], R=False, Eol=Eol)
            hh, ll = dd_addm(h[:, None], l[:, None], wt * qh, wt * ql)
            h, l = hh[:, 0], ll[:, 0]
        return h, l
    mBh, mBl = vacsum(bJ, bE, bEl)
    mOh, mOl = vacsum(oJ, oE)
    BAh, BAl, _ = pair(bJ, bE, aJ, aE, Eol=bEl)
    OBh, OBl, _ = kern(oJ, oE, bJ, bE, Eil=bEl)
    if OA is None:
        OA = pair(oJ, oE, aJ, aE)
    P = arb_mat(nB, nB, [(1 if i == j else 0) + to_arb(Ph[i, j], Pl[i, j]) * bwa[j] for i in range(nB) for j in range(nB)])
    rhs = arb_mat(nB, 1 + nA, [(-to_arb(mBh[i], mBl[i]) if j == 0 else -to_arb(BAh[i, j - 1], BAl[i, j - 1])) for i in range(nB) for j in range(1 + nA)])
    W = P.solve(rhs, algorithm="approx")
    cthr = [arb(float(k3.c_thr(int(j)))) * w for j, w in zip(bJ, bwa)]
    tw = [sum((cthr[i] * W[i, j] for i in range(nB)), arb(0)) for j in range(1 + nA)]
    mult = np.where(aJ > 0, 2.0, 1.0)
    thr0 = arb(-6) + tw[0]
    zeta = [arb(float(mult[k] * k3.c_thr(int(aJ[k])))) + tw[k + 1] for k in range(nA)]
    Wh = np.zeros((nB, 1 + nA)); Wl = np.zeros((nB, 1 + nA))
    for i in range(nB):
        bwi = bwa[i]
        for j in range(1 + nA):
            Wh[i, j], Wl[i, j] = to_dd(bwi * W[i, j])                 # includes the quadrature weight
    Fh, Fl = dd_matmul(OBh, OBl, Wh, Wl)
    r0h, r0l = dd_addm(mOh[:, None], mOl[:, None], np.ascontiguousarray(Fh[:, :1]), np.ascontiguousarray(Fl[:, :1]))
    Rh, Rl = dd_addm(OA[0], OA[1], np.ascontiguousarray(Fh[:, 1:]), np.ascontiguousarray(Fl[:, 1:]))
    cond = float(np.linalg.cond(np.eye(nB) + Ph * bw[None, :]))
    return dict(rho0=(r0h[:, 0], r0l[:, 0]), Rk=(Rh, Rl), err=OA[2], thr0=thr0, zeta=zeta, mO=mOh, mult=mult, cond=cond,
                band=(bJ, bE, bw), seed=(Wh, Wl))


def solve(a, g, K, extra_out=None, margin=0.02, nb=40, method="highs"):
    osel = K.oE > np.maximum(g, K.oJ) + 1e-12
    asel = K.aE >= g + 1e-9
    oJ, oE = K.oJ[osel], K.oE[osel]
    aJ, aE = K.aJ[asel], K.aE[asel]
    OA = tuple(np.ascontiguousarray(x[np.ix_(osel, asel)]) for x in K.OA)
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
    b1 = pair(oJ, oE, gJ, gE); b2 = pair(xJ, xE, gJ, gE); b3 = pair(xJ, xE, aJ, aE)
    OA = tuple(np.ascontiguousarray(np.block([[b1[i], OA[i]], [b2[i], b3[i]]])) for i in range(3))
    oJ, oE = np.concatenate([oJ, xJ]), np.concatenate([oE, xE])
    aJ, aE = np.concatenate([gJ, aJ]), np.concatenate([gE, aE])
    A = assemble(a, g, oJ, oE, aJ, aE, OA=OA, nb=nb)
    mO = A["mO"]
    floor = np.exp(4 * np.pi * np.sqrt(a * g))
    scale = np.maximum(np.abs(mO), floor)
    Rs = (A["Rk"][0] - float(os.environ.get("LGS_ERRFAC", "1")) * A["err"]) / scale[:, None]
    cs = 1.0 / np.abs(Rs).max(axis=0)
    n = len(aJ)
    A_ub = np.hstack([-(Rs * cs[None, :]), -np.ones((len(oJ), 1))])
    b_ub = A["rho0"][0] / scale - margin * np.minimum(1.0, np.abs(mO) / scale)
    zs = np.array([float(z) for z in A["zeta"]]) * cs; zn = np.abs(zs).max()
    c = np.zeros(n + 1); c[-1] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=np.concatenate([zs / zn, [0.0]])[None, :], b_eq=[-float(A["thr0"]) / zn],
                  bounds=[(0, None)] * (n + 1), method=method, options={"time_limit": 150})
    out = {"a": a, "g": g, "cond": A["cond"], "status": res.status, "sigma": None}
    if res.status == 0:
        d = res.x[:-1] * cs
        keep = d > 0
        out.update(sigma=res.x[-1], d=d[keep], aJ=aJ[keep], aE=aE[keep])
    return out


def evaluate(a, g, aJ, aE, d, oJ, oE, nb=40, fix=True):
    """Continuum density (double-double) for given atoms.  With fix=True one scalar weight is re-solved in Arb
    so that the threshold equation holds to working precision; returns the adjusted weights too."""
    aJ = np.asarray(aJ); aE = np.asarray(aE, float)
    A = assemble(a, g, np.asarray(oJ), np.asarray(oE, float), aJ, aE, nb=nb)
    dl = [arb(float(x)) for x in d]
    i0 = None
    if fix:
        cand = [k for k in range(len(d)) if aJ[k] == 0]
        i0 = max(cand, key=lambda k: abs(float(A["zeta"][k])) * d[k])
        rest = A["thr0"] + sum((A["zeta"][k] * dl[k] for k in range(len(d)) if k != i0), arb(0))
        dl[i0] = -rest / A["zeta"][i0]
    thr = A["thr0"] + sum((A["zeta"][k] * dl[k] for k in range(len(d))), arb(0))
    dh = np.zeros((len(d), 1)); dlo = np.zeros((len(d), 1))
    for k in range(len(d)):
        dh[k, 0], dlo[k, 0] = to_dd(dl[k])
    ph, pl = dd_matmul(A["Rk"][0], A["Rk"][1], dh, dlo)
    rh, rl = dd_addm(A["rho0"][0][:, None], A["rho0"][1][:, None], ph, pl)
    kerr = A["err"] @ np.abs(dh[:, 0])
    # size of the cancelling terms, for a double-double roundoff estimate
    mag = np.abs(A["rho0"][0]) + np.abs(A["Rk"][0]) @ np.abs(dh[:, 0])
    return dict(rho=rh[:, 0], rho_lo=rl[:, 0], mO=A["mO"], thr=float(thr), kerr=kerr, mag=mag, d=dh[:, 0], d_lo=dlo[:, 0],
                i0=i0, cond=A["cond"], seed=A["seed"], band=A["band"])
