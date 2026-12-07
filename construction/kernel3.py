"""Double-double kernel (about 30 digits) for pairs with a scalar or spin +-1 index.

Same formula as kernel2:  Q = 2 [ sum_{m<=m0} S(m)/m (cos cos - 1) + sum_{n>=1} T_n(m0) c_n ] + 2 [JJ'!=0] Z(1/2),
with S(m), T_n, Z(1/2) from zconst_dd.pkl (zconst_build.py): spin-1 classes from the modular-invariance fit,
scalar classes from Ramanujan sums and zeta values.  Arguments E, E' are float64 arrays (taken as exact).
Returns (hi, lo) arrays.
"""
import os, pickle
import numpy as np
from numba import njit, prange
import dd
from kernel import c_thr, vacuum_seeds  # noqa: F401

_TAB = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "zconst_dd.pkl"), "rb"))
NT = 30
FOURPI2 = (39.47841760435743, 1.7377549955047287e-15)      # (2 pi)^2, set properly below
JMAX1 = max(k[1] for k in _TAB if k[0] == "k")


def _init():
    import mpmath as mp
    mp.mp.dps = 50
    v = 4 * mp.pi ** 2
    hi = float(v)
    return (hi, float(v - mp.mpf(hi)))


FOURPI2 = _init()


def cls(J, Jp):
    """table key for Z_{J,J'} (needs a scalar or +-1 index)."""
    if J == 0 or Jp == 0:
        return ("s", abs(J) + abs(Jp))
    if Jp == 1:
        return ("k", J)
    if Jp == -1:
        return ("k", -J)
    if J == 1:
        return ("k", Jp)
    if J == -1:
        return ("k", -Jp)
    raise KeyError((J, Jp))


def available(J, Jp):
    try:
        return cls(J, Jp) in _TAB
    except KeyError:
        return False


def const_err(J, Jp):
    return _TAB[cls(J, Jp)]["err"]


@njit(parallel=True, cache=True)
def _qdd(S, T, zh0, zh1, E, El, J, Ep, Epl, Jp, m0, N, f0, f1, addz, add12):
    n1, n2 = len(E), len(Ep)
    hi = np.zeros((n1, n2)); lo = np.zeros((n1, n2))
    m02 = float(m0 * m0)
    for i in prange(n1):
        ep = dd.add((E[i], El[i]), (float(J), 0.0)); em = dd.add((E[i], El[i]), (-float(J), 0.0))
        ak = np.empty((N + 1, 2)); bk = np.empty((N + 1, 2))
        for j in range(n2):
            fp = dd.add((Ep[j], Epl[j]), (float(Jp), 0.0)); fm = dd.add((Ep[j], Epl[j]), (-float(Jp), 0.0))
            al = dd.mul((f0, f1), dd.mul(ep, fp)); be = dd.mul((f0, f1), dd.mul(em, fm))
            s = (0.0, 0.0)
            for m in range(m0, 0, -1):
                mm = float(m * m)
                ca = dd.cosm1_sqrt(dd.divd(al, mm)); cb = dd.cosm1_sqrt(dd.divd(be, mm))
                br = dd.add(dd.add(ca, cb), dd.mul(ca, cb))
                s = dd.add(s, dd.divd(dd.mul((S[m, 0], S[m, 1]), br), float(m)))
            ya = dd.divd(al, -m02); yb = dd.divd(be, -m02)
            pa = (1.0, 0.0); pb = (1.0, 0.0)
            ak[0, 0] = 1.0; ak[0, 1] = 0.0; bk[0, 0] = 1.0; bk[0, 1] = 0.0
            for k_ in range(1, N + 1):
                d_ = float((2 * k_ - 1) * (2 * k_))
                pa = dd.divd(dd.mul(pa, ya), d_); pb = dd.divd(dd.mul(pb, yb), d_)
                ak[k_, 0] = pa[0]; ak[k_, 1] = pa[1]; bk[k_, 0] = pb[0]; bk[k_, 1] = pb[1]
            for n in range(1, N + 1):
                cn = (0.0, 0.0)
                for k_ in range(n + 1):
                    cn = dd.add(cn, dd.mul((ak[k_, 0], ak[k_, 1]), (bk[n - k_, 0], bk[n - k_, 1])))
                s = dd.add(s, dd.mul((T[n, 0], T[n, 1]), cn))
            s = dd.muld(s, 2.0)
            if addz:
                s = dd.add(s, (2.0 * zh0, 2.0 * zh1))
            if add12:
                p = dd.mul((E[i], El[i]), (Ep[j], Epl[j]))
                s = dd.add(s, dd.muld(dd.sqrt(p), 12.0))
            hi[i, j] = s[0]; lo[i, j] = s[1]
    return hi, lo


def Q(J, E, Jp, Ep, R=False, El=None, Epl=None):
    J = int(J); Jp = int(Jp)
    E = np.atleast_1d(np.asarray(E, float)); Ep = np.atleast_1d(np.asarray(Ep, float))
    t = _TAB[cls(J, Jp)]
    amax = (2 * np.pi) ** 2 * max(np.abs(np.outer(E + J, Ep + Jp)).max(), np.abs(np.outer(E - J, Ep - Jp)).max(), 1e-9)
    m0 = 64
    for mm in (16, 32, 64):
        if 4.0 * mm * mm >= amax:
            m0 = mm; break
    assert amax <= 16.0 * m0 * m0, "argument too large for the double-double tables"
    S = np.array(t["S"]); T = np.array(t["T"][m0])
    El = np.zeros_like(E) if El is None else np.atleast_1d(np.asarray(El, float))
    Epl = np.zeros_like(Ep) if Epl is None else np.atleast_1d(np.asarray(Epl, float))
    return _qdd(S, T, t["zh"][0], t["zh"][1], E, El, J, Ep, Epl, Jp, m0, NT, FOURPI2[0], FOURPI2[1], J != 0 and Jp != 0, R and J == 0 and Jp == 0)
