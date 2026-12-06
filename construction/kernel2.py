"""High-precision spectral kernel of the canonical modular completion.

Q_{J,J'}(E,E') = 2 sum_{n>=0} Z_{J,J'}(n+1/2) c_n(al,be),
   c_n = sum_{k+l=n} (-al)^k (-be)^l / ((2k)! (2l)!),   c_0 -> [J J' != 0],
al = (2 pi)^2 (E'+J')(E+J), be = (2 pi)^2 (E'-J')(E-J),  Z(s) = sum_m S(J,J';m) m^{-2s}.
(Expanding cos(sqrt(x)) in the original m-sum.)  It is evaluated as
   sum_{m<=m0} S(m)/m [cos cos - 1]  +  sum_{n>=1} T_n(m0) c_n  +  [JJ'!=0] Z(1/2),
with tails T_n(m0) = sum_{m>m0} S(m) m^{-(2n+1)}.  For n <= 2 (and Z(1/2)) the sums are taken with
a smooth cutoff phi(m/X) whose Mellin transform is exp(sigma^2 z^2/2)/z * prod_{i<=K}(1+z/i): the
zeros remove the X^-i corrections from the trivial poles, the Gaussian removes the Maass poles.
Accuracy: everything except Z(1/2) about 1e-13; Z(1/2) see params() (1e-14 ... 1e-8, worse at high spin).
"""
import math, os, pickle
import numpy as np
from numba import njit, prange
from numpy.polynomial import hermite_e as He, polynomial as Pl
from scipy.special import ndtr
import kloost
from kernel import c_thr, vacuum_seeds, _sigma  # noqa: F401

CACHE = kloost.CACHE
# Smoothing parameters (M, X, sigma, K).  The corrections left after the K Mellin zeros are an asymptotic
# series in x = 4 pi^2 |J J'| / X with terms ~ x^i exp(sigma^2 i^2 / 2) / (i!)^2, so X must grow with |J J'|;
# M / X must be large enough for the log-normal tail, and sigma >= 0.62 is needed to push the zeta-zero
# poles down (sigma = 0.5 leaves 1e-8 .. 1e-7 at |JJ'| ~ 30).  With M = 2e5: ~1e-14 for |JJ'| <= 2,
# ~1e-11 for |JJ'| <= 14, 1e-9 .. 1e-6 above (zdata()['zerr'] holds an estimate from rescaling X).
MSUM = 200000


def params(a, b):
    p = abs(a * b)
    if p == 0:
        return (70000, 700.0, 0.5, 6)      # Ramanujan sums: no Z(1/2) term, n >= 1 good to 1e-14
    if p <= 2:
        return (MSUM, 400.0, 0.66, 12)
    if p <= 14:
        return (MSUM, 1000.0, 0.62, 14)
    return (MSUM, float(min(max(1600.0, 46.0 * p), 6000.0)), 0.58, 14)


M0S = (32, 64, 128, 256, 512, 1024, 2048)
NMAX = 28


def _phi_parts(x, SIG, KZ):
    """returns (phi, 1 - phi) evaluated without cancellation."""
    u = np.log(x) / SIG
    p = np.array([1.0])
    for i in range(1, KZ + 1):
        p = Pl.polymul(p, [1.0, -1.0 / i])
    corr = np.zeros_like(u)
    pdf = np.exp(-u * u / 2) / np.sqrt(2 * np.pi)
    for j in range(1, KZ + 1):
        c = np.zeros(j); c[j - 1] = 1.0
        corr += p[j] * SIG ** (-j) * (-(-1) ** (j - 1)) * He.hermeval(u, c) * pdf
    return ndtr(-u) + corr, ndtr(u) - corr


_Z = {}


def zdata(J, Jp):
    a, b = sorted((int(J), int(Jp)))
    if a < 0 and (b <= 0 or -a > b):
        a, b = sorted((-a, -b))
    key = (a, b)
    if key in _Z:
        return _Z[key]
    M, XS, SIG, KZ = params(a, b)
    if a * b == 0:
        fn = os.path.join(CACHE, "zd_%d_%d_%d_%g_%g_%d.pkl" % (a, b, M, XS, SIG, KZ))
    else:
        fn = os.path.join(CACHE, "zd3_%d_%d_%d_%g_%g_%d.pkl" % (a, b, M, XS, SIG, KZ))
    if os.path.exists(fn):
        _Z[key] = pickle.load(open(fn, "rb")); return _Z[key]
    S = kloost.kloosterman(a, b, M)
    m = np.arange(1, M + 1.0)
    ph, omph = _phi_parts(m / XS, SIG, KZ)
    # n = 1: the trivial corrections carry an extra 1/X, so a wide, mild cutoff is accurate for all spins;
    # n >= 2: the plain tail converges (error < 1e-20).  For J J' = 0 keep the validated n <= 2 smoothing.
    ph1, omph1 = (ph, omph) if a * b == 0 else _phi_parts(m / 4000.0, 0.5, 10)
    T = {}
    for m0 in M0S:
        t = np.zeros(NMAX + 1)
        for n in range(0, NMAX + 1):
            wgt = S[1:] / m ** (2 * n + 1)
            if n == 0 or (n == 2 and a * b == 0):
                t[n] = np.sum((wgt[m0:] * ph[m0:])[::-1]) - np.sum(wgt[:m0] * omph[:m0])
            elif n == 1:
                t[n] = np.sum((wgt[m0:] * ph1[m0:])[::-1]) - np.sum(wgt[:m0] * omph1[:m0])
            else:
                t[n] = np.sum(wgt[m0:][::-1])
        T[m0] = t * (float(m0) ** (2 * np.arange(NMAX + 1)))        # scaled: T_n m0^{2n}
    zh = zerr = 0.0
    if a * b != 0:
        zh = np.sum((S[1:] / m * ph)[::-1])
        ph2, _ = _phi_parts(m / (0.8 * XS), SIG, KZ)          # error estimate: change the cutoff scale
        zerr = abs(np.sum((S[1:] / m * ph2)[::-1]) - zh) + 1e-14
    _Z[key] = {"S": S[:M0S[-1] + 1].copy(), "T": T, "zhalf": zh, "zerr": zerr}
    pickle.dump(_Z[key], open(fn, "wb"))
    kloost._MEM.pop((a, b, M), None)
    return _Z[key]


@njit(cache=True)
def _c(x):
    if x >= 0.0:
        return math.cos(math.sqrt(x))
    return math.cosh(math.sqrt(-x))


@njit(parallel=True, cache=True)
def _qeval(S, Ts, al, be, m0, N):
    n1, n2 = al.shape
    out = np.zeros((n1, n2))
    fact = np.ones(2 * N + 2)
    for i in range(1, 2 * N + 2):
        fact[i] = fact[i - 1] * i
    for i in prange(n1):
        ak = np.empty(N + 1); bk = np.empty(N + 1)
        for j in range(n2):
            a_, b_ = al[i, j], be[i, j]
            s = 0.0
            for m in range(m0, 0, -1):
                im2 = 1.0 / (m * m)
                xa, xb = a_ * im2, b_ * im2
                if abs(xa) < 1e-3 and abs(xb) < 1e-3:
                    br = (-(xa + xb) / 2 + (xa * xa + xb * xb + 6 * xa * xb) / 24
                          - (xa ** 3 + 15 * xa * xa * xb + 15 * xa * xb * xb + xb ** 3) / 720
                          + (xa ** 4 + 28 * xa ** 3 * xb + 70 * xa * xa * xb * xb + 28 * xa * xb ** 3 + xb ** 4) / 40320)
                else:
                    br = _c(xa) * _c(xb) - 1.0
                s += S[m] / m * br
            ya, yb = -a_ / (m0 * m0), -b_ / (m0 * m0)
            pa = 1.0; pb = 1.0
            for k_ in range(N + 1):
                ak[k_] = pa / fact[2 * k_]; bk[k_] = pb / fact[2 * k_]
                pa *= ya; pb *= yb
            for n in range(1, N + 1):
                cn = 0.0
                for k_ in range(n + 1):
                    cn += ak[k_] * bk[n - k_]
                s += Ts[n] * cn
            out[i, j] = s
    return out


def Q(J, E, Jp, Ep, M=None):
    E = np.atleast_1d(np.asarray(E, float)); Ep = np.atleast_1d(np.asarray(Ep, float))
    al = (2 * np.pi) ** 2 * np.outer(E + J, Ep + Jp)
    be = (2 * np.pi) ** 2 * np.outer(E - J, Ep - Jp)
    z = zdata(J, Jp)
    amax = max(np.abs(al).max(), np.abs(be).max(), 1.0)
    m0 = M0S[-1]
    for mm in M0S:
        if mm * mm * 4.0 >= amax:
            m0 = mm; break
    out = 2.0 * _qeval(z["S"], z["T"][m0], al, be, m0, NMAX)
    if J != 0 and Jp != 0:
        out += 2.0 * z["zhalf"]
    return out


def R(J, E, Jp, Ep, M=None):
    out = Q(J, E, Jp, Ep)
    if J == 0 and Jp == 0:
        out = out + 12.0 * np.sqrt(np.outer(np.atleast_1d(E), np.atleast_1d(Ep)))
    return out
