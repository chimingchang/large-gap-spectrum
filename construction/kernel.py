"""Spectral kernel of the canonical (Keller-Maloney) modular completion.

Conventions follow Chang-Liu-Ma, Sec. 3 (paper/sections/03-local-repair.tex of
chimingchang/modular-bootstrap): reduced function F = sqrt(y)|eta|^2 Z, shifted
energy E = Delta - a, spin J, reference measure d omega_J = dE/sqrt(E^2-J^2).

Q_{J,J'}(E,E') = 2 [JJ'!=0] Z_{J,J'}(1/2)
               + 2 sum_m S(J,J';m)/m [ c(al/m^2) c(be/m^2) - 1 ],
al = (2 pi)^2 (E'+J')(E+J), be = (2 pi)^2 (E'-J')(E-J), c(x) = cos(sqrt(x)).
"""
import math
import os
import numpy as np
from numba import njit, prange
from mpmath import zeta as _zeta

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache")
MMAX = 6000          # direct summation range in m
XS = (600.0, 1200.0, 2400.0)  # Gaussian smoothing scales for Z(1/2) (Aitken triple)
MZ = 13200            # summation range for Z(1/2)


@njit(cache=True)
def _inv_mod(r, m):
    # extended Euclid, gcd(r, m) == 1 assumed
    t0, t1, r0, r1 = 0, 1, m, r
    while r1 != 0:
        q = r0 // r1
        t0, t1 = t1, t0 - q * t1
        r0, r1 = r1, r0 - q * r1
    return t0 % m


@njit(cache=True)
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


@njit(parallel=True, cache=True)
def _kloosterman(J, Jp, M):
    out = np.zeros(M + 1)
    for m in prange(1, M + 1):
        s = 0.0
        for r in range(1, m + 1):
            if _gcd(r, m) == 1:
                rb = _inv_mod(r, m)
                s += math.cos(2.0 * math.pi * ((J * r + Jp * rb) % m) / m)
        out[m] = s
    return out


_KL = {}


def kloosterman(J, Jp, M=MMAX):
    """S(J,J';m) for m = 0..M (index 0 unused). Real; symmetric in (J,J')."""
    a, b = sorted((int(J), int(Jp)))
    if a < 0 and (b <= 0 or -a > b):      # S(J,J') = S(-J,-J')
        a, b = sorted((-a, -b))
    key = (a, b, M)
    if key not in _KL:
        os.makedirs(CACHE, exist_ok=True)
        fn = os.path.join(CACHE, "kl_%d_%d_%d.npy" % key)
        if os.path.exists(fn):
            _KL[key] = np.load(fn)
        else:
            _KL[key] = _kloosterman(a, b, M)
            np.save(fn, _KL[key])
    return _KL[key]


def _sigma(n, k):
    n = abs(n)
    return sum(d ** k for d in range(1, n + 1) if n % d == 0)


def dirichlet_ramanujan(J, s):
    """sum_m S(J,0;m) m^{-s}: zeta(s-1)/zeta(s) if J=0 else sigma_{1-s}(J)/zeta(s)."""
    if J == 0:
        return float(_zeta(s - 1) / _zeta(s))
    return float(_sigma(J, 1 - s) / _zeta(s))


_ZH = {}


def zeta_half(J, Jp):
    """Continued Kloosterman zeta value Z_{J,J'}(1/2) = 'sum_m S/m' (JJ' != 0).

    Evaluated as the X -> infinity limit of sum_m S(m)/m exp(-(m/X)^2); the
    poles at s = 1/2 +- i t_j are suppressed by |Gamma(i t_j)| < 3e-7. The
    remaining correction decays like X^-1.7 (observed); Aitken extrapolation
    over X = 600, 1200, 2400 reproduces the X = 4800 trend to about 2e-5.
    """
    a, b = sorted((int(J), int(Jp)))
    if a < 0 and (b <= 0 or -a > b):
        a, b = sorted((-a, -b))
    key = (a, b)
    if key not in _ZH:
        S = kloosterman(a, b, MZ)
        m = np.arange(1, MZ + 1)
        v = [np.sum(S[1:] / m * np.exp(-(m / X) ** 2)) for X in XS]
        d1, d2 = v[1] - v[0], v[2] - v[1]
        _ZH[key] = (v[2] + d2 * d2 / (d1 - d2), v)
    return _ZH[key][0]


@njit(cache=True)
def _c(x):
    if x >= 0.0:
        return math.cos(math.sqrt(x))
    return math.cosh(math.sqrt(-x))


@njit(parallel=True, cache=True)
def _qsum(S, al, be, M):
    n1, n2 = al.shape
    out = np.zeros((n1, n2))
    for i in prange(n1):
        for j in range(n2):
            a_, b_ = al[i, j], be[i, j]
            s = 0.0
            for m in range(M, 0, -1):
                im2 = 1.0 / (m * m)
                xa, xb = a_ * im2, b_ * im2
                if abs(xa) < 1e-3 and abs(xb) < 1e-3:
                    br = (-(xa + xb) / 2 + (xa * xa + xb * xb + 6 * xa * xb) / 24
                          - (xa ** 3 + 15 * xa * xa * xb + 15 * xa * xb * xb + xb ** 3) / 720)
                else:
                    br = _c(xa) * _c(xb) - 1.0
                s += S[m] / m * br
            out[i, j] = s
    return out


def Q(J, E, Jp, Ep, M=MMAX):
    """Kernel matrix Q_{J,J'}(E_i, E'_j) (density w.r.t. d omega_J)."""
    E = np.atleast_1d(np.asarray(E, float))
    Ep = np.atleast_1d(np.asarray(Ep, float))
    al = (2 * np.pi) ** 2 * np.outer(E + J, Ep + Jp)
    be = (2 * np.pi) ** 2 * np.outer(E - J, Ep - Jp)
    S = kloosterman(J, Jp, max(M, MZ))[:M + 1]
    out = _qsum(S, al, be, M)
    if J == 0 or Jp == 0:
        # tail m > M from the Taylor expansion, using exact Dirichlet series
        Jn = J if Jp == 0 else Jp
        m = np.arange(1, M + 1)
        t3 = dirichlet_ramanujan(Jn, 3) - np.sum(S[1:] / m ** 3.0)
        t5 = dirichlet_ramanujan(Jn, 5) - np.sum(S[1:] / m ** 5.0)
        out += -(al + be) / 2 * t3 + (al * al + be * be + 6 * al * be) / 24 * t5
    out *= 2.0
    if J != 0 and Jp != 0:
        out += 2.0 * zeta_half(J, Jp)
    return out


def R(J, E, Jp, Ep, M=MMAX):
    """R = Q + 12 g g', g_J(E) = delta_{J0} sqrt(E)."""
    out = Q(J, E, Jp, Ep, M)
    if J == 0 and Jp == 0:
        out = out + 12.0 * np.sqrt(np.outer(np.atleast_1d(E), np.atleast_1d(Ep)))
    return out


def c_thr(Jp):
    """threshold coefficient c_{J'}: -1 for scalar, 2 d(|J'|) otherwise."""
    return -1.0 if Jp == 0 else 2.0 * _sigma(Jp, 0)


def vacuum_seeds(a):
    """Vacuum character sqrt(y) e^{2 pi a y}|1-q|^2 as seeds (E', J', weight)."""
    return [(-a, 0, 1.0), (1 - a, 1, -1.0), (1 - a, -1, -1.0), (2 - a, 0, 1.0)]


def mwk_density(a, J, E, M=MMAX):
    """MWK continuum density of spin J w.r.t. d omega_J (the atom -6 at (0,0) aside)."""
    E = np.atleast_1d(np.asarray(E, float))
    out = np.zeros_like(E)
    for Ep, Jp, w in vacuum_seeds(a):
        out += w * Q(J, E, Jp, [Ep], M)[:, 0]
    return out
