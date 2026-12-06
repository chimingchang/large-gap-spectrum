"""Fast Kloosterman sums S(J,J';m), m <= M, via twisted multiplicativity over prime powers."""
import math, os
import numpy as np
from numba import njit, prange

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache")


@njit(cache=True)
def _spf(M):
    spf = np.zeros(M + 1, np.int64)
    for i in range(2, M + 1):
        if spf[i] == 0:
            for j in range(i, M + 1, i):
                if spf[j] == 0:
                    spf[j] = i
    return spf


@njit(cache=True)
def _inv(r, m):
    t0, t1, r0, r1 = 0, 1, m, r % m
    while r1 != 0:
        q = r0 // r1
        t0, t1 = t1, t0 - q * t1
        r0, r1 = r1, r0 - q * r1
    return t0 % m


@njit(cache=True)
def _S_pp(a, b, q, p):
    """S(a,b;q) for a prime power q = p^k, by direct summation."""
    a %= q; b %= q
    s = 0.0
    w = 2.0 * math.pi / q
    if q == p:
        inv = np.empty(q, np.int64)
        inv[1] = 1
        s += math.cos(w * ((a + b) % q))
        for r in range(2, q):
            inv[r] = (q - (q // r) * inv[q % r] % q) % q
            s += math.cos(w * ((a * r + b * inv[r]) % q))
        return s
    for r in range(1, q):
        if r % p != 0:
            s += math.cos(w * ((a * r + b * _inv(r, q)) % q))
    return s


@njit(parallel=True, cache=True)
def _kl(J, Jp, M, spf):
    out = np.zeros(M + 1)
    out[1] = 1.0
    for m in prange(2, M + 1):
        val = 1.0
        rest = m
        while rest > 1:
            p = spf[rest]; q = 1
            while rest % p == 0:
                rest //= p; q *= p
            c = _inv((m // q) % q, q) if q < m else 1
            val *= _S_pp((J % q) * c, (Jp % q) * c, q, p)
        out[m] = val
    return out


_SPF = {}
_MEM = {}


def kloosterman(J, Jp, M):
    a, b = sorted((int(J), int(Jp)))
    if a < 0 and (b <= 0 or -a > b):
        a, b = sorted((-a, -b))
    key = (a, b, M)
    if key in _MEM:
        return _MEM[key]
    fn = os.path.join(CACHE, "klf_%d_%d_%d.npy" % key)
    if os.path.exists(fn):
        _MEM[key] = np.load(fn)
    else:
        if M not in _SPF:
            _SPF[M] = _spf(M)
        _MEM[key] = _kl(a, b, M, _SPF[M])
        os.makedirs(CACHE, exist_ok=True)
        np.save(fn, _MEM[key])
    return _MEM[key]
