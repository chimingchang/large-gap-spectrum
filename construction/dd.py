"""Double-double arithmetic (about 31 digits) for numba.  A number is a tuple (hi, lo)."""
import math
import numpy as np
from numba import njit

_SPLIT = 134217729.0
PI2_HI, PI2_LO = 1.5707963267948966, 6.123233995736766e-17          # pi/2
LN2_HI, LN2_LO = 0.6931471805599453, 2.3190468138462996e-17


@njit(cache=True, inline="always")
def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@njit(cache=True, inline="always")
def quick(a, b):
    s = a + b
    return s, b - (s - a)


@njit(cache=True, inline="always")
def two_prod(a, b):
    p = a * b
    t = _SPLIT * a; ah = t - (t - a); al = a - ah
    t = _SPLIT * b; bh = t - (t - b); bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@njit(cache=True, inline="always")
def add(a, b):
    s1, s2 = two_sum(a[0], b[0])
    t1, t2 = two_sum(a[1], b[1])
    s2 += t1
    s1, s2 = quick(s1, s2)
    s2 += t2
    return quick(s1, s2)


@njit(cache=True, inline="always")
def neg(a):
    return (-a[0], -a[1])


@njit(cache=True, inline="always")
def sub(a, b):
    return add(a, (-b[0], -b[1]))


@njit(cache=True, inline="always")
def mul(a, b):
    p, e = two_prod(a[0], b[0])
    e += a[0] * b[1] + a[1] * b[0]
    return quick(p, e)


@njit(cache=True, inline="always")
def muld(a, b):
    p, e = two_prod(a[0], b)
    e += a[1] * b
    return quick(p, e)


@njit(cache=True, inline="always")
def div(a, b):
    q1 = a[0] / b[0]
    r = sub(a, muld(b, q1))
    q2 = r[0] / b[0]
    r = sub(r, muld(b, q2))
    q3 = r[0] / b[0]
    s = quick(q1, q2)
    return add(s, (q3, 0.0))


@njit(cache=True, inline="always")
def divd(a, b):
    q1 = a[0] / b
    p, e = two_prod(q1, b)
    r = sub(a, (p, e))
    q2 = r[0] / b
    p, e = two_prod(q2, b)
    r = sub(r, (p, e))
    q3 = r[0] / b
    s = quick(q1, q2)
    return add(s, (q3, 0.0))


@njit(cache=True, inline="always")
def sqrt(a):
    if a[0] <= 0.0:
        return (0.0, 0.0)
    x = 1.0 / math.sqrt(a[0])
    ax = a[0] * x
    p = two_prod(ax, ax)
    d = sub(a, p)
    return add((ax, 0.0), (d[0] * (x * 0.5), 0.0))


@njit(cache=True)
def sincos(x):
    """(sin x, cos x) for a double-double x, |x| < ~1e6."""
    k = math.floor(x[0] / PI2_HI + 0.5)
    r = sub(x, muld((PI2_HI, PI2_LO), k))
    # Taylor on r/8, then triple-angle-free doubling (3 times)
    r = muld(r, 0.125)
    r2 = mul(r, r)
    s = (0.0, 0.0); c = (0.0, 0.0)
    ts = r; tc = (1.0, 0.0)
    for i in range(0, 14):
        c = add(c, tc); s = add(s, ts)
        tc = divd(mul(tc, r2), -float((2 * i + 1) * (2 * i + 2)))
        ts = divd(mul(ts, r2), -float((2 * i + 2) * (2 * i + 3)))
    for _ in range(3):
        s2 = muld(mul(s, c), 2.0)
        c2 = sub(muld(mul(c, c), 2.0), (1.0, 0.0))
        s = s2; c = c2
    kk = int(k) % 4
    if kk == 0:
        return s, c
    if kk == 1:
        return c, neg(s)
    if kk == 2:
        return neg(s), neg(c)
    return neg(c), s


@njit(cache=True)
def exp(x):
    k = math.floor(x[0] / LN2_HI + 0.5)
    r = sub(x, muld((LN2_HI, LN2_LO), k))
    r = muld(r, 1.0 / 256.0)
    s = (1.0, 0.0); t = (1.0, 0.0)
    for i in range(1, 16):
        t = divd(mul(t, r), float(i))
        s = add(s, t)
    for _ in range(8):
        s = mul(s, s)
    f = math.ldexp(1.0, int(k))
    return (s[0] * f, s[1] * f)


@njit(cache=True)
def cosm1_sqrt(x):
    """cos(sqrt(x)) - 1 for double-double x of either sign (cosh(sqrt(-x)) - 1 for x < 0), without cancellation."""
    if abs(x[0]) < 2.0:
        s = (0.0, 0.0); t = (1.0, 0.0)
        for i in range(1, 26):
            t = divd(mul(t, x), -float((2 * i - 1) * (2 * i)))
            s = add(s, t)
        return s
    if x[0] > 0:
        sn, cs = sincos(sqrt(x))
        return sub(cs, (1.0, 0.0))
    r = sqrt(neg(x))
    e = exp(r)
    ei = div((1.0, 0.0), e)
    return sub(muld(add(e, ei), 0.5), (1.0, 0.0))
