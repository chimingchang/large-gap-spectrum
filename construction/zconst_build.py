"""Collect the high-precision constants into zconst_spin1.json and the double-double tables used by kernel3.

Z_{J,1}(n+1/2): n <= NS from the modular-invariance fit (zfit), n > NS from the Dirichlet series.
Scalar pairs: Z_{0,n}(s) = sigma_{1-2s}(n)/zeta(2s), Z_{0,0}(s) = zeta(2s-1)/zeta(2s) (Ramanujan sums).
"""
import sys, json, math, pickle
import numpy as np
import zfit
from flint import arb, ctx, fmpq

tagA, tagB = sys.argv[1], sys.argv[2]            # two independent fits; B is used, |A-B| is the error estimate
JMAX, NMAX, M0S = 16, 40, (16, 32, 64)
zfit.setprec(700)
D = pickle.load(open("_cache/zfit_%s.pkl" % tagB, "rb"))
sa = pickle.load(open("_cache/zsol_%s.pkl" % tagA, "rb")); sb = pickle.load(open("_cache/zsol_%s.pkl" % tagB, "rb"))
NS = D["NS"]; NSa = max(n for (_, n) in sa)
Smp = {J: [zfit.dec(t) for t in v] for J, v in pickle.load(open("_cache/klmp_50_1024_700.pkl", "rb")).items()}


def dd(v):
    hi = float(v); lo = float(v - arb(hi))
    return [hi, lo]


out = {"comment": "Z_{J,1}(n+1/2) = sum_m S(J,1;m) m^-(2n+1); err = difference of two independent fits (n <= NS)", "NS": NS, "Z": {}, "err": {}}
tables = {}
for J in range(-JMAX, JMAX + 1):
    if J == 0:
        continue
    Z = []; err = 0.0
    for n in range(NMAX + 1):
        if n <= NS:
            v = zfit.dec(sb[(J, n)])
            if n <= NSa:
                err = max(err, float(abs(v - zfit.dec(sa[(J, n)]))))
        else:
            v = zfit.dec(D["zk"][J][n])
        Z.append(v)
    out["Z"][str(J)] = [v.mid().str(60, radius=False) for v in Z]
    out["err"][str(J)] = err
    T = {}
    for m0 in M0S:
        t = []
        for n in range(NMAX + 1):
            part = arb(0)
            for m in range(1, m0 + 1):
                part += Smp[J][m] / arb(m) ** (2 * n + 1)
            t.append(dd((Z[n] - part) * arb(m0) ** (2 * n)))
        T[m0] = t
    tables[("k", J)] = {"S": [dd(Smp[J][m]) for m in range(0, max(M0S) + 1)], "T": T, "zh": dd(Z[0]), "err": err}


def ram(n, m):
    if n == 0:
        return sum(1 for d in range(1, m + 1) if math.gcd(d, m) == 1)
    s = 0
    for d in range(1, m + 1):
        if m % d == 0 and n % d == 0:
            q = m // d; mu = 1; x = q; p = 2
            while p * p <= x:
                if x % p == 0:
                    x //= p
                    if x % p == 0:
                        mu = 0; break
                    mu = -mu
                p += 1
            if mu != 0 and x > 1:
                mu = -mu
            s += mu * d
    return s


for n in range(0, 40):
    S = [0] + [ram(n, m) for m in range(1, max(M0S) + 1)]
    Z = [arb(0)]
    for k in range(1, NMAX + 1):
        zt = arb(2 * k + 1).zeta()
        if n == 0:
            Z.append(arb(2 * k).zeta() / zt)
        else:
            Z.append(sum((arb(d) ** (-2 * k) for d in range(1, n + 1) if n % d == 0), arb(0)) / zt)
    T = {}
    for m0 in M0S:
        t = [[0.0, 0.0]]
        for k in range(1, NMAX + 1):
            part = arb(0)
            for m in range(1, m0 + 1):
                part += arb(S[m]) / arb(m) ** (2 * k + 1)
            t.append(dd((Z[k] - part) * arb(m0) ** (2 * k)))
        T[m0] = t
    tables[("s", n)] = {"S": [[float(v), 0.0] for v in S], "T": T, "zh": [0.0, 0.0], "err": 0.0}
json.dump(out, open("zconst_spin1.json", "w"), indent=0)
pickle.dump(tables, open("zconst_dd.pkl", "wb"))
print("max err |J|<=8: %.1e   |J|<=14: %.1e   |J|<=16: %.1e" % tuple(max(out["err"][str(s * J)] for J in range(1, L + 1) for s in (1, -1)) for L in (8, 14, 16)))
