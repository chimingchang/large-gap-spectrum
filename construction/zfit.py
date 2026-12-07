"""High-precision Kloosterman-zeta constants Z_{J,1}(n+1/2) from modular invariance.

The completion of the seed (E', J'=1) is
  F(tau)/sqrt(y) = e^{-2 pi y E'} e(x) + 2 + sum_J e(xJ) * 2 sum_n Z_{J,1}(n+1/2) I_{J,n}(y; E'),
  I_{J,n} = int d omega_J(E) e^{-2 pi y E} c_n(al, be).
For E' = +1 (be = 0) and E' = -1 (al = 0) the integrals are single Tricomi functions:
  M_{k,0}(z) = int e^{-z cosh t}(cosh t + 1)^k dt = 2^k e^{-z} Gamma(1/2) U(1/2, k+1, 2z),
  M_{0,l}(z) = int e^{-z cosh t}(cosh t - 1)^l dt = 2^l e^{-z} Gamma(l+1/2) U(l+1/2, l+1, 2z),   z = 2 pi |J| y.
F(tau) = F(-1/tau) is then a linear system for the constants with n <= NS; those with n > NS come from
their absolutely convergent Dirichlet series.
"""
import math
from flint import arb, acb, ctx, fmpq

PI = None


def setprec(bits):
    global PI
    ctx.prec = bits
    PI = arb.pi()


def Mk0(k, z):
    return arb(2) ** k * (-z).exp() * arb(fmpq(1, 2)).gamma() * (2 * z).hypgeom_u(arb(fmpq(1, 2)), arb(k + 1))


def M0l(l, z):
    a = arb(fmpq(2 * l + 1, 2))
    return arb(2) ** l * (-z).exp() * a.gamma() * (2 * z).hypgeom_u(a, arb(l + 1))


def Mk0_list(N, z):
    """M_{k,0}(z), k = 0..N, by the (stable, upward) recurrence of U(1/2, b, 2z) in b."""
    a = arb(fmpq(1, 2)); x = 2 * z
    U = [x.hypgeom_u(a, arb(1)), x.hypgeom_u(a, arb(2))]
    for b in range(2, N + 1):                      # U(a,b+1) = [(b+x-1) U(a,b) - (b-a-1) U(a,b-1)] / x
        U.append(((b + x - 1) * U[-1] - (b - a - 1) * U[-2]) / x)
    pre = (-z).exp() * a.gamma()
    return [arb(2) ** k * pre * U[k] for k in range(N + 1)]


def M0l_list(N, z):
    """M_{0,l}(z) = e^{-z} Gamma(l+1/2) z^{-l} U(1/2, 1-l, 2z), l = 0..N.
    The three-term recurrence of U(1/2, b, x) in b is run in both directions from directly evaluated
    values; for each l the result with the smaller Arb error ball is kept (which direction is stable
    depends on l / z)."""
    a = arb(fmpq(1, 2)); x = 2 * z
    def Ub(l):
        return M0l(l, z) * z.exp() * z ** l / arb(fmpq(2 * l + 1, 2)).gamma()
    up = {N: Ub(N), N - 1: Ub(N - 1)}
    for l in range(N - 1, 0, -1):                 # b = 1-l: U(b+1) = [(b+x-1) U(b) - (b-a-1) U(b-1)] / x
        b = 1 - l
        up[l - 1] = ((b + x - 1) * up[l] - (b - a - 1) * up[l + 1]) / x
    dn = [x.hypgeom_u(a, arb(1)), x.hypgeom_u(a, arb(0))]
    for l in range(1, N):                         # U(b-1) = [(b+x-1) U(b) - x U(b+1)] / (b-a-1)
        b = 1 - l
        dn.append(((b + x - 1) * dn[-1] - x * dn[-2]) / (b - a - 1))
    pre = (-z).exp(); out = []
    g = a.gamma(); zi = arb(1)
    for l in range(N + 1):
        u = up[l] if up[l].rad() < dn[l].rad() else dn[l]
        out.append(pre * g * zi * u)
        g = g * (a + l); zi = zi / z
    return out


def I_all(J, y, Ep, N):
    """[I_{J,n}(y; E')] for n = 0..N, E' = +1 or -1 (seed spin +1)."""
    fac = arb(1); out = []
    if Ep == 1:
        A = 8 * PI * PI                      # al = A (E + J), be = 0
    else:
        A = -8 * PI * PI                     # be = B (E - J), B = (2 pi)^2 (E' - 1) = -8 pi^2, al = 0
    if J == 0:
        for n in range(N + 1):
            if n == 0:
                out.append(arb(0)); continue
            fac = fac * (2 * n - 1) * (2 * n)
            out.append((-A) ** n / fac * arb(n).gamma() / (2 * PI * y) ** n)
        return out
    z = 2 * PI * abs(J) * y
    plus = (J > 0) == (Ep == 1)              # integrand (cosh t + 1)^n  or  (cosh t - 1)^n
    Ms = Mk0_list(N, z) if plus else M0l_list(N, z)
    for n in range(N + 1):
        if n > 0:
            fac = fac * (2 * n - 1) * (2 * n)
        out.append((-A * abs(J)) ** n / fac * Ms[n])
    return out


# ----------------------------------------------------------------------------------------------
def enc(v):
    m, e = v.mid().man_exp()
    return (int(m), int(e))


def dec(t):
    return arb(t[0]) * arb(2) ** t[1]


def kl_mp(Js, M1):
    """S(J,1;m) for m <= M1 as arb, dict J -> list (index m)."""
    out = {J: [arb(0), arb(1)] for J in Js}
    for m in range(2, M1 + 1):
        tab = [(2 * PI * k / m).cos() for k in range(m)]
        ds = [(d, pow(d, -1, m)) for d in range(1, m) if math.gcd(d, m) == 1]
        for J in Js:
            s = arb(0)
            for d, di in ds:
                s += tab[(J * d + di) % m]
            out[J].append(s)
    return out


def z_known(Smp, Sfl, nmin, nmax):
    """Z(n+1/2) = sum_m S(m) m^-(2n+1) for n = nmin..nmax (mp part m <= M1, float part above)."""
    M1 = len(Smp) - 1
    res = {}
    for n in range(nmin, nmax + 1):
        p = 2 * n + 1
        s = arb(0)
        for m in range(M1, 0, -1):
            s += Smp[m] / arb(m) ** p
        t = arb(0)
        if 5.3 * (2 * n - 0.5) < 3.4 * ctx.prec * 0.30103 and Sfl is not None:      # tail still matters
            for m in range(len(Sfl) - 1, M1, -1):
                if Sfl[m] != 0.0:
                    t += arb(float(Sfl[m])) / arb(m) ** p
        res[n] = s + t
    return res


def row(args):
    """equations from one tau: returns list of (coeff dict {(J,n): (re, im)}, rhs (re, im)) per E'."""
    bits, tx, ty, Jc, NS, N, zk = args
    setprec(bits)
    x = arb(fmpq(*tx)); y = arb(fmpq(*ty))
    r2 = x * x + y * y
    pts = [(x, y), (-x / r2, y / r2)]
    out = []
    lists = {}
    for ip, (xx, yy) in enumerate(pts):
        for Ja in range(1, Jc + 1):
            z = 2 * PI * Ja * yy
            lists[(ip, Ja, True)] = Mk0_list(N, z)
            lists[(ip, Ja, False)] = M0l_list(N, z)
    fac = [arb(1)]
    for n in range(1, N + 1):
        fac.append(fac[-1] * (2 * n - 1) * (2 * n))
    for Ep in (1, -1):
        A = 8 * PI * PI * Ep
        coef = {}; K = [acb(0), acb(0)]
        for ip, (xx, yy) in enumerate(pts):
            sq = yy.sqrt(); sgn = 1 if ip == 0 else -1
            k = acb((-2 * PI * yy * Ep).exp()) * acb(0, 2 * PI * xx).exp() + 2
            s0 = arb(0)
            for n in range(1, N + 1):
                s0 += (-A) ** n / fac[n] * arb(n).gamma() / (2 * PI * yy) ** n / arb(2 * n + 1).zeta()
            k += 2 * s0
            for J in range(-Jc, Jc + 1):
                if J == 0:
                    continue
                Ms = lists[(ip, abs(J), (J > 0) == (Ep == 1))]
                ph = acb(0, 2 * PI * xx * J).exp()
                pw = arb(1); mA = -A * abs(J)
                sk = arb(0)
                zkJ = zk[J]
                for n in range(N + 1):
                    I = pw / fac[n] * Ms[n]
                    pw = pw * mA
                    if n <= NS:
                        c = ph * (2 * sq * I) * sgn
                        coef[(J, n)] = coef.get((J, n), acb(0)) + c
                    else:
                        sk += dec(zkJ[n]) * I
                k += ph * (2 * sk)
            K[ip] = k * sq
        rhs = -(K[0] - K[1])
        out.append(({kk: (enc(v.real), enc(v.imag)) for kk, v in coef.items()}, (enc(rhs.real), enc(rhs.imag))))
    return out
