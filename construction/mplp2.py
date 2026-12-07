"""Multiprecision (Arb midpoint) revised primal simplex for the weight LP of the inserted-level construction.

Problem on a set of rows (already scaled):   find d >= 0 with  M d >= b  and  z.d = e,  minimising the uniform violation s:
    M d + s - s2 - u = b,   z.d + sgn(e) q = e,   d, s, s2, u, q >= 0,   min  s + BIG q.
Feasible iff the optimum is 0.  The basis has (rows + 1) columns; atoms are priced with float64 first and the
candidates are confirmed in Arb, with a full Arb pricing pass before optimality is declared.
"""
import numpy as np
from flint import arb, arb_mat, ctx

BIG = 10 ** 6


def _mid_mat(M):
    return M.mid() if hasattr(M, "mid") else arb_mat(M.nrows(), M.ncols(), [M[i, j].mid() for i in range(M.nrows()) for j in range(M.ncols())])


def solve(Mh, Ml, b, z, e, prec=192, maxit=200000, refac=80, verbose=False):
    """Mh, Ml: (m, K) float arrays (double-double entries); b: (m,) floats; z: list of K arb; e: arb.
    Returns dict(s, q, d (dict index -> arb), its, y)."""
    old = ctx.prec; ctx.prec = prec
    try:
        m, K = Mh.shape; n = m + 1
        N = K + m + 3                                  # atoms | u_0..u_{m-1} | s | s2 | q
        iS, iS2, iQ = K + m, K + m + 1, K + m + 2
        zf = np.array([float(x) for x in z]); zn = float(np.abs(zf).max())
        zs = [x / zn for x in z]; es = e / zn
        sq = 1 if es >= 0 else -1
        # float copy for pricing: rows 0..m-1 inequality, row m equality
        Af = np.zeros((n, K)); Af[:m] = Mh; Af[m] = zf / zn
        cols = {}                                      # arb columns of atoms, built on demand

        def col(j):
            if j < K:
                if j not in cols:
                    cols[j] = arb_mat(n, 1, [arb(float(Mh[i, j])) + arb(float(Ml[i, j])) for i in range(m)] + [zs[j]])
                return cols[j]
            v = [arb(0)] * n
            if j < K + m:
                v[j - K] = arb(-1)
            elif j == iS:
                v = [arb(1)] * m + [arb(0)]
            elif j == iS2:
                v = [arb(-1)] * m + [arb(0)]
            else:
                v[m] = arb(sq)
            return arb_mat(n, 1, v)

        def cost(j):
            return arb(1) if j == iS else (arb(BIG) if j == iQ else arb(0))

        eps = arb(2) ** (-(prec // 3))
        rhs0 = [x if isinstance(x, arb) else arb(float(x)) for x in b] + [es]
        rhs = arb_mat(n, 1, [rhs0[i] + eps * (1 + arb((7 * i) % 11) / 10 + arb(i) / (3 * n + 1)) * (1 if i < m else sq) for i in range(n)])
        bf = np.array([float(x) for x in b]); i0 = int(np.argmax(bf))
        basis = [K + i for i in range(m)] + [iQ]
        basis[i0] = iS if bf[i0] >= 0 else iS2

        def refactor():
            B = arb_mat(n, n)
            for jj, j in enumerate(basis):
                c = col(j)
                for i in range(n):
                    B[i, jj] = c[i, 0]
            Bi = _mid_mat(B.inv())
            x = Bi * rhs
            return Bi, [x[i, 0].mid() for i in range(n)]

        Binv, x = refactor()
        inb = set(basis)
        tol = arb(2) ** (-(prec // 2))
        since = 0; nfull = 0; pool = []
        for it in range(maxit):
            cB = arb_mat(1, n, [cost(j) for j in basis])
            y = _mid_mat(cB * Binv)
            yf = np.array([float(y[0, i]) for i in range(n)])
            ytol = tol * (1 + arb(float(np.abs(yf).max())))
            best, bv = None, arb(0)

            def consider(j):
                nonlocal best, bv
                if j in inb:
                    return
                r = (cost(j) - (y * col(j))[0, 0]).mid()
                if r < bv:
                    bv = r; best = j
            # specials and slacks (exact, cheap)
            for j in (iS, iS2):
                consider(j)
            uf = yf[:m]                                  # reduced cost of u_i = 0 - y.(-e_i) = y_i
            for i in np.argsort(uf)[:5]:
                if uf[i] < 0:
                    consider(K + int(i))
            redf = -(yf @ Af)                            # atoms: cost 0
            cand = [int(j) for j in np.argsort(redf)[:25] if redf[j] < 0]
            for j in cand + pool:
                consider(j)
            if best is None or bv > -ytol:
                # full Arb pricing of the atoms and slacks
                best, bv = None, arb(0); nfull += 1
                reds = []
                for j in range(K):
                    if j in inb:
                        continue
                    r = (-(y * col(j))[0, 0]).mid()
                    if r < -ytol:
                        reds.append((float(r), j))
                    if r < bv:
                        bv = r; best = j
                for i in range(m):
                    if (K + i) not in inb and y[0, i] < bv:
                        bv = y[0, i].mid(); best = K + i
                for j in (iS, iS2):
                    consider(j)
                reds.sort(); pool = [j for _, j in reds[:60]]
                if best is None or bv > -ytol:
                    break
            cj = col(best)
            dcol = Binv * cj
            r, rmin, pmax = None, None, None
            for i in range(n):
                di = dcol[i, 0]
                if di > tol:
                    q = (x[i] / di).mid()
                    if rmin is None or q < rmin or (not (q > rmin) and di > pmax):
                        rmin, r, pmax = q, i, di.mid()
            if r is None:
                raise RuntimeError("unbounded direction (should not happen)")
            piv = dcol[r, 0].mid()
            rowr = arb_mat(1, n, [Binv[r, j] for j in range(n)]) / piv
            dd_ = arb_mat(n, 1, [dcol[i, 0] if i != r else arb(0) for i in range(n)])
            Binv = Binv - dd_ * rowr
            for j in range(n):
                Binv[r, j] = rowr[0, j]
            for i in range(n):
                if i != r:
                    x[i] = (x[i] - dcol[i, 0] * rmin).mid()
            x[r] = rmin
            inb.discard(basis[r]); basis[r] = best; inb.add(best)
            since += 1
            if since % 10 == 9:
                Binv = _mid_mat(Binv)
            if since >= refac:
                Binv, x = refactor(); since = 0
            if verbose and it % 200 == 0:
                obj = sum((cost(j) * x[i] for i, j in enumerate(basis)), arb(0))
                print("      it %d obj %.3e red %.2e full %d" % (it, float(obj), float(bv), nfull), flush=True)
        # final values with the unperturbed right-hand side
        Binv, _ = refactor()
        xx = Binv * arb_mat(n, 1, rhs0)
        val = {j: xx[i, 0].mid() for i, j in enumerate(basis)}
        d = {j: v for j, v in val.items() if j < K}
        zero = arb(0)
        return dict(s=float(val.get(iS, zero)), s2=float(val.get(iS2, zero)), q=float(val.get(iQ, zero)), d=d, its=it, nfull=nfull,
                    neg=float(min([float(v) for v in val.values()] + [0.0])))
    finally:
        ctx.prec = old
