"""Multiprecision LP for the inserted-level problem.

Primal:  max m  s.t.  base_k + sum_i omega_i c[k][i] >= m  (all check points k), omega >= 0, m <= 1.
Solved through its dual with a dense revised primal simplex on Arb midpoints:
    min sum_k nu_k base_k + lam   s.t.  sum_k nu_k + lam = 1,
                                        sum_k nu_k c[k][i] + s_i = eps_i  (i = atoms),  nu, s, lam >= 0
(eps_i: tiny positive perturbation against degeneracy).  Multipliers give m and omega.
"""
from flint import arb, arb_mat, ctx

def solve(base, cmat, eps=None, maxit=200000, verbose=False, pool0=None, nadd=40):
    """base: list of arb (len nk); cmat: arb_mat nk x K.  Returns (m, omega list)."""
    nk = cmat.nrows(); K = cmat.ncols(); n = K+1
    if eps is None: eps = arb(2)**(-ctx.prec//3)
    # columns: structural k -> (1, c[k][:]); slack i -> e_{i+1}; lam -> e_0
    # A_struct as n x nk matrix
    A = arb_mat(n, nk)
    for k in range(nk):
        A[0, k] = 1
        for i in range(K):
            A[i+1, k] = cmat[k, i].mid()
    cost = arb_mat(1, nk, [b.mid() for b in base])
    rhs = arb_mat(n, 1, [arb(1)] + [eps*(1+arb(i % 7)/10 + arb(i)/(3*K+1)) for i in range(K)])
    # basis labels: ('s', i) i=0..K (s,0 is lam with cost 1), ('v', k)
    basis = [('s', i) for i in range(n)]
    cB = [arb(1)] + [arb(0)]*K
    Binv = arb_mat(n, n)
    for i in range(n): Binv[i, i] = 1
    x = [rhs[i, 0] for i in range(n)]
    inb = set()
    since = 0; nfull = 0
    pool = set(pool0) if pool0 is not None else None
    plist = None
    for it in range(maxit):
        y = arb_mat(1, n, cB)*Binv            # multipliers
        best = None; bv = arb(0)
        tol = arb(2)**(-ctx.prec//2)
        if pool is not None:
            if plist is None:
                plist = sorted(pool)
                Ap = arb_mat(n, len(plist)); cp = arb_mat(1, len(plist))
                for jj, k in enumerate(plist):
                    cp[0, jj] = cost[0, k]
                    for i in range(n): Ap[i, jj] = A[i, k]
            if plist:
                redp = cp - y*Ap
                for jj, k in enumerate(plist):
                    r = redp[0, jj]
                    if r < bv and k not in inb:
                        bv = r.mid(); best = ('v', k)
        if pool is None or best is None or bv > -tol:
            red = cost - y*A                       # full pricing
            neg = [k for k in range(nk) if red[0, k] < -tol and k not in inb]
            if pool is not None and neg:
                # add local minima of the reduced cost (and the global worst) to the pool
                loc = [k for k in neg if (k == 0 or not (red[0, k-1] < red[0, k])) and (k == nk-1 or not (red[0, k+1] < red[0, k]))]
                loc.sort(key=lambda k: float(red[0, k]))
                for k in loc[:nadd]: pool.add(k)
                plist = None
                nfull += 1
                if verbose: print('     full pass', nfull, 'it', it, 'pool', len(pool), 'nneg', len(neg), 'worst', float(min(red[0,k] for k in loc[:1]) if loc else 0), 'm', float(y[0,0]), flush=True)
            for k in neg:
                r = red[0, k]
                if r < bv:
                    bv = r.mid(); best = ('v', k)
        for i in range(n):
            if ('s', i) in basis: continue
            r = (arb(1) if i == 0 else arb(0)) - y[0, i]
            if r < bv:
                bv = r.mid(); best = ('s', i)
        if best is None or bv > -tol:
            break
        if best[0] == 'v':
            col = arb_mat(n, 1, [A[i, best[1]] for i in range(n)]); cj = cost[0, best[1]]
        else:
            col = arb_mat(n, 1, [arb(1 if i == best[1] else 0) for i in range(n)]); cj = arb(1) if best[1] == 0 else arb(0)
        d = Binv*col
        # ratio test
        r = None; rmin = None
        for i in range(n):
            di = d[i, 0]
            if di > tol:
                q = (x[i]/di).mid()
                if rmin is None or q < rmin:
                    rmin = q; r = i
        if r is None:
            raise RuntimeError("dual unbounded (primal infeasible?)")
        # pivot
        piv = d[r, 0].mid()
        rowr = arb_mat(1, n, [Binv[r, j] for j in range(n)])/piv
        dd = arb_mat(n, 1, [d[i, 0] if i != r else arb(0) for i in range(n)])
        Binv = Binv - dd*rowr
        for j in range(n): Binv[r, j] = rowr[0, j]
        for i in range(n):
            if i != r: x[i] = (x[i] - d[i, 0]*rmin).mid()
        x[r] = rmin
        if since % 10 == 9:
            Binv = arb_mat(n, n, [Binv[i, j].mid() for i in range(n) for j in range(n)])
        if basis[r][0] == 'v': inb.discard(basis[r][1])
        basis[r] = best; cB[r] = cj.mid()
        if best[0] == 'v': inb.add(best[1])
        since += 1
        if since >= 60:
            # refactor
            B = arb_mat(n, n)
            for jj, lab in enumerate(basis):
                for i in range(n):
                    B[i, jj] = A[i, lab[1]] if lab[0] == 'v' else (1 if i == lab[1] else 0)
            Binv = B.inv()
            Binv = arb_mat(n, n, [Binv[i, j].mid() for i in range(n) for j in range(n)])
            xx = Binv*rhs; x = [xx[i, 0].mid() for i in range(n)]
            since = 0
        if verbose and it % 1000 == 0:
            obj = sum((cB[i]*x[i] for i in range(n)), arb(0))
            print("   it", it, "obj", float(obj), "red", float(bv), flush=True)
    y = arb_mat(1, n, cB)*Binv
    m = y[0, 0].mid()
    omega = [(-y[0, i+1]).mid() for i in range(K)]
    support = sorted(lab[1] for lab in basis if lab[0] == 'v')
    return m, omega, support, it
