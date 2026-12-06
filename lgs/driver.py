"""Bisection driver on top of the multiprecision simplex."""
import os
import time

from flint import arb, arb_mat, ctx

from .lp import cholesky_inverse, default_offsets
from .simplex import Simplex


def _grid(prob, br, g_lo, offs):
    lo, hi, _ = prob.domain(br, arb(g_lo))
    if hi is None:
        return [lo + arb(u) for u in offs]
    if hi > lo:
        k = 24
        return [lo + (hi - lo) * i / k for i in range(k + 1)]
    return [lo]


def preconditioner(prob, g_lo, umax, h0=0.25, growth=1.08):
    """Linv from the Gram matrix of a coarse reference grid of columns."""
    offs = default_offsets(umax, h0, growth)
    cols = []
    for br in prob.branches():
        for E in _grid(prob, br, g_lo, offs):
            c = prob.col(br, E)
            m = max(abs(x) for x in c).mid()
            cols.append([x / m for x in c])
    n, M = prob.n, len(cols)
    V = arb_mat(n, M, [cols[j][i] for i in range(n) for j in range(M)])
    return cholesky_inverse(V * V.transpose()).mid(), offs


def seed_grid(sx, prob, g_lo, offs):
    for br in prob.branches():
        for E in _grid(prob, br, g_lo, offs):
            sx.add_state(br, E)


def max_gap(prob, lo, hi, tol=1e-3, umax=None, rel_stop=1e-3, verbose=False):
    """Coarse bisection of the largest allowed gap.  lo must be allowed, hi excluded.
    Returns (lo, hi, simplex) with the simplex left at the last *excluded* solve."""
    if umax is None:
        umax = 2.0 * prob.N
    t0 = time.time()
    Linv, offs = preconditioner(prob, lo, umax)
    sx = Simplex(prob, Linv, verbose=verbose > 1)
    seed_grid(sx, prob, lo, offs)
    lo, hi = arb(lo), arb(hi)
    obj, _ = sx.optimise(lo)
    if verbose:
        print(f"  g={float(lo):.6f}: obj={float(obj):.3e} piv={sx.npiv} t={time.time()-t0:.0f}s", flush=True)
    assert obj.is_zero(), f"lower end g={float(lo)} is excluded"
    last_excl = None
    while float(hi - lo) > tol:
        mid = ((lo + hi) / 2).mid()
        obj, y = sx.optimise(mid, rel_stop=rel_stop)
        if verbose:
            print(f"  g={float(mid):.10f}: obj={float(obj):.3e} piv={sx.npiv} cols={len(sx.q)} t={time.time()-t0:.0f}s", flush=True)
        if obj.is_zero():
            lo = mid
        else:
            hi = mid
            last_excl = mid
    assert last_excl is not None, "upper end was never excluded"
    obj, y = sx.optimise(hi, rel_stop=None if rel_stop is None else rel_stop * 1e-3)
    return lo, hi, sx


LOOSE = 1e-25


def extremal_gap(prob, lo, hi, tol=1e-5, newton_width=0.02, extra_branches=(), seeds=(), umax=None,
                 verbose=0, trust_lo=False):
    """Maximal gap of the truncated problem with its extremal spectrum and certificate.

    Multiprecision bisection (simplex) locates the structure; after every excluded
    solve inside a bracket narrower than newton_width the primal-dual Newton iteration
    is attempted from that structure, and its result is accepted only with a passing
    certificate.  Returns (Extremal or None, cert, info)."""
    from .extremal import from_simplex
    from .continuation import solve_active
    if umax is None:
        umax = 2.0 * prob.N
    t0 = time.time()
    Linv, offs = preconditioner(prob, lo, umax)
    sx = Simplex(prob, Linv, verbose=verbose > 2)
    seed_grid(sx, prob, lo, offs)
    for br, E in seeds:
        sx.add_state(br, E)
    lo, hi = arb(lo), arb(hi)
    width = hi - lo
    info = {"newton_attempts": 0}
    prob_jmax = getattr(prob, "jmax", 10 ** 9)

    def attempt():
        info["newton_attempts"] += 1
        try:
            ex = from_simplex(sx)
            ok = ex.newton(verbose=verbose > 1)
            if verbose:
                print(f"  newton from the simplex structure: {'converged' if ok else 'failed'} "
                      f"(last step {ex.last_step}) g={float(ex.g):.12f} t={time.time()-t0:.0f}s", flush=True)
            if not ok:
                # the support at this trial gap is not yet the support at g*
                return None, None
            # active-set loop: drop negative weights, add states where the functional is
            # negative, until the KKT point is a certified optimum
            cert, _ = solve_active(ex, cert_extra=extra_branches, verbose=verbose)
        except ArithmeticError as e:
            if verbose:
                print("  newton/active set failed:", e, flush=True)
            return None, None
        if cert is None:
            if verbose:
                print(f"  active-set loop did not settle t={time.time()-t0:.0f}s", flush=True)
            return None, None
        cert.pop("_negatives", None)
        if verbose:
            print(f"  certificate: g={float(ex.g):.12f} {cert} t={time.time()-t0:.0f}s", flush=True)
        return ex, cert

    def done(ex, cert):
        info["t_total"] = time.time() - t0
        info["pivots"] = sx.npiv
        return ex, cert, info

    # make sure the bracket is a bracket
    # trust_lo: skip the (expensive, feasible-side) solve at lo.  Nothing rigorous is
    # lost: the final certificate proves optimality on its own.
    while not trust_lo:
        obj, _ = sx.optimise(lo, rel_stop=1e-6)
        if verbose:
            print(f"  g={float(lo):.10f}: obj={float(obj):.3e} piv={sx.npiv} cols={len(sx.q)} t={time.time()-t0:.0f}s", flush=True)
        if obj.is_zero():
            break
        hi, lo = lo, (lo - width).mid()
        width = width * 2
    while True:
        obj, _ = sx.optimise(hi, rel_stop=1e-4)
        if verbose:
            print(f"  g={float(hi):.10f}: obj={float(obj):.3e} piv={sx.npiv} cols={len(sx.q)} t={time.time()-t0:.0f}s", flush=True)
        if obj > 0:
            break
        lo, hi = hi, (hi + width).mid()
        width = width * 2
    while True:
        if float(hi - lo) <= newton_width:
            # the simplex sits at an excluded solve (the last optimise call was at hi)
            ex, cert = attempt()
            if ex is not None and cert["ok"]:
                return done(ex, cert)
            if ex is not None and lo < ex.g < hi and float(hi - ex.g) > 0.2 * float(hi - lo):
                # converged but not certified: use the Newton gap as the next trial point
                mid = (ex.g + (hi - ex.g) / 8).mid()
            else:
                mid = ((lo + hi) / 2).mid()
        else:
            mid = ((lo + hi) / 2).mid()
        if float(hi - lo) < tol:
            return done(None, None)
        # march down from hi until a feasible point is hit, then re-solve at hi
        obj, _ = sx.optimise(mid, rel_stop=1e-4)
        if verbose:
            print(f"  g={float(mid):.10f}: obj={float(obj):.3e} piv={sx.npiv} cols={len(sx.q)} t={time.time()-t0:.0f}s", flush=True)
        if obj.is_zero():
            lo = mid
            sx.optimise(hi, rel_stop=1e-4)
            # hi was already solved and failed in Newton; shrink from above next
            mid2 = ((lo + hi) / 2).mid()
            obj, _ = sx.optimise(mid2, rel_stop=1e-4)
            if verbose:
                print(f"  g={float(mid2):.10f}: obj={float(obj):.3e} piv={sx.npiv} cols={len(sx.q)} t={time.time()-t0:.0f}s", flush=True)
            if obj.is_zero():
                lo = mid2
                sx.optimise(hi, rel_stop=1e-6)
            else:
                hi = mid2
        else:
            hi = mid


def extremal_from_above(prob, hi, d_guess, extra_branches=(), seeds=(), umax=None, verbose=0, max_solves=60):
    """Extremal gap when a tight excluded value `hi` is known (for the spinning problem:
    the spinless gap at the same order, which is a rigorous upper bound).

    Only excluded-side LP solves are used.  The phase-1 objective obj(g) vanishes at g*
    and is close to linear above it, so the trial gap is moved down by the secant rule
    on obj; after every solve the KKT Newton iteration is tried from the simplex
    structure and the first certified result is returned.  (The support at g > g*
    differs from the one at g* until g - g* is small, which is why a single solve at
    `hi` is not always enough.)  Returns (Extremal or None, cert, info)."""
    from .extremal import from_simplex
    from .continuation import solve_active
    if umax is None:
        umax = 2.0 * prob.N
    t0 = time.time()
    hi = arb(hi)
    Linv, offs = preconditioner(prob, hi - max(5 * d_guess, 0.05), umax)
    sx = Simplex(prob, Linv, verbose=verbose > 2)
    seed_grid(sx, prob, hi - max(5 * d_guess, 0.05), offs)
    for br, E in seeds:
        sx.add_state(br, E)
    info = {"newton_attempts": 0, "lp_solves": 0, "method": "from_above"}
    pts = []            # excluded (g, obj), g decreasing
    lo = None           # largest g found feasible
    g = hi
    up = arb(max(d_guess, 1e-6))
    ex = cert = None
    for _ in range(max_solves):
        obj, _y = sx.optimise(g, rel_stop=1e-4)
        info["lp_solves"] += 1
        if verbose:
            print(f"  g={float(g):.12f}: obj={float(obj):.3e} piv={sx.npiv} cols={len(sx.q)} t={time.time()-t0:.0f}s", flush=True)
        if obj.is_zero():
            lo = g
            if not pts:
                g = (g + up).mid()          # `hi` was not excluded after all
                up = up * 2
                lo = None
            else:
                g = ((lo + pts[-1][0]) / 2).mid()
            continue
        pts.append((g, obj.mid()))
        info["newton_attempts"] += 1
        ex = cert = None
        try:
            ex = from_simplex(sx)
            if ex.newton(verbose=verbose > 1):
                cert, _ = solve_active(ex, cert_extra=extra_branches, verbose=verbose)
        except ArithmeticError as e:
            if verbose:
                print("  newton/active set failed:", e, flush=True)
            cert = None
        if cert is not None:
            cert.pop("_negatives", None)
            if verbose:
                print(f"  certificate: g={float(ex.g):.14f} {cert} t={time.time()-t0:.0f}s", flush=True)
            if cert["ok"]:
                break
        ex = cert = None
        # next trial gap
        if len(pts) >= 2 and pts[-2][1] > pts[-1][1]:
            (g1, o1), (g2, o2) = pts[-2], pts[-1]
            g_est = g2 - o2 * (g1 - g2) / (o1 - o2)
            # stay a little above the secant estimate: a feasible solve (obj = 0) gives no
            # structure and is wasted, and Newton converges from a small distance above g*
            g_new = (g_est + (g2 - g_est) / 4).mid()
        else:
            g_new = (g - arb(max(0.5 * d_guess, 1e-7))).mid()
        if lo is not None and not (g_new > lo):
            g_new = ((lo + g) / 2).mid()
        if not (abs(g - g_new) > abs(g) * arb(2) ** (-ctx.prec // 4)):
            break
        g = g_new
    info["t_total"] = time.time() - t0
    info["pivots"] = sx.npiv
    return ex, cert, info
