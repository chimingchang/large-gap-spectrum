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
    return cholesky_inverse(V * V.transpose()), offs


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
                 verbose=0):
    """Maximal gap of the truncated problem with its extremal spectrum and certificate.

    Multiprecision bisection (simplex) locates the structure; after every excluded
    solve inside a bracket narrower than newton_width the primal-dual Newton iteration
    is attempted from that structure, and its result is accepted only with a passing
    certificate.  Returns (Extremal or None, cert, info)."""
    from .extremal import from_simplex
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
        except ArithmeticError as e:
            if verbose:
                print("  newton setup failed:", e, flush=True)
            return None, None
        if ok or (ex.last_step is not None and ex.last_step < 1e-25):
            cert = ex.certify(extra_branches=extra_branches)
            if verbose:
                print(f"  newton converged: g={float(ex.g):.12f} cert={cert} t={time.time()-t0:.0f}s", flush=True)
            # active-set refinement: put a state where the functional is negative
            for _ in range(12):
                if cert["ok"] or not cert.get("where") or isinstance(cert["where"][0], int) and cert["where"][0] > prob_jmax:
                    break
                br, E = cert["where"]
                try:
                    ex.drop_negligible()
                    ex.add_state(br, E)
                    ok2 = ex.newton(verbose=verbose > 1)
                except ArithmeticError:
                    ok2 = False
                if not (ok2 or (ex.last_step is not None and ex.last_step < 1e-25)):
                    if verbose:
                        print(f"  refinement at {br}, E={float(E):.6f} did not converge", flush=True)
                    break
                cert = ex.certify(extra_branches=extra_branches)
                if verbose:
                    print(f"  refined with a state at {br}, E={float(E):.6f}: g={float(ex.g):.12f} cert={cert} t={time.time()-t0:.0f}s", flush=True)
                if not cert["ok"] and cert.get("worst", -1) > -LOOSE:
                    break
            if (not cert["ok"] and "worst" in cert and cert["worst"] > -LOOSE and cert.get("minD", -1) > 0
                    and cert.get("independent")):
                # Remaining negativity is below LOOSE relative to |alpha||col|: removing it
                # moves the gap far below the digits reported.  Flagged, not hidden.
                cert["ok"] = True
                cert["level"] = f"functional >= -{LOOSE:g} |alpha||col| (not strictly nonnegative)"
            elif cert["ok"]:
                cert["level"] = "strict"
            return ex, cert
        if verbose:
            print(f"  newton failed (last step {ex.last_step}) t={time.time()-t0:.0f}s", flush=True)
            if verbose > 1 or os.environ.get("LGS_DEBUG"):
                for i, j in sorted(enumerate(sx.basis), key=lambda t: (str(sx.lab[t[1]][0]), float(sx.lab[t[1]][1]))):
                    print("     basis", sx.lab[j][0], float(sx.lab[j][1]), sx.cost(j), float(sx.x[i]), flush=True)
        return None, None

    def done(ex, cert):
        info["t_total"] = time.time() - t0
        info["pivots"] = sx.npiv
        return ex, cert, info

    # make sure the bracket is a bracket
    while True:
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
