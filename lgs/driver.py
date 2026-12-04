"""Bisection driver on top of the multiprecision simplex."""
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
