"""Solve one (problem, a, N) point and append the result to a JSON-lines file.

usage: python run_point.py spin|spinless A N LO HI [OUT]
A may be a rational like 5/2.  LO/HI bracket the shifted gap E_gap = Delta_gap - a.
"""
import json
import sys
import time
from fractions import Fraction

from flint import arb, ctx

from lgs.driver import extremal_gap
from lgs.problems import Spinless, Spinning


def solve(kind, a_frac, N, lo, hi, verbose=1, prec=None, jmax=None):
    ctx.prec = prec or (256 + 24 * N)
    a = arb(a_frac.numerator) / arb(a_frac.denominator)
    if kind == "spin":
        jmax = jmax or N
        P = Spinning(a, N, jmax=jmax)
        extra = range(jmax + 1, 3 * jmax)
    else:
        P = Spinless(a, N)
        extra = ()
    t0 = time.time()
    ex, cert, info = extremal_gap(P, lo, hi, extra_branches=extra, verbose=verbose)
    rec = {"kind": kind, "a": str(a_frac), "c": str(12 * a_frac + 1), "N": N, "n_eq": P.n,
           "prec_bits": ctx.prec, "info": info, "time": time.time() - t0}
    if ex is None:
        rec["status"] = "failed"
        return rec
    rec["status"] = "ok"
    rec["E_gap"] = ex.g.str(40, radius=False)
    rec["Delta_gap"] = (ex.g + a).str(40, radius=False)
    rec["Delta_gap_over_c"] = float((ex.g + a) / (12 * a + 1))
    rec["kappa"] = float(ex.g / a)
    rec["cert"] = cert
    rec["states"] = [
        {"J": br, "kind": k, "E": E.str(30, radius=False), "D": D.str(20, radius=False),
         "d": (d.str(20, radius=False) if d is not None else None)}
        for br, k, E, D, d in ex.table()]
    return rec


if __name__ == "__main__":
    kind, a_s, N, lo, hi = sys.argv[1], Fraction(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    out = sys.argv[6] if len(sys.argv) > 6 else "results/points.jsonl"
    rec = solve(kind, a_s, N, lo, hi)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print({k: v for k, v in rec.items() if k != "states"})
