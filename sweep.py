"""Run an increasing sequence of derivative orders N at fixed a, each bracketed and
seeded by the previous one.  Results are appended to results/<kind>_a<a>.jsonl.

usage: python sweep.py spin|spinless A N1 N2 ...
"""
import json
import os
import sys
import time
from fractions import Fraction

from flint import arb, ctx

from lgs.driver import extremal_gap
from lgs.problems import Spinless, Spinning


def record(kind, a_frac, P, ex, cert, info):
    a = P.a
    rec = {"kind": kind, "a": str(a_frac), "c": str(12 * a_frac + 1), "N": P.N, "n_eq": P.n,
           "prec_bits": ctx.prec, "info": info}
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


def main():
    kind, a_frac = sys.argv[1], Fraction(sys.argv[2])
    Ns = [int(x) for x in sys.argv[3:]]
    os.makedirs("results", exist_ok=True)
    out = f"results/{kind}_a{str(a_frac).replace('/', '_')}.jsonl"
    done = {}
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            if r.get("status") == "ok":
                done[r["N"]] = r
    af = float(a_frac)
    prev = []   # (N, g)
    seeds = []
    for N in Ns:
        if N in done:
            r = done[N]
            prev.append((N, float(r["E_gap"])))
            seeds = [(s["J"], arb(s["E"])) for s in r["states"] if isinstance(s["J"], int)]
            continue
        ctx.prec = 256 + 24 * N
        a = arb(a_frac.numerator) / arb(a_frac.denominator)
        if kind == "spin":
            P = Spinning(a, N, jmax=N)
            extra = range(N + 1, 3 * N + 20)
            lo0, hi0 = 0.2 * af, 1.6 + 0.5 * af
        else:
            P = Spinless(a, N)
            extra = ()
            lo0, hi0 = -0.5 * af, 2.0 + 0.6 * af
        if len(prev) >= 2:
            step = prev[-2][1] - prev[-1][1]
            hi = prev[-1][1]
            lo = hi - max(1.2 * step, 1e-6)
            nw = max(2 * step, 1e-6)
        elif len(prev) == 1:
            hi = prev[-1][1]
            lo = hi - 0.15 * (1 + 0.3 * af)
            nw = 0.05
        else:
            lo, hi, nw = lo0, hi0, 0.05
        ex, cert, info = extremal_gap(P, lo, hi, newton_width=nw, extra_branches=extra, seeds=seeds, verbose=1)
        rec = record(kind, a_frac, P, ex, cert, info)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"### {kind} a={a_frac} N={N}: {rec.get('E_gap', 'FAILED')[:22]} "
              f"states={len(rec.get('states', []))} t={info.get('t_total', 0):.0f}s", flush=True)
        if ex is None:
            break
        prev.append((N, float(ex.g)))
        seeds = [(s.br, s.E) for s in ex.states if isinstance(s.br, int)]


if __name__ == "__main__":
    main()
