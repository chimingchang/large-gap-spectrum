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

from lgs.driver import extremal_from_above, extremal_gap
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
    spinless, sl_top = {}, {}
    sl_path = f"results/spinless_a{str(a_frac).replace('/', '_')}.jsonl"
    if kind == "spin" and os.path.exists(sl_path):
        for line in open(sl_path):
            r = json.loads(line)
            if r.get("status") == "ok":
                spinless[r["N"]] = float(r["E_gap"])
                sl_top[r["N"]] = max(float(st["E"]) for st in r["states"] if st["J"] == 0)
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
            # The tail branches (a sufficient condition for all spins > jmax) must start
            # above the highest level of the extremal spectrum, otherwise they bind and
            # the bound is weaker than the true one (seen for a >= 6 at small N with
            # jmax = N).  The spinless spectrum at the same N tells where that is.
            jmax = max(N, int(sl_top.get(N, 0)) + 5)
            P = Spinning(a, N, jmax=jmax)
            extra = range(jmax + 1, jmax + 2 * N + 20)
            lo0, hi0 = 0.2 * af, 1.6 + 0.5 * af
        else:
            P = Spinless(a, N)
            extra = ()
            lo0, hi0 = -0.5 * af, 2.0 + 0.6 * af
        trust = False
        if kind == "spin" and N in spinless:
            # The spinless problem is the Q = 0 sub-problem, so its gap is a rigorous
            # upper bound for the spinning one, and for a >~ 2 it is within 1e-2..1e-8 of
            # it: one excluded-side simplex solve just above it gives the structure.
            g_sl = spinless[N]
            d_prev = (spinless[prev[-1][0]] - prev[-1][1]) if prev and prev[-1][0] in spinless else 0.02
            ex, cert, info = extremal_from_above(P, g_sl + 1e-7 * (1 + abs(g_sl)), max(d_prev, 1e-7),
                                                 extra_branches=extra, seeds=seeds, verbose=1)
            trust = True
        elif len(prev) >= 2:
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
        if not trust:
            ex, cert, info = extremal_gap(P, lo, hi, newton_width=nw, extra_branches=extra, seeds=seeds, verbose=1)
        if cert is not None:
            cert.pop("_negatives", None)
        rec = record(kind, a_frac, P, ex, cert, info)
        if kind == "spin":
            rec["jmax"] = P.jmax
            if ex is not None:
                top = max(float(st.E) for st in ex.states if isinstance(st.br, int))
                rec["top_level"] = top
                rec["tail_clear"] = bool(top < P.jmax + 1)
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
