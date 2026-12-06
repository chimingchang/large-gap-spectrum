"""Re-run the KKT Newton / active-set loop on stored spinning results whose certificate
is only "loose" (or predates the certificate levels), starting from the stored spectrum.
Records that reach a strict certificate are rewritten in place.

usage: python repolish.py A [N ...]
"""
import json
import sys
import time
from fractions import Fraction

from flint import arb, ctx

from lgs.continuation import extremal_from_record, solve_active
from lgs.driver import preconditioner
from lgs.problems import Spinning
from sweep import record


def main():
    a_frac = Fraction(sys.argv[1])
    only = {int(x) for x in sys.argv[2:]}
    path = f"results/spin_a{str(a_frac).replace('/', '_')}.jsonl"
    recs = [json.loads(line) for line in open(path)]
    out = []
    for r in recs:
        lvl = (r.get("cert") or {}).get("level", "")
        if r.get("status") != "ok" or lvl == "strict" or (only and r["N"] not in only):
            out.append(r)
            continue
        N = r["N"]
        ctx.prec = 256 + 24 * N
        t0 = time.time()
        jmax = r.get("jmax", N)
        P = Spinning(arb(a_frac.numerator) / arb(a_frac.denominator), N, jmax=jmax)
        g = float(r["E_gap"])
        Linv, _ = preconditioner(P, g - 0.05, 2.0 * N)
        ex = extremal_from_record(P, r, Linv)
        cert, its = solve_active(ex, cert_extra=range(jmax + 1, jmax + 2 * N + 20), max_rounds=60, verbose=True)
        if cert is None or cert.get("level") != "strict":
            print(f"a={a_frac} N={N}: still {cert and cert.get('level')}", flush=True)
            out.append(r)
            continue
        cert.pop("_negatives", None)
        info = dict(r["info"], repolished=True, t_repolish=time.time() - t0)
        new = record("spin", a_frac, P, ex, cert, info)
        new["jmax"] = jmax
        top = max(float(st.E) for st in ex.states if isinstance(st.br, int))
        new["top_level"], new["tail_clear"] = top, bool(top < jmax + 1)
        print(f"a={a_frac} N={N}: strict, E_gap {r['E_gap'][:24]} -> {new['E_gap'][:24]}, "
              f"states {len(r['states'])} -> {len(new['states'])}, t={time.time()-t0:.0f}s", flush=True)
        out.append(new)
    # the file may have grown meanwhile (a sweep appending): replace only what changed
    changed = {r["N"]: r for r in out if (r.get("info") or {}).get("repolished") and r.get("status") == "ok"}
    cur = [json.loads(line) for line in open(path)]
    with open(path, "w") as f:
        for r in cur:
            if r.get("status") == "ok" and r["N"] in changed and not (r.get("info") or {}).get("repolished"):
                r = changed[r["N"]]
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
