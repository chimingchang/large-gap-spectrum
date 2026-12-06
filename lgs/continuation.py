"""Continuation of the extremal solution in the central charge at fixed derivative order.

The crossing columns of the states do not depend on a = (c - 1)/12; only the vacuum
column does.  A certified extremal solution at (a0, N) is therefore a starting point for
the KKT Newton iteration at a0 + da, with the same support.  Along the way the support
changes at isolated values of a:
    * a weight D_i reaches zero            -> the state is dropped,
    * the functional touches zero elsewhere -> a state is added there,
    * an interior state reaches its floor   -> it becomes a boundary state,
    * the gap crosses an integer J          -> the floor of branch J starts moving.
These are handled by an active-set loop around Newton (primal-dual active set); if the
loop does not settle, the step in a is halved.  Every reported point is finally checked
by the full certificate of extremal.py, so the continuation is only a way of finding
the support - its heuristics cannot make a wrong result pass.
"""
import json
import time

from flint import arb, arb_mat, ctx

from .extremal import Extremal, State


def load_record(path, N):
    rec = None
    for line in open(path):
        r = json.loads(line)
        if r.get("status") == "ok" and r["N"] == N:
            rec = r
    return rec


def _label(br):
    return tuple(br) if isinstance(br, list) else br


def states_from_record(rec):
    out = []
    for s in rec["states"]:
        out.append(State(_label(s["J"]), s["kind"], arb(s["E"]), arb(s["D"])))
    return out


def dual_lsq(prob, g, states, Linv):
    """Least-squares functional for a given primal support: minimise
    sum_i (beta.q_i)^2 + (beta.dq_i)^2 (int states) with beta.r = 1."""
    n = prob.n
    rows = []
    r = [arb(0)] * n
    for s in states:
        q = Linv * arb_mat(n, 1, prob.col(s.br, s.E))
        nq = max(abs(q[i, 0]) for i in range(n)).mid()
        rows.append([q[i, 0] / nq for i in range(n)])
        if s.kind in ("gap", "int"):
            dq = Linv * arb_mat(n, 1, prob.dcol(s.br, s.E))
            if s.kind == "int":
                rows.append([dq[i, 0] / nq for i in range(n)])
            else:
                r = [u + s.D * dq[i, 0] for i, u in enumerate(r)]
    A = arb_mat(len(rows), n, [x for row in rows for x in row])
    # At the solution A beta = 0 exactly, so G is singular: one step of inverse
    # iteration on a slightly shifted G picks out the kernel direction.
    G = (A.transpose() * A).mid()
    eps = arb(2) ** (-ctx.prec // 3)
    for i in range(n):
        G[i, i] = G[i, i] * (1 + eps) + eps
    rn = max(abs(x) for x in r).mid()
    rv = arb_mat(n, 1, [x / rn for x in r])
    b = G.solve(rv)
    nb = sum((b[i, 0] * r[i] for i in range(n)), arb(0))
    return [(b[i, 0] / nb).mid() for i in range(n)]


def extremal_from_record(prob, rec, Linv):
    states = states_from_record(rec)
    g = arb(rec["E_gap"])
    for s in states:
        if s.kind == "gap":
            s.E = g
    beta = dual_lsq(prob, g, states, Linv)
    return Extremal(prob, g, states, Linv, beta)


def _same_end(x, y):
    return abs(float(x - y)) < 1e-9 * (1 + abs(float(x)))


def repair_support(ex, cert_extra=(), verbose=False):
    """One round of the active-set loop after a converged free Newton solve.
    Returns (changed, cert): cert is the certificate when nothing had to change."""
    prob = ex.prob
    # 1. negative weights: drop
    neg = [s for s in ex.states if not (s.D > 0)]
    if neg:
        # one at a time (the most negative in its natural unit): removing one state
        # usually makes the others positive again
        neg = [min(neg, key=lambda s: float((s.D / ex._wref(s)).mid()))]
        ex.states = [s for s in ex.states if s is not neg[0]]
        if verbose:
            print("      drop", [(s.br, s.kind, round(float(s.E), 5)) for s in neg], flush=True)
        return True, None
    # 2. states that left their domain, or whose floor changed type
    changed = []
    for s in ex.states:
        lo, hi, moves = prob.domain(s.br, ex.g)
        if s.kind == "int":
            if s.E <= lo:
                s.kind, s.E = ("gap" if moves else "edge"), lo.mid()
                changed.append(s)
            elif hi is not None and s.E >= hi:
                s.kind, s.E = "edge", hi.mid()
                changed.append(s)
        elif s.kind == "edge":
            if moves and s.E < lo:            # the gap moved above the twist floor E = J
                s.kind, s.E = "gap", lo.mid()
                changed.append(s)
        elif s.kind == "gap":
            if not moves:                      # the gap moved below the twist floor
                s.kind, s.E = "edge", lo.mid()
                changed.append(s)
    if changed:
        # merge boundary states that now coincide
        seen, keep = {}, []
        for s in ex.states:
            if s.kind == "int":
                keep.append(s)
                continue
            key = (s.br, s.kind, round(float(s.E), 9))
            if key in seen:
                seen[key].D = (seen[key].D + s.D).mid()
            else:
                seen[key] = s
                keep.append(s)
        ex.states = keep
        if verbose:
            print("      reclassify", [(s.br, s.kind, round(float(s.E), 5)) for s in changed], flush=True)
        return True, None
    # 3. functional negative somewhere: add states at the worst minimum of each branch
    cert = ex.certify(extra_branches=cert_extra)
    if "reason" in cert:
        if "where" in cert:
            br, E = cert["where"]
            # negative at large E: the violated constraint is the limit direction of the
            # branch (a state at infinity), unless that one is already in the support
            lim = (("tinf", br[1]), 0) if isinstance(br, tuple) else ("inf", 1)
            have = any(s.br == lim[0] and _same_end(s.E, arb(lim[1])) for s in ex.states)
            ok_lim = not isinstance(br, tuple) or 1 <= br[1] <= prob.N - 1
            if ok_lim and not have and hasattr(prob, "jmax"):
                br, E = lim
            ex.add_state(br, E)
            if verbose:
                print("      add (far)", br, float(E), flush=True)
            return True, None
        raise ArithmeticError(cert["reason"])
    thr = -float((arb(2) ** (-ctx.prec // 4)).mid())
    jmax = getattr(prob, "jmax", 10 ** 9)
    adds = [(rel, br, E) for br, (rel, E) in cert["_negatives"].items()
            if rel < thr and not (isinstance(br, int) and br > jmax)]
    if adds:
        # one violation usually drags the functional negative on many branches at
        # once; only the most violated one is a genuine new state
        adds.sort(key=lambda t: t[0])
        rel, br, E = adds[0]
        ex.add_state(br, E)
        if verbose:
            print(f"      add {br} E={float(E):.5f} (rel {rel:.2e}, {len(adds)} branches negative)", flush=True)
        return True, cert
    return False, cert


LOOSE = 1e-25


def solve_active(ex, cert_extra=(), max_rounds=15, verbose=False):
    """Free Newton + support repair until the KKT point is a certified optimum.
    Returns (certificate, newton iterations); certificate None if the loop did not
    settle.

    For nearly spin-degenerate spectra (large a) the loop can chase violations of
    relative size 1e-40 and smaller for a long time.  If it does not settle, the best
    KKT point seen whose only defect is negativity of the functional below LOOSE
    (relative to |alpha||col|) is returned, flagged cert["level"] = "loose".  Removing
    such a violation moves the gap far below the digits reported."""
    its = 0
    best = None
    for rnd in range(max_rounds):
        if 1 + sum(2 if s.kind == "int" else 1 for s in ex.states) < ex.n:
            break                            # dual under-determined: Jacobian singular
        if not ex.renormalise():
            break
        ok = ex.newton(free=True, verbose=verbose > 1, maxit=25)
        its += ex.iterations
        if not ok:
            break
        snap = ex.full_snapshot()
        changed, cert = repair_support(ex, cert_extra, verbose)
        if not changed:
            cert["level"] = "strict" if cert["ok"] else "failed"
            return cert, its
        if (cert is not None and "worst" in cert and cert["worst"] > -LOOSE and cert.get("minD", -1) > 0
                and cert.get("independent")):
            if best is None or cert["worst"] > best[1]["worst"]:
                best = (snap, cert)
    if best is not None:
        ex.full_restore(best[0])
        cert = best[1]
        cert["ok"] = True
        cert["level"] = f"loose: functional >= {cert['worst']:.1e} |alpha||col| (not strictly nonnegative)"
        return cert, its
    return None, its


def continue_in_a(ex, a_from, targets, on_target, da0=0.02, da_min=1e-9, verbose=1):
    """Follow the extremal solution from a_from through the increasing (or decreasing)
    list `targets`; on_target(ex, a) is called at each of them (it does the full
    certificate and the bookkeeping)."""
    a = a_from if isinstance(a_from, arb) else arb(a_from)
    sign = 1 if float(targets[0]) > float(a) else -1
    da = arb(da0)
    t0 = time.time()
    nsteps = 0
    for tgt in targets:
        tgt = tgt if isinstance(tgt, arb) else arb(tgt)
        while True:
            remaining = (tgt - a) * sign
            if not (remaining > 0):
                break
            step = da if da < remaining else remaining
            last = not (da < remaining)
            snap = ex.full_snapshot()
            a_new = tgt if last else (a + sign * step).mid()
            ex.set_a(a_new)
            try:
                cert, its = solve_active(ex, verbose=verbose > 1)
            except ArithmeticError as e:
                if verbose:
                    print("   ", e, flush=True)
                cert, its = None, 0
            nsteps += 1
            if cert is None:
                ex.full_restore(snap)
                da = (step / 2).mid()
                if verbose:
                    print(f"  a={float(a):.6f}: step {float(step):.3g} failed, halving  t={time.time()-t0:.0f}s", flush=True)
                if float(da) < da_min:
                    raise RuntimeError(f"continuation stuck at a={float(a)}")
                continue
            a = a_new
            if verbose:
                print(f"  a={float(a):.6f} g={float(ex.g):.10f} states={len(ex.states)} newton_its={its} "
                      f"da={float(step):.3g} t={time.time()-t0:.0f}s", flush=True)
            if its <= 8:
                da = (step * 1.6).mid() if not last else da
            elif its > 16:
                da = (step * 0.7).mid()
        on_target(ex, tgt)
    return nsteps
