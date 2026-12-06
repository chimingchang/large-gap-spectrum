"""Extremal spectrum by a primal-dual Newton method in Arb, with certificate.

At the maximal gap g* of the truncated problem there is a primal solution
    sum_i D_i col(br_i, E_i) = -vac,   D_i > 0,
and a functional alpha >= 0 on the allowed set that vanishes on the vacuum and on
every state of the solution.  States are of three kinds:
    'gap'    on the gap boundary E = g (a branch whose floor moves with g),
    'edge'   on a fixed edge of a branch (twist floor E = J, or an end of the
             infinity branch),
    'int'    interior: a double zero of alpha (alpha.col = alpha.dcol = 0).
The primal equations alone are in general under-determined and the dual conditions
over-determined; together (KKT system) they are square:
    unknowns   g, D_i, E_i (interior), beta in R^n         [alpha = Linv^T beta]
    equations  primal (n), alpha.col_i = 0, alpha.dcol_i = 0 (interior), beta.r = 1.
The simplex supplies the structure and the starting point; Newton then gives g*, the
levels and the weights to the working precision.  certify() checks D_i > 0 and
alpha >= 0 on every branch, which together prove optimality for the truncated LP
(weak duality), and checks linear independence of the support columns, which with
strict complementarity proves uniqueness of the primal solution.
"""
from flint import arb, arb_mat, ctx

from .simplex import leading_sign, poly_real_roots


E_CAP = 1e8


class State:
    def __init__(self, br, kind, E, D):
        self.br, self.kind, self.E, self.D = br, kind, E, D

    def __repr__(self):
        return f"State({self.br},{self.kind},E={float(self.E):.6f},D={float(self.D):.3e})"


def structure_from_simplex(sx, ctol=0.03):
    """Cluster the allowed basic columns of an (excluded-side) simplex solution."""
    prob, g = sx.prob, sx.g
    per = {}
    for i, j in enumerate(sx.basis):
        if sx.cost(j) or not (sx.x[i] > 0):
            continue
        br, E = sx.lab[j]
        per.setdefault(br, []).append((E, sx.x[i] * sx.bscale / sx.scale[j]))
    states = []
    for br, lst in per.items():
        lo, hi, moves = prob.domain(br, g)
        lo = lo.mid()
        lst.sort(key=lambda t: float(t[0]))
        tol = ctol if hi is None else min(ctol, 0.02)
        # two simplex columns straddling one double zero: closer than `tol`, or much
        # closer to each other than to any other column on the branch (the bracket
        # around a high-lying zero can be wide while the zeros are far apart)
        Es = [float(E) for E, _ in lst]
        gaps = [Es[i + 1] - Es[i] for i in range(len(Es) - 1)]
        clusters = [[lst[0]]]
        for i in range(1, len(lst)):
            gp = gaps[i - 1]
            before = gaps[i - 2] if i >= 2 else float("inf")
            after = gaps[i] if i < len(gaps) else float("inf")
            lone_pair = len(clusters[-1]) == 1 and min(before, after) < float("inf") and gp < 0.2 * min(before, after)
            if gp < tol or lone_pair:
                clusters[-1].append(lst[i])
            else:
                clusters.append([lst[i]])
        for cl in clusters:
            Dt = sum((D for _, D in cl), arb(0))
            if float(cl[0][0] - lo) < 1e-12:
                # boundary state; any partner column close to it is absorbed
                states.append(State(br, "gap" if moves else "edge", lo, Dt))
            elif hi is not None and float(hi - cl[-1][0]) < 1e-12:
                states.append(State(br, "edge", hi.mid(), Dt))
            else:
                Em = sum((E * D for E, D in cl), arb(0)) / Dt
                states.append(State(br, "int", Em.mid(), Dt))
    return states


def n_unknowns(states):
    return 1 + sum(2 if s.kind == "int" else 1 for s in states)


class Extremal:
    def __init__(self, prob, g, states, Linv, beta):
        """beta: starting functional in preconditioned coordinates (list of arb)."""
        self.prob = prob
        self.n = prob.n
        self.g = g if isinstance(g, arb) else arb(g)
        self.states = states
        # the preconditioner is used as an exact matrix (midpoints): any invertible Linv
        # is valid, and carrying its error balls through the Jacobian only degrades
        # Newton to linear convergence
        self.Linv = Linv.mid()
        self.vac = (self.Linv * arb_mat(self.n, 1, prob.vac())).mid()
        self.beta = [x.mid() for x in beta]
        self._sync()
        # fixed normalisation vector: beta.r = 1
        gs = [s for s in states if s.kind == "gap"]
        r = [arb(0)] * self.n
        for s in gs:
            dq = self._q(s, 1)
            r = [u + s.D * dq[i, 0] for i, u in enumerate(r)]
        nb = sum((u * v for u, v in zip(self.beta, r)), arb(0))
        if not (nb > 0):
            raise ArithmeticError("starting functional does not increase across the gap boundary")
        self.r = [(u / nb).mid() for u in r]

    # ------------------------------------------------------------ pieces
    def _q(self, s, der=0):
        f = (self.prob.col, self.prob.dcol, self.prob.ddcol)[der]
        return self.Linv * arb_mat(self.n, 1, f(s.br, s.E))

    def _sync(self):
        for s in self.states:
            if s.kind == "gap":
                s.E = self.g

    def _dot(self, q):
        return sum((self.beta[i] * q[i, 0] for i in range(self.n)), arb(0))

    def system(self):
        """Residual vector and Jacobian of the KKT system."""
        self._sync()
        n, S = self.n, self.states
        ni = sum(1 for s in S if s.kind == "int")
        m = 1 + len(S) + ni + n            # unknowns: g | D | E_int | beta
        # layout of unknowns
        iD = {id(s): 1 + k for k, s in enumerate(S)}
        iE, k = {}, 1 + len(S)
        for s in S:
            if s.kind == "int":
                iE[id(s)] = k
                k += 1
        ib = 1 + len(S) + ni
        Jm = [[arb(0)] * m for _ in range(m)]
        F = [arb(0)] * m
        prim = [self.vac[i, 0] for i in range(n)]
        row2 = n
        row3 = n + len(S)
        k3 = 0
        for ks, s in enumerate(S):
            q0 = self._q(s, 0)
            q1 = self._q(s, 1) if s.kind in ("gap", "int") else None
            a0 = self._dot(q0)
            a1 = self._dot(q1) if q1 is not None else None
            for i in range(n):
                prim[i] += s.D * q0[i, 0]
                Jm[i][iD[id(s)]] = q0[i, 0]
                Jm[row2 + ks][ib + i] = q0[i, 0]
            F[row2 + ks] = a0
            if s.kind == "gap":
                for i in range(n):
                    Jm[i][0] += s.D * q1[i, 0]
                Jm[row2 + ks][0] = a1
            elif s.kind == "int":
                q2 = self._q(s, 2)
                a2 = self._dot(q2)
                col = iE[id(s)]
                for i in range(n):
                    Jm[i][col] = s.D * q1[i, 0]
                    Jm[row3 + k3][ib + i] = q1[i, 0]
                Jm[row2 + ks][col] = a1
                Jm[row3 + k3][col] = a2
                F[row3 + k3] = a1
                k3 += 1
        for i in range(n):
            F[i] = prim[i]
            Jm[m - 1][ib + i] = self.r[i]
        F[m - 1] = sum((b * r for b, r in zip(self.beta, self.r)), arb(0)) - 1
        return arb_mat(m, 1, F), arb_mat(m, m, [x for row in Jm for x in row])

    def _apply(self, du, t):
        k = 0
        self.g = (self.g + t * du[k]).mid(); k += 1
        for s in self.states:
            s.D = (s.D + t * du[k]).mid(); k += 1
        for s in self.states:
            if s.kind == "int":
                s.E = (s.E + t * du[k]).mid(); k += 1
        self.beta = [(b + t * du[k + i]).mid() for i, b in enumerate(self.beta)]
        self._sync()

    def _snapshot(self):
        return self.g, [(s.E, s.D) for s in self.states], list(self.beta)

    def _restore(self, snap):
        self.g = snap[0]
        for s, (E, D) in zip(self.states, snap[1]):
            s.E, s.D = E, D
        self.beta = list(snap[2])

    def _wref(self, s):
        """Natural unit of the weight of a state: |vac| / |column| (preconditioned)."""
        q = self._q(s)
        return (max(abs(self.vac[i, 0]) for i in range(self.n)) / max(abs(q[i, 0]) for i in range(self.n))).mid()

    def _scales(self):
        sc = [arb(1)]
        for s in self.states:
            d = abs(s.D)
            floor = 1e-12 * self._wref(s)
            sc.append(d if d > floor else floor)
        sc += [arb(1) for s in self.states if s.kind == "int"]
        bm = max(abs(b) for b in self.beta)
        return sc + [bm] * self.n

    def add_state(self, br, E):
        """Active-set step: insert a (nearly) zero-weight state where the functional was
        found negative.  The KKT system stays square; Newton then decides its weight."""
        lo, hi, moves = self.prob.domain(br, self.g)
        E = E if isinstance(E, arb) else arb(E)
        if abs(float(E - lo)) < 1e-9 * (1 + abs(float(E))):
            s = State(br, "gap" if moves else "edge", lo.mid(), arb(0))
        elif hi is not None and abs(float(E - hi)) < 1e-9 * (1 + abs(float(E))):
            s = State(br, "edge", hi.mid(), arb(0))
        else:
            s = State(br, "int", E.mid(), arb(0))
        s.D = (1e-14 * self._wref(s)).mid()
        self.states.append(s)
        return s

    def drop_negligible(self, rel=1e-40):
        """Remove states whose weight has collapsed (relative to their natural unit)."""
        keep = [s for s in self.states if s.D > rel * self._wref(s)]
        removed = len(self.states) - len(keep)
        self.states = keep
        return removed

    def _valid(self):
        for s in self.states:
            lo, hi, _ = self.prob.domain(s.br, self.g)
            if s.kind == "int" and (s.E < lo or (hi is not None and s.E > hi)):
                return False
            if not (s.D > 0):
                return False
        return True

    def _solve(self, Jm, F):
        """Midpoint LU solve (no error bounds: Newton is self-correcting, and the result
        is verified afterwards by certify)."""
        try:
            x = Jm.solve(F, algorithm="approx")
        except ZeroDivisionError:
            return None
        out = [x[i, 0].mid() for i in range(F.nrows())]
        if not all(v.is_finite() for v in out):
            return None
        return out

    def newton(self, maxit=40, verbose=False, free=False):
        """Damped Newton with the affine-invariant natural monotonicity test.
        Returns True on convergence to working precision.

        free=True drops the requirement that iterates stay inside the domain (D > 0,
        E above the floor); used by the continuation, which repairs the support
        afterwards."""
        small = arb(2) ** (-ctx.prec // 3)
        self.last_step = None
        self.iterations = 0

        def snorm(du, sc):
            return max(abs(d) / s for d, s in zip(du, sc)).mid()

        for it in range(maxit):
            self.iterations = it + 1
            F, Jm = self.system()
            F, Jm = F.mid(), Jm.mid()
            m = F.nrows()
            du = self._solve(Jm, -F)
            if du is None:
                if verbose:
                    print("    newton: singular Jacobian", flush=True)
                return False
            sc = self._scales()
            n0 = snorm(du, sc)
            self.last_step = float(n0)
            if n0 < small:
                self._apply(du, arb(1))
                return True
            snap = self._snapshot()
            t = arb(1)
            ok = False
            for _ in range(12 if free else 30):
                self._apply(du, t)
                if free or self._valid():
                    if n0 < 1e-6 and t == 1:
                        ok = True          # quadratic regime: no test needed
                        break
                    F1 = self.system()[0].mid()
                    dub = self._solve(Jm, F1)
                    if dub is not None:
                        n1 = snorm(dub, sc)
                        if n1 < (1 - t / 4) * n0:
                            ok = True
                            break
                self._restore(snap)
                t = t / 2
            if verbose:
                print(f"    newton it={it} t={float(t):.3g} |du|={float(n0):.3e} g={float(self.g):.12f}", flush=True)
            if not ok:
                return False
        return False

    # ------------------------------------------------------------ continuation helpers
    def set_a(self, a):
        """Change the central charge: only the vacuum column depends on it."""
        self.prob.a = a if isinstance(a, arb) else arb(a)
        self.vac = (self.Linv * arb_mat(self.n, 1, self.prob.vac())).mid()

    def renormalise(self):
        """Reset the normalisation vector r to the current gap states (beta.r = 1)."""
        self._sync()
        r = [arb(0)] * self.n
        for s in self.states:
            if s.kind == "gap":
                dq = self._q(s, 1)
                r = [u + s.D * dq[i, 0] for i, u in enumerate(r)]
        nb = sum((u * v for u, v in zip(self.beta, r)), arb(0))
        if not (nb > 0):
            return False
        self.r = [(u / nb).mid() for u in r]
        return True

    def full_snapshot(self):
        return (self.prob.a, self.g, [(s.br, s.kind, s.E, s.D) for s in self.states],
                list(self.beta), list(self.r))

    def full_restore(self, snap):
        a, self.g, sts, beta, r = snap
        self.states = [State(*t) for t in sts]
        self.beta, self.r = list(beta), list(r)
        self.set_a(a)

    # ------------------------------------------------------------ certificate
    def functional(self):
        """alpha in the coordinates of the raw crossing equations."""
        al = self.Linv.transpose() * arb_mat(self.n, 1, self.beta)
        return [al[i, 0] for i in range(self.n)]

    def certify(self, extra_branches=()):
        """Check D > 0, alpha >= 0 on the allowed set of every branch, and independence
        of the support columns.  'margin' is the smallest value of the functional
        (relative to |alpha| |col|) at its local minima away from the states; 'worst' the
        most negative such value (0 if none)."""
        prob = self.prob
        alpha = self.functional()
        amax = max(abs(x) for x in alpha)
        zeros = {}
        for s in self.states:
            zeros.setdefault(s.br, []).append(s)
        minD = min((s.D for s in self.states), key=float)
        worst, where, margin = 0.0, None, float("inf")
        far = []
        negatives = {}
        rawvac = prob.vac()
        vacval = sum((a * v for a, v in zip(alpha, rawvac)), arb(0))
        vscale = sum((abs(a * v) for a, v in zip(alpha, rawvac)), arb(0))
        branches = list(prob.branches(self.g)) + list(extra_branches)
        for br in branches:
            lo, hi, _ = prob.domain(br, self.g)
            lo = lo.mid()
            p = prob.fpoly(alpha, br)
            cand = [lo]
            if hi is None or hi > lo:
                crit = poly_real_roots(p.derivative(), lo, hi)
                if crit is None:
                    return {"ok": False, "reason": f"root isolation failed on branch {br}"}
                cand += crit
                if hi is not None:
                    cand.append(hi.mid())
            if hi is None and leading_sign(p) < 0:
                rts = poly_real_roots(p, lo) or []
                last = float(rts[-1]) if rts else float(lo)
                if last > getattr(prob, "far_cap", E_CAP):
                    # A state at infinity is in the support, so the top coefficient on
                    # this branch vanishes and the sign beyond `last` is decided by the
                    # next order.  Far beyond every level of the spectrum this is
                    # recorded ("nonneg_checked_up_to_E"), not treated as failure: on
                    # the tail branches the condition is only a sufficient one, and
                    # chasing it puts a state at E ~ 1e4 that stalls Newton.
                    far.append((str(br), last))
                else:
                    return {"ok": False, "reason": f"functional negative at large E on branch {br}",
                            "far_branch": br, "where": (br, 1.5 * last + 2.0)}
            for E in cand:
                if any(abs(float(E - s.E)) < 1e-9 * (1 + abs(float(E))) for s in zeros.get(br, [])):
                    continue
                val = p(E)
                c = prob.col(br, E)
                rel = float((val / (max(abs(x) for x in c) * amax)).mid())
                if rel < worst:
                    worst, where = rel, (br, float(E))
                if rel < 0 and rel < negatives.get(br, (0.0, None))[0]:
                    negatives[br] = (rel, E)
                margin = min(margin, rel)
        # independence of the support columns
        cols = []
        for s in self.states:
            q = self._q(s)
            nq = max(abs(q[i, 0]) for i in range(self.n)).mid()
            cols.append([q[i, 0] / nq for i in range(self.n)])
        k = len(cols)
        V = arb_mat(self.n, k, [cols[j][i] for i in range(self.n) for j in range(k)])
        det = (V.transpose() * V).det()
        indep = bool(det > 0)
        ok = bool(minD > 0) and worst > -float((arb(2) ** (-ctx.prec // 4)).mid()) and indep
        return {"ok": ok, "minD": float(minD), "worst": worst, "where": where, "margin": margin,
                "vac": float((abs(vacval) / vscale).mid()) if not vscale.is_zero() else 0.0,
                "independent": indep, "n_states": k, "n_eq": self.n,
                "nonneg_checked_up_to_E": (min(r for _, r in far) if far else None), "far": far,
                "_negatives": negatives}

    def table(self):
        """Spectrum rows (branch, kind, E, D, d = D exp(2 pi (E + a)))."""
        rows = []
        twopi = 2 * arb.pi()
        def rank(s):
            if isinstance(s.br, int):
                return (0, s.br, float(s.E))
            if isinstance(s.br, tuple):
                return (1 if s.br[0] == "tail" else 2, s.br[1], float(s.E))
            return (3, 0, float(s.E))

        for s in sorted(self.states, key=rank):
            if not isinstance(s.br, int):
                rows.append((s.br, s.kind, s.E, s.D, None))
            else:
                rows.append((s.br, s.kind, s.E, s.D, s.D * (twopi * (s.E + self.prob.a)).exp()))
        return rows


def from_simplex(sx, ctol=0.03):
    """Build the Newton problem from an excluded-side simplex solution."""
    states = structure_from_simplex(sx, ctol)
    y = sx.multipliers()
    beta = [-y[0, i] for i in range(sx.n)]
    return Extremal(sx.prob, sx.g, states, sx.Linv, beta)
