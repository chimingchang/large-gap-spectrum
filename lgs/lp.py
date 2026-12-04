"""Float LP on high-precision-preconditioned crossing columns.

The raw derivative-basis rows are nearly dependent over many orders of magnitude, which
makes a float64 LP on them meaningless beyond N ~ 20.  Here the columns are computed in
Arb, the row space is orthonormalised in Arb (Cholesky of the Gram matrix of a reference
grid), and only then cast to float64.  The float LP is used solely to *locate* the
extremal structure; the numbers reported come from the Arb Newton solve in extremal.py.
"""
import numpy as np
from flint import arb, arb_mat
from scipy.optimize import linprog


def cholesky_inverse(G):
    """Return Linv with Linv G Linv^T = 1 (G symmetric positive definite arb_mat)."""
    n = G.nrows()
    L = [[arb(0)] * n for _ in range(n)]
    for i in range(n):
        Li = L[i]
        for j in range(i + 1):
            Lj = L[j]
            s = G[i, j]
            for k in range(j):
                s -= Li[k] * Lj[k]
            if i == j:
                if not (s > 0):
                    raise ArithmeticError("Gram matrix not positive definite at precision; raise ctx.prec")
                Li[j] = s.sqrt()
            else:
                Li[j] = s / Lj[j]
    Lm = arb_mat(n, n, [x for row in L for x in row])
    return Lm.inv()


def default_offsets(umax, h0=0.02, growth=1.03):
    u, h, out = 0.0, h0, [0.0]
    while u < umax:
        u += h
        h *= growth
        out.append(u)
    return out


class GridLP:
    def __init__(self, prob, g_lo, umax=None, h0=0.02, growth=1.03, verbose=False):
        self.prob = prob
        self.verbose = verbose
        n = prob.n
        if umax is None:
            umax = 3.0 * prob.N
        offs = default_offsets(umax, h0, growth)
        self.pts = []
        for br in prob.branches():
            e0 = float(prob.emin(br, arb(g_lo)).mid())
            for u in offs:
                self.pts.append((br, e0 + u))
        cols = [prob.col(br, arb(E)) for br, E in self.pts]
        cols = [self._rough_scale(c) for c in cols]
        M = len(cols)
        V = arb_mat(n, M, [cols[j][i] for i in range(n) for j in range(M)])
        G = V * V.transpose()
        self.Linv = cholesky_inverse(G)
        Q = self.Linv * V
        self.Q = self._to_float(Q)
        self.Q /= np.linalg.norm(self.Q, axis=0)
        b = self.Linv * arb_mat(n, 1, [-x for x in prob.vac()])
        bf = self._to_float(b)[:, 0]
        self.bnorm = np.linalg.norm(bf)
        self.b = bf / self.bnorm
        self.E = np.array([E for _, E in self.pts])
        self.br = np.array([br for br, _ in self.pts])
        self._extra = {}

    @staticmethod
    def _rough_scale(c):
        m = max(abs(x) for x in c)
        s = arb(2) ** (-int(float(m.mid().log() / arb(2).log())))
        return [x * s for x in c]

    @staticmethod
    def _to_float(Mx):
        n, m = Mx.nrows(), Mx.ncols()
        # entries can exceed the double range before column normalisation
        out = np.empty((n, m))
        for j in range(m):
            col = [Mx[i, j] for i in range(n)]
            mx = max(abs(x) for x in col)
            if mx.is_zero():
                out[:, j] = 0
                continue
            for i in range(n):
                out[i, j] = float((col[i] / mx).mid())
        return out

    def fcol(self, br, E):
        """Preconditioned, normalised float column at an arbitrary point (cached)."""
        key = (br, float(E.mid()) if isinstance(E, arb) else float(E))
        if key not in self._extra:
            c = self.prob.col(br, E if isinstance(E, arb) else arb(E))
            q = self._to_float(self.Linv * arb_mat(self.prob.n, 1, c))[:, 0]
            self._extra[key] = q / np.linalg.norm(q)
        return self._extra[key]

    def columns(self, g, extra=()):
        """Allowed column set at gap g: grid points above the floor, boundary points, extras."""
        prob = self.prob
        labels, mats = [], []
        for br in prob.branches():
            em = float(prob.emin(br, arb(g)).mid())
            sel = np.where((self.br == br) & (self.E > em + 1e-12))[0]
            labels.append((br, em))
            mats.append(self.fcol(br, em)[:, None])
            labels += [(br, self.E[i]) for i in sel]
            mats.append(self.Q[:, sel])
        for br, E in extra:
            em = float(prob.emin(br, arb(g)).mid())
            if E > em + 1e-12:
                labels.append((br, E))
                mats.append(self.fcol(br, E)[:, None])
        return labels, np.hstack(mats)

    def solve(self, g, extra=()):
        """Elastic phase-1 LP.  Returns (rho, labels, d, y): rho = 0 iff gap g is allowed
        (on this column set); y is the dual functional in preconditioned coordinates."""
        labels, A = self.columns(g, extra)
        n, M = A.shape
        Aeq = np.hstack([A, np.eye(n), -np.eye(n)])
        cost = np.concatenate([np.zeros(M), np.ones(2 * n)])
        res = linprog(cost, A_eq=Aeq, b_eq=self.b, bounds=(0, None), method="highs-ds",
                      options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
        if res.status != 0:
            raise RuntimeError(f"HiGHS status {res.status}: {res.message}")
        return res.fun, labels, res.x[:M], res.eqlin.marginals

    def bisect(self, lo, hi, tol=1e-6, thresh=1e-8, extra=()):
        """Largest g with rho(g) <= thresh on the grid; lo must be allowed, hi excluded."""
        assert self.solve(lo, extra)[0] <= thresh, "lower end is excluded"
        assert self.solve(hi, extra)[0] > thresh, "upper end is allowed"
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            rho = self.solve(mid, extra)[0]
            if self.verbose:
                print(f"  g={mid:.8f} rho={rho:.3e}")
            if rho <= thresh:
                lo = mid
            else:
                hi = mid
        return lo, hi

    def alpha(self, y):
        """Map a float dual vector back to functional coefficients (arb list)."""
        n = self.prob.n
        ya = arb_mat(n, 1, [arb(float(v)) for v in y])
        al = self.Linv.transpose() * ya
        return [al[i, 0] for i in range(n)]
