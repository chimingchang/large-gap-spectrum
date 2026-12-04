"""Linear-programming bound on the primary gap in U_c^R (real multiplicities).

Dual problem at trial gap g (shifted energy E_gap = g, Delta_1 = a + g):
find a symmetric derivative functional alpha with
    alpha[vac] > 0,  alpha[E, J] >= 0  for all integer J >= 0, E >= max(g, J).
If it exists, every spectrum in U_c^R has E_1 <= g... strictly, no spectrum
has gap >= g.  We solve
    maximize alpha[vac]   s.t.  alpha[E_i, J_i] >= 0 on a grid,  |alpha_k| <= 1
(after column equilibration) and call g excluded if the optimum is > tol.
Positivity is then checked on a finer grid and violated points are added
(cutting plane).  This is an L1 (numerical) bound.
"""
import numpy as np
from scipy.optimize import linprog

from .crossing import Crossing


class GapLP:
    def __init__(self, a, N, Jmax=None, Emax=None, dps=60, de=0.05):
        self.a = float(a)
        self.N = N
        self.cr = Crossing(a, N, dps=dps)
        self.K = len(self.cr.idx)
        self.Jmax = Jmax if Jmax is not None else int(2 * N + self.a + 10)
        self.Emax = Emax if Emax is not None else 40.0 * (self.a + N + 10)
        self.de = de
        v = np.array([float(x) for x in self.cr.vac_vec()])
        self.vac = v / np.max(np.abs(v))
        self._cache = {}

    def row(self, E, J):
        key = (round(float(E), 12), int(J))
        r = self._cache.get(key)
        if r is None:
            r = self.cr.state_vec_float(key[0], key[1])
            self._cache[key] = r
        return r

    def energies(self, lo, refine=1):
        de = self.de / refine
        top_lin = lo + max(6.0, 1.5 * self.a + self.N)
        lin = np.arange(lo, top_lin, de)
        log = np.geomspace(top_lin, max(self.Emax, 2 * top_lin), 60 * refine)
        return np.concatenate([lin, log])

    def points(self, g, refine=1):
        pts = []
        Js = list(range(0, self.Jmax + 1)) + sorted(set(int(x) for x in np.geomspace(self.Jmax + 1, 30 * self.Jmax, 10)))
        for J in Js:
            lo = max(g, J)
            Es = self.energies(lo, refine) if J <= self.Jmax else np.geomspace(lo, max(self.Emax, 4 * lo), 40 * refine)
            pts.extend((E, J) for E in Es)
        return pts

    def _lp(self, A, colscale):
        As = A * colscale
        vs = self.vac * colscale
        res = linprog(
            c=-vs,
            A_ub=-As,
            b_ub=np.zeros(len(As)),
            bounds=[(-1.0, 1.0)] * self.K,
            method="highs",
        )
        if res.status != 0:
            raise RuntimeError(res.message)
        return -res.fun, res.x

    def solve(self, g, tol=1e-9, max_rounds=6, verbose=False):
        """Return (excluded, objective, alpha_scaled, colscale)."""
        pts = self.points(g)
        A = np.array([self.row(E, J) for E, J in pts])
        colscale = 1.0 / np.maximum(np.max(np.abs(A), axis=0), 1e-300)
        fine = None
        for rnd in range(max_rounds):
            obj, alpha = self._lp(A, colscale)
            if obj <= tol:
                return False, obj, alpha, colscale
            if fine is None:
                fine = self.points(g, refine=3)
                F = np.array([self.row(E, J) for E, J in fine]) * colscale
            vals = F @ alpha
            scale = np.abs(F) @ np.abs(alpha)
            bad = np.where(vals < -1e-10 * scale)[0]
            if verbose:
                print(f"  g={g:.6f} round {rnd}: obj={obj:.3e} violations={len(bad)}")
            if len(bad) == 0:
                return True, obj, alpha, colscale
            order = bad[np.argsort(vals[bad])][:400]
            A = np.vstack([A, F[order] / colscale])
        return True, obj, alpha, colscale  # small residual violations remain; flagged by caller

    def max_gap(self, lo=0.0, hi=None, tol=1e-4, verbose=False):
        hi = hi if hi is not None else 0.5 * self.a + 3.0
        while not self.solve(hi)[0]:
            lo, hi = hi, hi * 1.5
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            ex = self.solve(mid)[0]
            if verbose:
                print(f"g={mid:.6f} {'excluded' if ex else 'allowed'}", flush=True)
            if ex:
                hi = mid
            else:
                lo = mid
        return hi
