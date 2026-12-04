"""Linear-programming bound on the primary gap in U_c^R (real multiplicities).

Dual problem at trial gap g (shifted energy E_gap = g, Delta_1 = a + g):
find a symmetric derivative functional alpha with
    alpha[vac] = 1,  alpha[E, J] >= 0  for all integer J >= 0, E >= max(g, |J|).
If it exists, every spectrum in U_c^R has E_1 <= g.

Positivity is imposed on a finite grid and then checked on a finer grid,
adding violated points (cutting plane).  This is an L1 (numerical) bound.
"""
import numpy as np
import mpmath as mp
from scipy.optimize import linprog

from .crossing import Crossing


def energy_grid(lo, Emax, n_lin=60, n_log=60, width=None):
    lo = float(lo)
    width = width or max(4.0, 0.5 * lo)
    lin = np.linspace(lo, lo + width, n_lin)
    log = np.geomspace(lo + width, max(Emax, lo + 2 * width), n_log)
    return np.unique(np.concatenate([lin, log]))


class GapLP:
    def __init__(self, a, N, Jmax=None, Emax=None, dps=60):
        self.a = a
        self.N = N
        self.cr = Crossing(a, N, dps=dps)
        self.K = len(self.cr.idx)
        self.Jmax = Jmax if Jmax is not None else int(2 * N + a + 10)
        self.Emax = Emax if Emax is not None else 50.0 * (a + N + 10)
        vac = np.array([float(v) for v in self._normalize(self.cr.vac_vec())[0]])
        self._vac_raw = self.cr.vac_vec()
        self._cache = {}

    @staticmethod
    def _normalize(vec):
        s = max(abs(v) for v in vec)
        return [v / s for v in vec], s

    def row(self, E, J):
        key = (float(E), int(J))
        if key not in self._cache:
            v = self.cr.state_vec(mp.mpf(E), J)
            # positive rescaling of a row does not change the constraint
            s = max(abs(x) for x in v)
            self._cache[key] = np.array([float(x / s) for x in v])
        return self._cache[key]

    def points(self, g, dense=1.0):
        pts = []
        Js = list(range(0, self.Jmax + 1)) + [int(x) for x in np.geomspace(self.Jmax + 1, 20 * self.Jmax, 8)]
        for J in Js:
            lo = max(g, J)
            n = int(40 * dense) if J <= self.Jmax else 15
            for E in energy_grid(lo, max(self.Emax, 4 * lo), n_lin=n, n_log=n):
                pts.append((E, J))
        return pts

    def solve(self, g, max_rounds=8, check_dense=4.0, verbose=False):
        """Return (feasible, alpha, column_scale)."""
        pts = self.points(g)
        A = np.array([self.row(E, J) for E, J in pts])
        vac = np.array([float(x) for x in self._vac_raw])
        # column equilibration
        colscale = 1.0 / np.maximum(np.max(np.abs(A), axis=0), 1e-300)
        for rnd in range(max_rounds):
            As = A * colscale
            vs = vac * colscale
            vs_norm = np.max(np.abs(vs))
            # minimize sum of functional evaluated on rows (keeps it bounded), s.t. alpha.vac = 1
            res = linprog(
                c=np.zeros(self.K),
                A_ub=-As,
                b_ub=np.zeros(len(As)),
                A_eq=(vs / vs_norm)[None, :],
                b_eq=[1.0],
                bounds=[(-1e6, 1e6)] * self.K,
                method="highs",
            )
            if res.status != 0:
                return False, None, colscale
            alpha = res.x
            # check on a denser grid
            fine = self.points(g, dense=check_dense)
            bad = []
            for (E, J) in fine:
                r = self.row(E, J) * colscale
                val = r @ alpha
                if val < -1e-9 * np.max(np.abs(r * alpha)):
                    bad.append((E, J, val))
            if verbose:
                print(f"  g={g:.6f} round {rnd}: {len(bad)} violations")
            if not bad:
                return True, alpha, colscale
            bad.sort(key=lambda t: t[2])
            new = [self.row(E, J) for E, J, _ in bad[:200]]
            A = np.vstack([A, np.array(new)])
        return False, None, colscale

    def max_gap(self, lo=None, hi=None, tol=1e-4, verbose=False):
        """Bisection for the smallest g at which the dual is feasible."""
        lo = 0.0 if lo is None else lo
        hi = hi if hi is not None else 0.5 * self.a + 3.0
        ok, _, _ = self.solve(hi)
        while not ok:
            hi *= 1.5
            ok, _, _ = self.solve(hi)
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            ok, _, _ = self.solve(mid)
            if verbose:
                print(f"g={mid:.6f} {'excluded' if ok else 'allowed'}")
            if ok:
                hi = mid
            else:
                lo = mid
        return hi
