"""Real (continuous, non-integer) version of the band-clearing initial function

    F_B^clear = F_MWK + 6 A_B + Repair_B[ -mu_MWK |_{0<E<=B} ]

of Chang-Liu-Ma (Secs. 2.3 and 3), evaluated numerically at moderate a.
All densities are w.r.t. d omega_J = dE / sqrt(E^2 - J^2).
"""
import numpy as np
import kernel as k

M_SUM = 4000


def band_nodes(B, n=16):
    """Gauss-Legendre nodes for d omega_J on (|J|, B), all |J| < B.
    Returns arrays J, E, w (w includes the d omega_J Jacobian)."""
    x, w = np.polynomial.legendre.leggauss(n)
    Js, Es, ws = [], [], []
    jm = int(np.ceil(B)) - 1
    for J in range(-jm, jm + 1):
        smax = np.sqrt(B - abs(J))
        s = 0.5 * smax * (x + 1); wsq = 0.5 * smax * w
        Es.append(abs(J) + s * s)
        ws.append(2 * wsq / (s if J == 0 else np.sqrt(s * s + 2 * abs(J))))
        Js.append(np.full(n, J))
    return np.concatenate(Js), np.concatenate(Es), np.concatenate(ws)


def kern(Jo, Eo, Ji, Ei, fn=k.R):
    """Kernel matrix between output points (Jo,Eo) and input points (Ji,Ei)."""
    Jo = np.asarray(Jo); Ji = np.asarray(Ji); Eo = np.asarray(Eo, float); Ei = np.asarray(Ei, float)
    out = np.zeros((len(Jo), len(Ji)))
    for a_ in np.unique(Jo):
        ia = np.where(Jo == a_)[0]
        for b_ in np.unique(Ji):
            ib = np.where(Ji == b_)[0]
            out[np.ix_(ia, ib)] = fn(int(a_), Eo[ia], int(b_), Ei[ib], M_SUM)
    return out


class Clear:
    def __init__(self, a, B, n=16, n_anchor=16):
        self.a, self.B = a, B
        self.J, self.E, self.w = band_nodes(B, n)
        nb = len(self.J)
        self.cthr = np.array([k.c_thr(int(j)) for j in self.J])
        # band operator P = I + R_B (Nystrom)
        self.Rbb = kern(self.J, self.E, self.J, self.E)
        self.P = np.eye(nb) + self.Rbb * self.w[None, :]
        self.cond = np.linalg.cond(self.P)
        # anchor: scalar seed on [2B, 3B]
        x, w = np.polynomial.legendre.leggauss(n_anchor)
        self.Ea = 2.5 * B + 0.5 * B * x
        self.wa = 0.5 * B * w / self.Ea                      # d omega_0
        self.Rba = kern(self.J, self.E, np.zeros(n_anchor, int), self.Ea)   # band <- anchor
        # zeta_B(E',0) = c_0 - t( I_B[ R(.,E') d omega ] ),  I_B[nu] = nu - u d omega
        # for nu = r d omega:  I_B[nu] has density P^{-1} r
        self.Pinv_Rba = np.linalg.solve(self.P, self.Rba)
        self.zeta = -1.0 - (self.cthr * self.w) @ self.Pinv_Rba
        self.N = np.sum(self.wa * self.zeta ** 2)
        self.psi = self.zeta / self.N                        # density of psi_B w.r.t. d omega_0
        # v_B = I_B[R_B psi]: density
        self.v = self.Pinv_Rba @ (self.wa * self.psi)
        # check t(theta_B) = 1
        self.t_theta = -np.sum(self.wa * self.psi) - np.sum(self.cthr * self.w * self.v)
        # MWK band density and seed w = I_B[-mu_MWK]: mu_MWK band = m d omega  => w = -P^{-1} m d omega
        self.m_band = np.zeros(nb)
        for Ep, Jp, wt in k.vacuum_seeds(a):
            self.m_band += wt * kern(self.J, self.E, [Jp], [Ep], fn=k.Q)[:, 0]
        self.wseed = -np.linalg.solve(self.P, self.m_band)
        self.t_w = np.sum(self.cthr * self.w * self.wseed)
        # total seed: band density  wseed - T v_B(-1)...  F = MWK + C[w] + (6 - t(w)) C[theta],
        # theta = psi - v
        self.T = 6.0 - self.t_w
        self.band_seed = self.wseed - self.T * self.v
        self.anchor_seed = self.T * self.psi
        # residual band density of the total (should vanish)
        self.band_resid = (self.m_band + self.band_seed + self.Rbb @ (self.w * self.band_seed)
                           + self.Rba @ (self.wa * self.anchor_seed))

    def density(self, J, E, parts=False):
        """Density of F_B^clear at spin J, energies E (> max(B,|J|)), w.r.t. d omega_J."""
        E = np.atleast_1d(np.asarray(E, float))
        Jo = np.full(len(E), J)
        mwk = np.zeros(len(E))
        for Ep, Jp, wt in k.vacuum_seeds(self.a):
            mwk += wt * kern(Jo, E, [Jp], [Ep], fn=k.Q)[:, 0]
        rep = kern(Jo, E, self.J, self.E) @ (self.w * self.band_seed)
        rep += kern(Jo, E, np.zeros(len(self.Ea), int), self.Ea) @ (self.wa * self.anchor_seed)
        if J == 0:
            inside = (E >= 2 * self.B) & (E <= 3 * self.B)
            if inside.any():
                # direct anchor density T psi(E): zeta_B evaluated at E
                Rb = kern(self.J, self.E, np.zeros(inside.sum(), int), E[inside])
                z = -1.0 - (self.cthr * self.w) @ np.linalg.solve(self.P, Rb)
                rep[inside] += self.T * z / self.N
        return (mwk, rep) if parts else mwk + rep


if __name__ == "__main__":
    import sys, time
    a, B = float(sys.argv[1]), float(sys.argv[2])
    t = time.time()
    c = Clear(a, B)
    print("a", a, "B", B, "cond(P)", c.cond, "t(theta)", c.t_theta, "T", c.T,
          "max|band resid|", np.abs(c.band_resid).max(), "max|m_band|", np.abs(c.m_band).max())
    for J in range(0, 7):
        lo = max(B, J)
        E = lo + np.array([1e-3, 0.01, 0.03, 0.1, 0.2, 0.4, 0.7, 1, 1.5, 2, 3, 4, 6, 8, 12])
        mwk, rep = c.density(J, E, parts=True)
        print("J", J)
        for e, x1, x2 in zip(E, mwk, rep):
            print("   E %8.4f  mwk %14.6e  repair %14.6e  total %14.6e" % (e, x1, x2, x1 + x2))
    print("time", time.time() - t)
