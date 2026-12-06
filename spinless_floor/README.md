# Spinless band clearing and inserted levels

Independent reproduction of the spinless ("one-variable") band-clearing certificates of
McMorrow, Zenodo 10.5281/zenodo.24628268 (pure band clearing) and 24652799 (inserted
levels; only its abstract was available). Results: [RESULTS.md](RESULTS.md).

Setting: a = (c-1)/12, t = Delta - a. A measure (vacuum 1,-2,1 at t = -a, -a+1, -a+2, plus a
non-negative measure m on [T, oo)) must be self-dual under
(H f)(s) = 2 pi int_0^oo J0(4 pi sqrt(s t)) f(t) dt. The image of the vacuum is the Cardy
density rho_C(t) = 2 pi [I0(4 pi sqrt(a t)) - 2 I0(4 pi sqrt((a-1) t)) + I0(4 pi sqrt((a-2) t))];
an atom w delta(t - t_i) has image w 2 pi J0(4 pi sqrt(t_i t)). The band (0, T) is cleared by
adding u + Hu with u supported on [0, T], (1 + P_T H P_T) u = -(sum of images) on (0, T).
The certificate is m = sum_i w_i delta_{t_i} + sigma dt, sigma = images + Hu on t > T; it is
valid if all w_i >= 0 and sigma >= 0. Then no spinless functional can prove a gap below T.

| file | content |
|---|---|
| `core.py` | Gauss-Legendre (Nystrom) discretisation of 1 + P_T H P_T in Arb, solve, density above T |
| `pure.py` | pure band clearing: slack at given T, critical T by bisection, smallest eigenvalue mu |
| `mplp.py` | dense multiprecision revised simplex (dual of the weight LP), pooled pricing |
| `insert.py`, `drive.py` | LP over atom weights on a candidate grid, refinement of positions; `python drive.py a T L [h0] [target]` with exact rationals, atoms on [T, T+L] |
| `verify.py` | independent check of a stored certificate with a larger quadrature, more precision and another grid |
| `certs/` | verified certificates (exact rational positions, 120-digit weights) |

Everything is numerical (midpoint Arb arithmetic, positivity checked on grids), not a
rigorous interval proof. Pitfall found on the way: T and the atom positions must be parsed
at working precision (exact rationals); the solutions are sensitive to T at the 1e-16 level.
