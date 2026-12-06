# large-gap-spectrum

Numerics for large-gap spectra in the class U_c of Atlas problem 59 (2d CFT torus
partition functions with a unique Virasoro vacuum, integer spins, and every nonvacuum
primary uncensored, h, hbar >= (c-1)/24).

**Step A (this code): the real-multiplicity relaxation U_c^R.** For a = (c-1)/12 and a
derivative order N it computes

- the largest gap E_gap = Delta_gap - a allowed by the crossing equations of order <= N
  (a valid upper bound on the gap of every member of U_c, hence of U_c^Z);
- the extremal spectrum: levels E and real multiplicities d for every spin;
- a certificate: all multiplicities positive, the extremal functional nonnegative on every
  allowed state of *every* spin, and the support columns linearly independent (so the
  extremal solution of the truncated problem is unique).

Results and their interpretation are in [RESULTS.md](RESULTS.md).

## Conventions

c_L = c_R = c, a = (c-1)/12, E = Delta - a, J = h - hbar, uncensored: E >= |J|.
Multiplicities at J > 0 count spins +J and -J together (the functionals are parity even).

## Layout

| file | content |
|---|---|
| `lgs/core.py` | exact polynomials P_m with d^m/dz^m exp(wz - x e^z) = e^{-x} P_m(x) |
| `lgs/problems.py` | `Spinning(a, N, jmax, Q)` and `Spinless(a, N)`: crossing columns, their E-derivatives, vacuum column, functional as a polynomial on each branch |
| `lgs/simplex.py` | Arb (multiprecision) primal simplex with column generation, Devex pricing, two-tier (candidate list) pricing |
| `lgs/extremal.py` | primal-dual Newton for the extremal spectrum, certificate |
| `lgs/continuation.py` | active-set loop around Newton (`solve_active`), restart from a stored spectrum, experimental continuation in a |
| `lgs/driver.py` | `extremal_from_above` (spinning: start from the spinless gap) and `extremal_gap` (bisection; used for spinless) |
| `validate.py` | crossing vectors checked on the c = 1 boson and the c = 8 E8 partition function |
| `sweep.py` | `python sweep.py spin\|spinless A N1 N2 ...` -> `results/<kind>_a<A>.jsonl` (run spinless first: the spinning sweep starts from it) |
| `repolish.py` | re-converge stored results with a loose certificate |
| `analyze.py` | tables from `results/*.jsonl` |

Requirements: `pip install python-flint mpmath numpy scipy`.

## Method in brief

Float64 linear programming is useless here beyond N ~ 20: the feasibility margins of
the truncated crossing equations are exponentially small in N. Everything is therefore
done in Arb at 256 + 24 N bits.

1. *Simplex.* At a trial gap g, minimise the total weight on states below the gap subject
   to the crossing equations. The optimum obj(g) is 0 iff g is allowed. Changing g only
   changes costs, so successive solves are warm-started. New columns come from exact
   maximisation of the reduced cost, a polynomial in E on each spin branch. Entering
   columns are chosen by Devex scores from a short candidate list that is refreshed by
   a full pricing pass only when it goes stale (full Arb pricing on every pivot used to
   dominate the run time).
2. *Starting point.* The spinless problem is the Q = 0 sub-problem of the spinning one,
   so the spinless gap at the same N is a rigorous upper bound on the spinning gap, and
   for a >= 3 it is within 1e-3 .. 1e-5 of it. `extremal_from_above` solves the LP just
   above the spinless value and moves the trial gap down by the secant rule on obj(g)
   (which is nearly linear above g*). Only excluded-side solves are needed.
3. *Newton.* An excluded-side simplex solution close to g* gives the structure (which
   states sit on the gap, on the twist floor E = J, or in the interior). The KKT system —
   crossing equations plus "the functional vanishes on every state, with zero slope at
   interior states" — is square and is solved by damped Newton. The linear solves use
   midpoints (`algorithm="approx"`) and an exact (midpoint) preconditioner: carrying
   error balls through the Jacobian had silently degraded Newton to linear convergence
   (60 iterations instead of 4).
4. *Active set and certificate.* Positivity of the functional is checked on every branch
   by isolating all real critical points. `solve_active` repairs the support (drop a
   state whose weight went negative, add one where the functional is most negative,
   reclassify a state that reached its floor) and repeats Newton until the certificate
   passes. For nearly spin-degenerate spectra (a >= 8) this can go on chasing violations
   of relative size 1e-40 and below; after 15 rounds the best point whose only defect is
   negativity below 1e-25 is accepted and flagged `cert.level = "loose: ..."`.

All spins: integer spins J <= jmax are imposed directly. For J > jmax the code imposes a
sufficient condition (nonnegative Taylor coefficients in the left-moving weight at spin
jmax + 1), which makes the functional nonnegative for all real spins >= jmax + 1. Without
this the LP optimum is slightly too low and its functional is negative at large spin.
The condition is only harmless if jmax + 1 lies above the highest level of the extremal
spectrum: with jmax = N it binds for a >= 6 at small N and the bound comes out weaker
than the true one (even above the spinless bound). `sweep.py` therefore sets
jmax = max(N, top spinless level + 5) and records `tail_clear`. With that, results do not
change when jmax is varied (checked to 30 digits at a = 8, N = 15, jmax = 18, 22, 30).

`Q`: with u = (z+w)/2, v = (z-w)/2 the functionals are d_u^p d_v^q (p odd, q even).
`Q` keeps q <= Q. Q = 0 is exactly the spinless problem (checked to 18 digits); the
default keeps everything.

## Cost

One core, 256 + 24 N bits. Spinless: seconds up to N = 47. Spinning, per point:

| N | equations | a = 5 | a = 8-10 |
|---|---|---|---|
| 19 | 55 | 8 s | 0.5-2 min |
| 23 | 78 | 30 s | 0.5-12 min |
| 27 | 105 | 1.5 min | 7-30 min |
| 31 | 136 | 4-15 min (a = 1-7) | not finished |

(Before the Newton and pricing fixes a = 4, N = 23 took 25 minutes; it now takes 27 s.)
Large a is slower because the spectrum is nearly spin-degenerate: the support of the LP
solution at g > g* differs from the support at g* until g - g* is ~1e-7, so several
warm-started LP solves are needed before Newton converges.

## Known limitations

- Convergence in N is geometric but slow, and slower for larger a (ratio per 4 orders:
  0.75 at a = 1, 0.86 at a = 4). a ~ 30 at useful N is still out of reach.
- `continue_in_a` (follow the solution in a at fixed N; only the vacuum column changes)
  works but is not competitive: the support changes every ~0.03 in a, each change costs
  a few Newton solves, and states entering from infinity stall it. Kept as experimental.
- Spinless runs with N >= 71 stalled with the old driver (a state at infinity); not
  re-tested with the new Newton.
- A certificate marked "loose" has residual negativity below 1e-25 relative (in practice
  1e-31 .. 1e-56); the gap digits reported are unaffected.
- SDPB was not used (its container could not be run in the cloud session).
