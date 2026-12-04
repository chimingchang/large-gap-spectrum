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
| `lgs/simplex.py` | Arb (multiprecision) primal simplex with column generation |
| `lgs/extremal.py` | primal-dual Newton for the extremal spectrum, certificate |
| `lgs/driver.py` | bisection + Newton + active-set refinement (`extremal_gap`) |
| `validate.py` | crossing vectors checked on the c = 1 boson and the c = 8 E8 partition function |
| `sweep.py` | `python sweep.py spin\|spinless A N1 N2 ...` -> `results/<kind>_a<A>.jsonl` |
| `analyze.py` | tables from `results/*.jsonl` |

Requirements: `pip install python-flint mpmath numpy scipy`.

## Method in brief

Float64 linear programming is useless here beyond N ~ 20: the feasibility margins of
the truncated crossing equations are exponentially small in N. Everything is therefore
done in Arb at 256 + 24 N bits.

1. *Simplex.* At a trial gap g, minimise the total weight on states below the gap subject
   to the crossing equations. The optimum is 0 iff g is allowed. Changing g only changes
   costs, so the bisection is warm-started. New columns come from exact maximisation of
   the reduced cost, a polynomial in E on each spin branch.
2. *Newton.* The simplex solution near the optimum gives the structure (which states sit
   on the gap, on the twist floor E = J, or in the interior). The KKT system — crossing
   equations plus "the functional vanishes on every state, with zero slope at interior
   states" — is square and is solved by damped Newton to ~100 digits.
3. *Certificate.* Positivity of the functional is checked on every branch by isolating
   all real critical points; where it fails, a state is inserted there and Newton repeated.

All spins: integer spins J <= jmax are imposed directly. For J > jmax the code imposes a
sufficient condition (nonnegative Taylor coefficients in the left-moving weight at spin
jmax + 1), which makes the functional nonnegative for all real spins >= jmax + 1. Without
this the LP optimum is slightly too low and its functional is negative at large spin.
Results do not change when jmax is varied.

`Q`: with u = (z+w)/2, v = (z-w)/2 the functionals are d_u^p d_v^q (p odd, q even).
`Q` keeps q <= Q. Q = 0 is exactly the spinless problem (checked to 18 digits); the
default keeps everything.

## Known limitations

- Convergence in N is geometric but slow, and slower for larger a (ratio per 4 orders:
  0.75 at a = 1, 0.86 at a = 4). The spinning problem has (N+1)(N+3)/8 equations; N = 27
  takes 20-60 minutes per point on one core. a ~ 30 is out of reach with this basis.
- Spinless runs with N >= 71 stall: the optimum contains a state at infinity and column
  generation keeps chasing it. N <= 63 is unaffected.
- A certificate marked "level: functional >= -1e-25 ..." has residual negativity below
  1e-25 relative; the gap digits reported are unaffected.
- SDPB was not used (its container could not be run in the cloud session).
