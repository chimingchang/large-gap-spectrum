# Handoff — large-gap-spectrum (2026-12-04)

Status: **work in progress, nothing here is a result yet.** Step A was started and
stopped at a numerical-stability problem. All code is L1 (float) exploration.
Owner: Chi-Ming (writes Traditional Chinese; reply in Traditional Chinese).

## Goal

Compute concrete energy levels and degeneracies of large-gap spectra in the
class U_c of Atlas problem 59 (discrete, positive integer multiplicities,
integer spin, full S/T invariance, unique Virasoro vacuum, every nonvacuum
primary has h, hbar >= a/2), for fixed kappa or fixed delta.

## Conventions

- c_L = c_R = c, total central charge 2c. a = (c-1)/12.
- E = Delta - a (shifted energy), J = h - hbar. Uncensored: E >= |J|.
- Fixed kappa: E_1 = kappa a. Fixed delta: E_1 = delta. Delta_1 = a + E_1.
- Known bounds on gamma_Z = limsup Delta_1/c: (1+K0)/12 ~ 0.0952 (conditional on
  P1-P4) <= gamma_Z <= 2333/20000 = 0.11665. See
  `integral-modular-extremal-gap/research/RESULTS.md`.

## Agreed plan

- **A (first, approved by Chi-Ming).** Real-multiplicity relaxation U_c^R:
  spinning LP for a ~ 1-30. Outputs: G_R(a)/c curve, extremal levels (zeros of
  the extremal functional) with spins and real multiplicities, a uniqueness
  test (min/max LP of each multiplicity at the optimal gap), comparison with
  0.11665 and with the spinless benchmark below.
- **Explicit extra output requested by Chi-Ming:** for each a, report the
  bootstrap upper bound next to the best lower bound from the *real
  (non-integer) version of the MWK-discretization construction*, and the size
  of the difference. Question: do the two coincide for real multiplicities?
  Nothing has been done on the lower-bound side yet; how to define/compute the
  real-weight construction's best gap at moderate a is open.
- **B.** Two-sided degeneracy bounds + integrality (cf. arXiv:2308.08725) to
  bound G_Z(a) and measure the integrality deficit G_R - G_Z.
- **C.** Use the real extremal spectrum as a gauge fixing of the construction
  family: at gap G_R - eps, replace the lexicographic node selector by a convex
  objective ("closest to the real extremal spectrum").
- Chi-Ming's concern behind C: the construction (paper Sec. 2-4: initialization
  nu_first/B/anchor, cell schedule, node selector) gives a large family of
  partition functions with many redundant degrees of freedom and no effective
  parametrization. Proposed ideas, not yet confirmed by Chi-Ming:
  harmonic coordinates (Eisenstein spectral function + Maass cusp coefficients)
  as non-redundant linear coordinates in which gap = linear, positivity = cone;
  integer family as prefix tree + convex fiber of compatible positive real
  tails; Jacobian/SVD of construction parameters -> low levels to quantify
  redundancy.
- Chi-Ming's requirement: real-weight tails are acceptable only if later
  recursion is guaranteed to discretize them into positive integers.
- Chi-Ming's own idea: the max-gap spectrum at fixed c may be unique, avoiding
  the parametrization problem. Assessment given: plausible and computable for
  U_c^R; for integers, existence of a maximizer follows from ACACIA's
  compactness theorem, uniqueness unknown, and the construction has zero
  moment reserve at the maximum.

## Rigor levels (as explained to Chi-Ming)

- L1 numerical: floating point, sampled checks.
- L2 finite certificate: Arb interval proof about a concrete finite object
  (prefix + tail, residual on a region, reserve margin of the next cell).
- L3 theorem-level: levels are a prefix of a true member of U_c. Proposed
  hybrid: L2 recursion up to E_switch + an effective tail theorem above it
  (the tail theorem does not exist yet).

## What is implemented

- `lgs/crossing.py`: derivative crossing vectors. Uses g_e(z) = exp(z/4 - 2 pi e e^z)
  with tau = i e^z, tau and taubar independent; functional basis d_z^m d_w^n at 0,
  m+n odd, symmetrized in (m,n) (so parity-symmetric functionals only).
  `bell_polys` checked against mpmath numerical derivatives to 1e-40.
  `state_vec_float` (python-flint) agrees with the mpmath version to 3e-16.
  Vacuum uses chi_vac = q^{-a/2}(1-q) per side.
- `lgs/lp.py`: `GapLP(a, N)` — grid LP with HiGHS, maximize alpha[vac] with box
  bounds, cutting-plane refinement, bisection in the gap.
- `lgs/spinless.py`: `SpinlessLP(a, N)` — z = w restriction, odd derivatives.
  Note it allows any E >= g (no twist floor).

Dependencies: numpy, scipy, mpmath, python-flint (pip).

## Tests run and what they show (not validated results)

Spinless benchmark, exact optima Delta_1 = 1 at c=4 and 2 at c=12 (quoted in 2611.00174v1):

| c | N=11 | 21 | 31 | 41 |
|---|---|---|---|---|
| 4 | 1.0159 | 1.0033 | 0.9999 | 0.9987 |
| 12 | 2.1315 | 2.0465 | 2.1437 | 2.3225 |

c=4 goes slightly *below* the exact optimum at N=41 and c=12 is non-monotone
in N. Both are impossible for a correct bound, so the float LP is unreliable
beyond N ~ 20.

Spinning LP at a = 1 (c = 13), E_gap bound: N=7: 1.381, N=11: 1.263,
N=15: 1.198, N=19: 1.164; N=23 crashed (HiGHS status 15, model status
unknown). Not converged, not cross-checked against any known value, and
subject to the same instability. Do not quote these numbers.

The spinning setup has **not** been validated against a known case
(e.g. Collier-Lin-Yin arXiv:1608.06241 bounds, or a known partition function
fed through `state_vec` to confirm the crossing equations vanish). Do that first.

## The numerical-stability issue and what was tried

Derivative-basis rows span many orders of magnitude and are nearly dependent;
float64 simplex loses the answer as N grows.

Tried: per-row positive rescaling; column equilibration; replacing the
"alpha[vac] = 1 feasibility" LP by "maximize alpha[vac] with |alpha_k| <= 1"
(the first formulation gave nonsense, gap bound growing with N); computing
rows in high precision (flint) before casting to float; cutting planes with a
relative violation tolerance of 1e-10.

Not tried: a multiprecision solver (SDPB, or sdpa-multiprecision); polynomial
positivity as SDP instead of a grid; a better-conditioned basis (Laguerre /
orthogonalized functionals); the exclusion threshold `tol=1e-9` on the
objective is ad hoc. Docker daemon can be started in the cloud container
(`dockerd &` as root) but the SDPB image was not pulled; network policy may
block it.

## Spinless benchmark paper

"The spinless modular bootstrap at large central charge",
https://hexagonmath.org/2611.00174v1 (the paper Chi-Ming means by "the
Anthropic one"). Read only through an automated summary of the abstract page
and part of main.tex (direct download was blocked by the proxy):
Delta_1 <= c/Lambda_V + o(c), Lambda_V = 12 pi^2/(pi^2 + 4 arcsinh^2 1) ~ 9.1266,
i.e. slope 1/Lambda_V ~ 0.10957; explicit functional gives
c/Lambda_V + 0.483 c^{1/3} + O(1); conjectured optimum
c/Lambda_V + 0.27666 c^{1/3} + O(1); numerics for 24 <= c <= 2048. Same
conventions a = (c-1)/12, t = Delta - a. Sections 5, 7, 9 (numerics table,
explicit functional, zero density rho_U) were not read.

Open point to resolve with Chi-Ming: 0.10957 is below the repos' proven upper
bound 0.11665 for gamma_Z. A spinless functional bound applies to U_c too, so
if the paper's theorem holds as stated it would improve the upper bound to
~0.1096. This has not been checked (status of the paper's proofs, exact class
of spectra). Intended use in step A: benchmark (spinning bound <= spinless
bound at each a) and comparison of zero locations.

## Access notes

ACACIA0047/modular-bootstrap, yuriever/modular-bootstrap and
ACACIA0047/ai-forum (issue 9) could not be read from the cloud session. The
2026-10-07 snapshot in `integral-modular-extremal-gap/sources/` was used.
ReikoAntoneva/modular-bootstrap-lean is public.

## Next steps

1. Validate `crossing.py` on a known modular-invariant partition function and
   reproduce a published spinning bound.
2. Fix the solver (multiprecision / SDP), then recover c=4 and c=12 spinless.
3. Run step A sweep; extract extremal spectrum; uniqueness test.
4. Define and compute the real-weight construction lower bound for the
   upper-vs-lower comparison.
