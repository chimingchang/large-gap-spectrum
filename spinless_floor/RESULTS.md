# Spinless band clearing: reproduction of McMorrow's floors (2026-12-06)

Numerical, not interval-certified. t = Delta - (c-1)/12. t1_inf = 2.8366, 4.7767, 8.4748 at
c = 64, 128, 256 (table 2 of hexagonmath.org/2611.00174v1).

## 1. Pure band clearing (Zenodo 24628268, Result 2): reproduced

| c | certified 2 pi T (his) | mu = min eig(1 + P K P), ours | his | min sigma/rho_C at that T, ours | his | critical 2 pi T (T), ours | share of t1_inf |
|---|---|---|---|---|---|---|---|
| 64 | 29/4 | 1.1625e-7 | >= 1.05e-7 | 0.189 | ~0.20 | 7.4447 (1.1849) | 41.8% |
| 128 | 35/4 | 5.360e-10 | >= 4.82e-10 | 0.236 | ~0.24 | 9.0541 (1.4410) | 30.2% |
| 256 | 11 | 1.38547e-13 | 1.38547e-13 | 0.070 | ~0.07 | 11.1045 (1.7673) | 20.9% |

His non-rigorous scan (negative at 7.5 for c=64, positive at 9 for c=128, negative at 12 for
c=256) agrees. The certified floors are within 2-3% of the true limit of the pure construction.

## 2. Inserted levels (Zenodo 24652799): method reproduced, his numbers not yet reached

Family: finitely many atoms at t_i >= T with weights w_i >= 0, plus the band-clearing density.
For fixed T and candidate positions the weights are an LP: maximise the margin
M = min_{t>=T} sigma(t)/rho_C(t). M >= 0 is a certificate. Atoms on a grid in [T, T+L].
"verified" = recomputed by `verify.py` (different quadrature, +300 bits, other grid).

| c | T | share of t1_inf | L | margin M | levels used | status |
|---|---|---|---|---|---|---|
| 64 | 2.5 | 88.1% | 6 / 7 | -0.52 / -0.24 | | infeasible |
| 64 | 2.5 | 88.1% | 8 | +0.010 | 12 | LP |
| 64 | 2.5 | 88.1% | 10 | +0.246 | 14 | verified 0.2460 |
| 64 | 2.5 | 88.1% | 12 | +0.362 | 16 | verified 0.3611 |
| 64 | 2.6 | 91.7% | 10 | -0.19 | | infeasible |
| 64 | 2.7 | 95.2% | 12 / 15 | -0.62 / -0.32 | | infeasible |
| 64 | 2.7916 (his floor) | 98.4% | 12 / 16 | -1.33 / -0.86 | | infeasible |
| 128 | 3.0 | 62.8% | 11 | +0.975 | ~14 | verified 0.9753 |
| 128 | 3.75 | 78.5% | 12 | +0.586 | ~17 | verified 0.5849 |
| 128 | 4.3768 (his floor) | 91.6% | 12 | -3.45 | | infeasible |
| 256 | 4.5 | 53.1% | 12 | +0.997 | | LP only |
| 256 | 5.5 | 64.9% | 12 | +0.850 | ~19 | verified 0.8483 |
| 256 | 6.5254 (his floor) | 77.0% | 12 | -3.08 | | infeasible |

("levels used": LP-active grid points come in adjacent pairs that interpolate one position.)

Observations
- Inserted levels work: far above the pure band-clearing limit (42%, 30%, 21%) the density
  above T can be made non-negative. Verified 88% (c=64), 78% (c=128), 65% (c=256).
- The levels must reach far above T. At c=64, T=2.5 the margin is -0.52, -0.24, +0.01,
  +0.25, +0.36 for L = 6, 7, 8, 10, 12. The relative weights w_i/rho_C(t_i) fall from O(1)
  near T to 1e-13 .. 1e-25 at the top, but the top levels cannot be dropped: their images
  are amplified by rho_C(t_i)/rho_C(T) when they act near T.
- The required range grows quickly as T -> t1_inf (at c=64: L=8 at 88%, L>16 at 98.4%), so
  his floors need more levels than we ran; nothing found contradicts them. The falling
  share with c in his paper is consistent with a fixed budget of levels, not with a limit
  of the method: at fixed L=12 we already see 78% at c=128 and 65% at c=256.
- Level spacing is 0.7-0.9 in t, close to the spacing of the extremal spectrum; the first
  level sits at T.
- Cost: cond(1 + P K P) = 1/mu ~ 10^(7.6 T); LP needs 500-1100 bits; one (T, L=12) solve
  takes 3-7 minutes on one core.

## 3. What transfers to the spinning construction
- Transfers: the algebra. Atom + its modular image (a Poincare-type sum over the same
  Kloosterman kernel as the vacuum image) is a crossing-invariant seed, band clearing is
  linear, so weights again solve an LP at fixed (a, B) with the existing `construction/`
  kernel. The output has the form "discrete levels + positive continuum" wanted for the
  integer discretisation.
- Does not transfer automatically: (i) levels need a spin and h, hbar >= (c-1)/24, and the
  images couple all spins; (ii) the need for levels far above the gap means many seeds,
  with the J=+-1 rows and Kloosterman zeta values at the accuracy limit of the float64
  code (multiprecision kernel needed); (iii) weights here are real, relative weights at
  the top are tiny, so integrality of the inserted levels is a separate question.
