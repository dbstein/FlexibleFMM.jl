# The planner's error model for the Stokeslet

`plan_boxcode` (src/volume/plan.jl) predicts the error of a box code off the nodes,
over `S = ĝ₆·m`, as `κ·η + (far(p) + ρ)·max|u|/S`. These scripts measured the
tables of `Stokeslet3D` (`_PLAN_KAPPA_STOKES`, `_PLAN_FAR_STOKES`,
`_PLAN_RHO32_STOKES`) as the head of plan.jl describes Laplace's, on 2026-12-10.

    julia --project=. -t auto bench/volume/error_model/kappa.jl [orders=6:12] [problems=…] [max_boxes=50000] [log=path]
    julia --project=. -t auto bench/volume/error_model/far.jl [ps=4:2:12] [pref=14] [q=6] [tols=1e-3,1e-5] [log=path]
    julia --project=bench/cuda -t auto bench/volume/error_model/rho32.jl [device=cuda] [orders=6:12] [ps=4,6,8] [tols=1e-3] [log=path]

- `problems.jl`: the problems as Stokes flows. For the Laplace problem's `u = ψ` and
  `g = -Δψ`, the flow `u = ∇ψ × e` is divergence free with `-Δu = ∇g × e`, so it is
  the Stokeslet potential of `f = ∇g × e + ∇p` for a decaying pressure `p`, here a
  Gaussian. The calibration problems are Laplace's (multi, packet, off, aniso); flow
  is the bench's, many its 60 Gaussians.
- `kappa.jl`: the tree's error alone. The exact `u` at the nodes, projected on the
  basis, interpolated at `q³` first-kind Chebyshev and 64 random points per leaf,
  against the exact `u`, over `S·η`. Every refinement tolerance `10^(-k/2)`,
  `k = 4 … 16`, each distinct tree once, until the refinement would examine more than
  `max_boxes` boxes.
- `far.jl`: the box code at `p` against `p = 14` on the same tree, order and
  densities, at the nodes, over `max|u|`.
- `rho32.jl`: the device box code in Float32 against the host's in Float64 on the same
  tree, off the nodes, over `max|u|`, per order and `p`.

Errors are Euclidean norms of the three components, over the largest norm of `u`.

The logs are in `logs/`: `kappa_stokes.log`, `far_stokes.log` and
`rho32_stokes_cuda.log` (an RTX A6000). Each ends with its table.

## Results (2026-12-10)

**κ** (`kappa_stokes.log`, 35 to 52 trees per basis, 1310 in all): the largest
over the trees is 0.09 to 0.21 in the tensor basis and with degree `q + 2` or
`q + 3`, 0.9 to 2.1 times Laplace's at the same order. Degree `q + 1` is worse:
up to 0.83 at order 7 and 0.51 at order 8, both from the wave packet refined to
`1e-7` and `1e-8`; its 90% quantiles are 0.15 to 0.24.

**far(p)** (`far_stokes.log`, the largest over four problems at `tol = 1e-3`
and `1e-5`):

| p | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|
| far(p) | 2.16e-3 | 5.37e-5 | 8.61e-7 | 3.16e-8 | 1.23e-9 |
| `10^(0.5 - 0.815p)` | 1.74e-3 | 4.07e-5 | 9.55e-7 | 2.24e-8 | 5.25e-10 |

The method's envelope for `Stokeslet3D` (`method_tolerance`) is below the
measured far field at four of the five `p`, by up to 2.3 times at `p = 12`.
Laplace's envelope bounds its measurements, so the planner extends Laplace's
far field beyond `p = 12` by the envelope. The Stokeslet's far field ends at
`p = 12`, the last measured value.

**ρ** (`rho32_stokes_cuda.log`, an RTX A6000, the trees of `tol = 1e-3` with up
to 20000 leaves, the tensor basis and degree `q + 2`): the largest over the
problems, made nondecreasing in `q` and `p`:

| p | q = 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|
| 4 | 2.02e-6 | 2.47e-6 | 3.42e-6 | 3.88e-6 | 4.83e-6 | 7.53e-6 | 7.53e-6 |
| 6 | 6.24e-6 | 6.68e-6 | 6.68e-6 | 6.68e-6 | 6.68e-6 | 7.53e-6 | 7.53e-6 |
| 8 | 3.65e-5 | 3.65e-5 | 3.65e-5 | 3.65e-5 | 3.65e-5 | 3.65e-5 | 3.65e-5 |

At `p = 8` the largest is the anisotropic Gaussian's flow; the measured values
fall with the order (1.8e-5 at 12), the trees of `tol = 1e-3` being shallower
there. The table keeps the largest for the deeper trees of smaller tolerances.
At `p = 8` the parent-pair translations are off (their operators, 607 MB in
Float32, are above the 512 MB cap); with them on, the rounding was three times
larger in a test on `off`.

So in Float32, `p = 8` lowers the floor `far(p) + ρ` only from 6e-5 (`p = 6`) to
3.7e-5 of `max|u|`.
