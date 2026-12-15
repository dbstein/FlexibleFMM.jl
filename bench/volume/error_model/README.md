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

## The black box (2026-12-14)

`BlackBox` in the box code (its translations compressed: the singular values above
a cutoff `c` times the largest, no finer than its own, a hundredth of its
interpolation error) has a far field of two parts: its interpolation's at `p`, and
its compression's at `c`. The planner's tables (`_PLAN_FAR_BB`,
`_PLAN_FAR_BB_STOKES`, `_PLAN_COMP_BB`, `_PLAN_RHO32_BB`, …) were measured so:

    julia --project=. -t auto bench/volume/error_model/far_bb.jl kernel=laplace|stokes [ps=3:12] [pc=10] [cuts=…] [log=path]
    julia --project=bench/cuda -t auto bench/volume/error_model/rho32.jl kernel=laplace|stokes method=bb btol=1e-6 [orders=…] [ps=…] [log=path]

- `far_bb.jl`: (A) the box code at `p` at its own cutoff against the cube at
  `p = 14`, on the same trees, order 6 and densities, at the nodes, over `max|u|`;
  (B) at `p = 10` (Laplace; the Stokeslet's 8, and 12 at 1e-5 to 1e-7) the box
  code's tolerances 1e-3 to 1e-7 (cutoffs 3e-4 to 3e-8), the error over the cutoff.
  The Stokeslet's `p = 11` and 12 were measured on 2026-12-15 (`ps=11:12 pc=12
  cuts=1e-5,1e-6,1e-7`, appended to its log).
- `rho32.jl method=bb`: the device box code in Float32 against the host's in
  Float64 with the same operators (the same `p` and cutoff), off the nodes.

**far(p)** (`far_bb_laplace.log`, `far_bb_stokes.log`; the largest over the four
problems at `tol = 1e-3` and `1e-5`), against the cube's:

| p | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| Laplace, black box | 8.08e-4 | 1.37e-4 | 1.83e-5 | 4.41e-6 | 5.0e-7 | 1.43e-7 | 2.12e-8 | 7.15e-9 | 7.98e-10 |
| Laplace, cube | 3.72e-4 | | 4.34e-6 | | 8.25e-8 | | 1.49e-9 | | 3.14e-11 |
| Stokeslet, black box | 2.31e-3 | 5.41e-4 | 9.31e-5 | 1.57e-5 | 7.39e-6 | 7.46e-7 | 3.82e-7 | 5.74e-8 | 1.54e-8 |
| Stokeslet, cube | 2.16e-3 | | 5.37e-5 | | 8.61e-7 | | 3.16e-8 | | 1.23e-9 |

The black box needs about two more `p` than the cube for the same far field
(Laplace), and the Stokeslet's is eight to twelve times the cube's at `p = 8`, 10
and 12: at 8 and 10 an even `p` gains little over the odd one below, at 12 a factor
of 3.7. Its worst problem at every `p` from 8 up is the anisotropic one.

**The compression** (B): the error over the cutoff is at most 1.7 for Laplace
(1.35 to 1.7 at cutoffs 3e-4 to 3e-7; 2.0 at 3e-8, where its interpolation's
2.1e-8 adds) and 2.26 for the Stokeslet: 1.23 and 1.33 at `p = 8` (at 3e-4 and
3e-5; below, its interpolation's 7.4e-6 dominates), and at `p = 12` 1.66, 1.95 and
2.26 at 3e-6, 3e-7 and 3e-8, all on the anisotropic problem (the others' at most
1.0; its interpolation's 1.5e-8 is part of the last). The planner takes 2.0 and 2.3
(1.5 before 2026-12-15, from `p = 8` alone).

**Float32's rounding ρ** (`rho32_bb_laplace_cuda.log`, `rho32_bb_stokes_cuda.log`,
`rho32_laplace_cuda.log`; RTX A6000, `btol=1e-6`, the largest over the five problems,
tensor and total-degree bases, over `max|u|`):

| order | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|
| Laplace, black box, `p` 4 / 6 / 8 | 2.3 / 1.3 / 2.2e-6 | 2.1 / 2.0 / 2.0e-6 | 3.0 / 2.3 / 2.5e-6 | 2.6 / 2.3 / 2.1e-6 | 3.1 / 3.1 / 3.1e-6 | 4.5 / 4.6 / 4.5e-6 | 3.7 / 3.7 / 4.1e-6 |
| Laplace, cube, `p` 4 | 1.4e-6 | 2.1e-6 | 2.3e-6 | 2.3e-6 | 3.1e-6 | 4.6e-6 | 3.7e-6 |
| Stokeslet, black box, `p` 4 / 6 / 8 | 3.4 / 3.9 / 2.6e-6 | | 3.7 / 3.4 / 3.4e-6 | | 4.9 / 5.2 / 5.3e-6 | | 6.8 / 6.7 / 6.7e-6 |

The black box's rounding does not grow with `p`, where the cube's Stokeslet's does
(3.65e-5 at `p = 8`, above). So in Float32 the planner's floor for the Stokeslet's
flows is about 1.2e-5 of `S` with the black box, against 3e-5 with the cube. `_PLAN_RHO32_BB` takes these, odd `p` and orders the
value at the even one above; the cube's `_PLAN_RHO32` at orders 11 and 12 rose to
4.58e-6 with these runs.

These runs and the cube's are after a fix of 2026-12-14: on CUDA the near field had
concatenated its 27 slots into one product (commit 9248323), which in Float32 raised
its rounding in the tensor basis from 7e-7 to 1e-5 of `max|u|` at order 8 (earlier
checks had taken random densities, whose sums cancel less). The concatenation is now
kept for Float64 (`_near_concatenated`).
