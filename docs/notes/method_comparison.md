# The three 3D methods on GPUs: cube, harmonics, black box

As of 2026-12-11 (`boxcode-cuda`). The particle FMM on CUDA, after a device pass on
the cube and harmonic methods that gave them what the black box had: the
compressed translations in sibling groups and batched lists by offset. This note
sets the three methods side by side at matched accuracy, in Float32 and Float64,
to inform the choice of what to keep optimizing. The scripts and their logs are in
`bench/method_comparison/` (see "How it was measured" at the end).

## What changed for the cube and harmonic methods

- **Translations** (all three methods): compressed on shared bases and applied as
  the black box's (`BBCompressedM2L`): a parent's eight children against its 208
  sources in one GEMM, the rest by offset in batched GEMMs. `DevicePlan(…;
  compress=false)` keeps the class products. The harmonics' stack has full rank,
  so for them this is the dense operators in the black box's arrangement; the
  Stokes harmonic method's four expansions go as four columns, its coupling
  `Ψ̂ += o·Φ̂` split at the group's parent.
- **The cube's cutoff in Float32** at `8ε` (1e-6) rather than `ε`: at `ε` the
  Stokeslet's group operator (rank ~600 at `p = 8`) exceeded the budget, and the
  lists alone ran 2.6–2.9 times slower.
- **The group budget** an eighth of the device's memory (at least 2 GiB), for
  Float64's larger ranks.
- **The cube's pseudo-inverses** two GEMMs, their scales folded in at the plan.
- **Harmonic S2M** by a workgroup per node in local memory (3.9 → 1.0 ms).
- **Harmonic evaluation:** the Laplace potential at a work-item's four targets in
  one fold; the Stokes velocity's three terms combined per harmonic (27 → 18 ms).

Details in `docs/kifmm.md`, `docs/harmonics.md` and `docs/bbfmm.md`.

## Float32 on an RTX A6000

A million points, 800 a leaf, the tree on the device (uniform points take 5 levels,
the clustered ones 9), the kernels' fast forms (`fast=true`). Each cell is the
matvec's best time and its error, the largest `|u − u_direct|` over 1000 targets
relative to the largest `|u_direct|` (Float64 direct sums). Each method is at the
order that matches the black box's accuracy at `p = 8`. "Before" is the same matvec
before this pass (the black box's own pass came earlier, so it has no "before").

Laplace:

| method | uniform | clustered | before (uniform, clustered) |
|---|---|---|---|
| black box, `p = 8` | 9.4 ms, 4.2e-6 | 18.6 ms, 4.2e-6 | – |
| cube, `p = 8` | 9.9 ms, 3.2e-6 | 21.2 ms, 4.4e-6 | 13.1, 29.3 ms |
| harmonics, `p = 12`, `tol = 1e-6` | 9.7 ms, 2.6e-6 | 18.6 ms, 4.0e-6 | 16.2, 29.0 ms |

The Stokeslet:

| method | uniform | clustered | before (uniform, clustered) |
|---|---|---|---|
| black box, `p = 8` | 35.6 ms, 3.9e-6 | 87.7 ms, 2.8e-6 | – |
| cube, `p = 8` | 36.4 ms, 5.8e-6 | 98.1 ms, 6.2e-6 | 83.5, 178.3 ms |
| harmonics, `p = 12`, `tol = 1e-6` | 37.8 ms, 2.0e-5 | 82.0 ms, 3.5e-5 | 80, 144 ms |
| harmonics, `p = 14` | 48.7 ms, 7.2e-6 | 110.8 ms, 7.4e-6 | – |
| harmonics, `p = 16` | 70.0 ms, 3.7e-6 | 159.4 ms, 4.4e-6 | – |

- **Laplace:** the three methods are within 15% of each other.
- **The Stokeslet:** the black box is fastest at matched accuracy. The cube takes
  2–12% longer with 1.5–2.2 times the error. The harmonics at `p = 12` take about the
  black box's time with 5–12 times its error; at its accuracy (`p = 16`) they take 1.8–2
  times as long, at twice its error (`p = 14`) 1.3–1.4 times. The Stokes harmonic
  method carries four expansions a box against the black box's three, and its order
  must rise to match.
- **The cube's cutoff matters in Float32:** at `3e-6` and `1e-5` of the largest
  singular value instead of `1e-6`, the cube's Stokeslet ran in 33.9 and 31.5 ms
  (uniform, the same points) with errors of 1.2e-5 and 3.2e-5, the trade the black box
  makes with its own `p`.

## Float64 on an H100

An H100 PCIe (80 GB; Float64 at half its Float32 rate), a million points, the
precise kernels, Float64 throughout. 800 and 1600 points a leaf give the same uniform
tree (5 levels); for the clustered points (9 levels) the faster of the two is shown,
800 unless marked. 3200 a leaf (4 and 8 levels) was slower everywhere, by up to 5×
on uniform points, where the near field takes over. Each cell is the matvec's best
time and its error, as above; "build" is the host's operators and the device plan
from an empty cache on the node's 8 cores.

Laplace, uniform points:

| method | | | | | build, by order |
|---|---|---|---|---|---|
| black box | `p = 8`: 21.3 ms, 2.6e-7 | 10: 25.5, 1.6e-8 | 12: 35.6, 4.4e-10 | 14: 44.5, 2.6e-11 | 1.6, 6.0, 15, 42 s (before: 1.6, 28, 101, 316 s) |
| cube | `p = 6`: 24.1 ms, 1.6e-6 | 8: 31.2, 2.7e-8 | 10: 43.8, 6.9e-10 | 12: 71.7, 1.3e-11 | 0.4, 2.4, 7.5, 18 s |
| harmonics | `p = 12`: 25.5 ms, 1.1e-6 | 16: 30.4, 1.2e-7 | 20: 37.7, 8.5e-9 | 24: 59.5, 1.6e-9 | 1.0, 2.7, 6.6, 14 s |

Laplace, clustered points:

| method | | | | |
|---|---|---|---|---|
| black box | `p = 8`: 34.7 ms, 3.0e-7 | 10: 48.3, 7.4e-9 | 12: 92.7, 3.7e-10 (1600) | 14: 139.6, 1.3e-11 (1600) |
| cube | `p = 6`: 36.9 ms, 2.1e-6 | 8: 54.9, 3.1e-8 | 10: 84.0, 3.5e-10 | 12: 124.3, 5.9e-12 (1600) |
| harmonics | `p = 12`: 39.3 ms, 1.3e-6 | 16: 50.1, 1.8e-7 | 20: 69.3, 6.3e-9 | 24: 109.5, 5.0e-9 (1600) |

At matched accuracy:

| error | uniform: black box, cube, harmonics | clustered: black box, cube, harmonics |
|---|---|---|
| about 1e-8 | 25.5, 33, 37.7 ms | 48.3, 64, 69.3 ms |
| about 5e-10 | 35.6, 43.8, – | 92.7, 84.0, – |
| about 2e-11 | 44.5, 71.7, – | 139.6, 124.3, – |

The cube at about 1e-8 is interpolated (log error, linear time) between its `p = 8`
and `p = 10` at the black box's errors at `p = 10`; the other cells are the measured
rows above, whose errors agree within a factor of 2.

- **Uniform points:** the black box is fastest at every accuracy, 1.2–1.6 times
  faster than the cube.
- **Clustered points:** the black box is fastest down to about 1e-8, 1.3 times
  faster than the cube. Below 1e-9 the cube is about 10% faster: between `p = 10` and
  `12` the black box's time doubles (48 → 93 ms). A profile by kernel puts it in the
  GEMMs, 12 ms at `p = 10` and 50 ms at `p = 12` (the cube's take 29 ms at `p = 10`),
  for a rank only 1.5 times larger (275 → 409). The black box projects its `p³`
  coefficients a box onto its bases (1728 at `p = 12`, against the cube's 488
  equivalent points at `p = 10`), which is the likely cause; not investigated
  further. Its evaluation, with the near field, grows from 25.5 to 30.3 ms (the
  cube's, 42 ms).
- **The harmonics** are slowest at every accuracy and stop improving at about 2e-9
  (uniform) and 5e-9 (clustered) by `p = 24`. That floor was not investigated.
- **Build times** were the black box's weak point at high orders: 28, 101 and 316 s
  at `p = 10`, 12 and 14. A new compression, described in the next section, brings
  them to 6.0, 15 and 42 s, against the cube's 7.5 and 18 s at `p = 10` and 12.

The Stokeslet, uniform points:

| method | | | | build, by order |
|---|---|---|---|---|
| black box | `p = 6`: 32.1 ms, 5.3e-5 | 8: 42.9, 1.7e-6 | 10: 83.9, 6.7e-8 | 2.9, 15, 35 s (before: 67 s at `p = 10`) |
| cube | `p = 6`: 50.5 ms, 1.5e-5 | 8: 98.2, 3.6e-7 | 10: 326.7, 9.3e-9 (no groups) | 4.5, 30, 81 s |
| harmonics | `p = 12`: 55.4 ms, 1.8e-5 | 16: 81.6, 2.6e-6 | 20: 123.1, 2.5e-7 | 1.2, 4.0, 8.5 s |

The Stokeslet, clustered points:

| method | | | |
|---|---|---|---|
| black box | `p = 6`: 53.4 ms, 4.7e-5 | 8: 91.0, 2.4e-6 | 10: 149.1, 1.0e-7 (1600) |
| cube | `p = 6`: 87.7 ms, 2.7e-5 | 8: 184.2, 7.1e-7 (1600) | 10: 515.5, 1.5e-8 (1600, no groups) |
| harmonics | `p = 12`: 95.5 ms, 4.4e-5 | 16: 160.0, 5.0e-6 | 20: 232.7, 6.7e-7 (1600) |

At matched accuracy (the cube interpolated as above):

| error | uniform: black box, cube, harmonics | clustered: black box, cube, harmonics |
|---|---|---|
| about 2e-6 | 42.9, 79, 81.6 ms | 91.0, 152, 160.0 (5e-6) ms |
| about 1e-7 | 83.9, 203, – | 149.1, 353, – |

- **The black box is fastest at every accuracy**, 1.7–1.9 times faster than the cube
  and the harmonics at about 2e-6, and about 2.4 times faster than the cube at 1e-7.
- **The cube at `p = 10` lost its sibling groups:** its rank of 1348 makes the group
  operator 24 GB, past the budget of an eighth of the device (10 GB), and the lists
  alone are slow. A larger budget would help it there, though not enough to close
  the gap at `p = 8`, where it has its groups.
- **The harmonics** need `p = 16` for 2e-6 and reach only 2.5e-7 by `p = 20`: at the
  same `p` their Stokes error is 16–30 times their Laplace error (the velocity takes
  the gradients of the harmonic expansions, `x·∇φ`).

### Float64 on an RTX A6000

The A6000, like the Blackwell RTX cards, runs Float64 at 1/32 of its Float32 rate.
Laplace, a million points, 800 a leaf:

| method | uniform | clustered | the H100's (uniform, clustered) |
|---|---|---|---|
| black box, `p = 8` | 600 ms, 2.6e-7 | 966 ms, 3.0e-7 | 21.3, 34.7 ms |
| black box, `p = 10` | 769 ms, 1.6e-8 | 1398 ms, 7.4e-9 | 25.5, 48.3 ms |
| cube, `p = 8` | 985 ms, 2.7e-8 | 1696 ms, 3.1e-8 | 31.2, 54.9 ms |
| cube, `p = 10` | 1615 ms, 6.9e-10 | 2935 ms, 3.5e-10 | 43.8, 84.0 ms |
| harmonics, `p = 16` | 803 ms, 1.2e-7 | 1389 ms, 1.8e-7 | 30.4, 50.1 ms |
| harmonics, `p = 20` | 1261 ms, 8.5e-9 | 2281 ms, 6.3e-9 | 37.7, 69.3 ms |

Float64 on the A6000 is 26–37 times slower than on the H100, and 45–100 times slower
than the same methods and orders in Float32 on the A6000. The black box leads by a
little more here: at about 1e-8 it is 1.4–1.5 times faster than the cube (1.3 on the
H100), consistent with fewer Float64 operations, which set the time on this card.
High accuracy on a workstation card is a matter for the CPU or a data-center GPU.

## The black box's build at high orders

The black box's operators at a width are its far offsets' translations compressed
on shared bases (`_bb_compress`, `docs/bbfmm.md`). At a cutoff of `1e-8` and above the
bases come from two Gram matrices. Below, which is `p ≥ 10` for Laplace in Float64,
they came from a QR of the stacked translations, 9–10 times slower. That made the
build the black box's weak point: on the H100's 8 cores 28, 101 and 316 s at `p = 10`,
12 and 14, against 7.5 and 18 s for the cube at `p = 10` and 12.

The QR route is now replaced, for the black box, by a deflated Gram:
- **Deflation:** the first Gram's eigenvectors above `1e-6` of the largest singular
  value, where they are accurate, deflate the stack. The Gram of what is left, formed
  offset by offset, is a millionth squared smaller and so is its rounding: it
  resolves singular values to about `1e-14` of the largest.
- **Sectors:** the reflections `x_k → −x_k` act on the Chebyshev coefficients by signs,
  and a covariant kernel's Grams commute with them. Both Grams split into the 8 blocks
  of the coefficients' parities, so each offset's projection and Gram, and its
  compressed operator, cost an eighth.

The compression alone, 3D Laplace at the default cutoffs, on 18 cores of an Intel
Xeon 6960P (`bb_compress.jl`, `logs/compress_183.log`):

| `p` | cutoff | QR | deflated | deflated by sectors | rank, error (all routes) |
|---|---|---|---|---|---|
| 10 | 3.7e-9 | 24.2 s | 5.4 s | 2.9 s | 275, 2.5e-9 |
| 12 | 9.4e-11 | 66.5 s | 12.3 s | 6.6 s | 409, 5.1e-11 |
| 14 | 7.4e-12 | not run (about 300 s) | 42.5 s | 19.8 s | 511, 2.9e-12 |

End to end on the H100 (the operators and the device plan from an empty cache, 8
cores), with the matvecs' times and errors unchanged:

| | before | now |
|---|---|---|
| Laplace, `p = 10` | 28.1 s | 6.0 s |
| Laplace, `p = 12` | 101.3 s | 15.0 s |
| Laplace, `p = 14` | 316.3 s | 41.6 s |
| the Stokeslet, `p = 10` (cutoff 2.2e-8, the Gram route) | 66.8 s | 34.7 s |

The Stokeslet's cutoff keeps it on the Gram route. Its gain comes from the Gram's
scatter on threads and the sectors in the eigensolves and compressed operators.

The deflated route is the black box's only. The first Gram's eigenvectors near
`1e-6` are inaccurate, and the second Gram makes up for them with vectors of its own.
For the black box that is none to two beyond the QR route's rank. For the cube
method's nearly full-rank operators it is 28 at `p = 12` (651 of 728, against 623),
and the cube's FMM error rose tenfold, so the cube and harmonic methods keep the QR
route. Further gains would come from the classes in the second Gram, as the first one
has them: that needs the deflating basis to be exactly invariant under the symmetry
group, which a computed one is not.

## Stresslets and pressure in the black box

Both are implemented (2026-12-14), but not as this section first proposed. The black
box interpolates the Stokeslet extended by the source's column and the pressure's row
(`docs/bbfmm.md`, "Stresslets and pressure"). Compressed as one kernel, the extended
translations' ranks grow 18% for both extensions, not the 4/3 per side feared below.
A matvec costs up to 1.1 times the plain one on the A6000 and 1.3–1.5 times on 16
host cores. The analysis that led there:

The black box takes a singularity that is a differential operator in the source
applied to the kernel: its moments are that operator applied to the Chebyshev
basis (`_row_add`; the rotlet is `½ ε_jkl ω_j ∂_{s_k} G_il`, the doublet `½ ∇²_s G·g`).
With the package's conventions (`d = t − s`, `c = 1/8π`; checked against
`source_field` and `target_field` to 4e-16, `bench/method_comparison/stresslet_id.jl`):

- **The stresslet** is a symmetric source derivative of the Stokeslet plus a point
  source of potential flow:
  `u_i = −(ν_k f_l + f_k ν_l) ∂_{s_k} G_il + 2c (f·ν) ∂_{t_i}(1/r)`.
  The first term fits as it stands. The second does not: every derivative of the
  Stokeslet has zero flux through a sphere around the source, and a point source
  has flux. It needs a scalar Laplace expansion beside the Stokeslet's three, charged
  with `2c (f·ν)` and evaluated as its gradient.
- **The pressure** of a stokeslet is a Laplace dipole field, `p = 2c f·∇_s(1/r)`;
  of a stresslet a Laplace quadrupole field, `p = −4c ν_k f_l ∂_{s_k} ∂_{s_l}(1/r)`;
  doublets and rotlets have none. It needs its own scalar Laplace expansion,
  evaluated as its value (the velocity's expansion does not determine it without
  second derivatives, which the black box gives poorly, as the doublet's 0.11 M2L
  error at `p = 6` shows).

So a Stokes black box with stresslets and pressure could carry up to two Laplace
expansions beside the Stokeslet's, decoupled from it in the translations, each
adding about a quarter to the far field (a Laplace black box costs a quarter of a
Stokeslet one at the same order on the A6000). The alternative, taken, is a kernel
of four components: velocity and pressure out, stokeslet and source in. It runs in
the existing code path, and needs no derivative of an interpolant at evaluation. The
source's velocity and the stokeslet's pressure are the same vector, `2c·d/r^D`.
Scaled by the box width, its blocks scale alike. The pressure is a value of the
fourth component, not a Laplace dipole's gradient. Doublets, through the source's
column as `−½ (g·∇_s)` of a point source, lose the spurious pressure that ½∇²
leaves.

## How it was measured

The scripts and their logs are in `bench/method_comparison/`; run them from the
package root.

- **Float32** (`matvec_profile.jl`, `--project=bench/cuda`): per kernel, method and
  distribution, a million points from `bench/common.jl`'s generators (seed 1), 800 a
  leaf, the tree on the device, the kernels' fast forms. A compile run on a subset
  first, then the plan, then the matvec's best of 10. The error is against Float64
  direct sums at every 997th point. `profile=true` adds a CUDA profile by kernel.
  Log: `logs/a6000_f32.log`.
- **Float64** (`hiacc.jl`, `--project=bench/cuda`): the same points and densities in
  Float64, the precise kernels. Per method a compile run on 20,000 points, then per
  leaf size the plan from an empty `OperatorCache` (timed as the build, the first
  leaf size only), the plan again from the warm cache, the matvec's best of 5, and
  the error at 1000 evenly spaced targets against threaded Float64 direct sums.
  `profile=true` adds a CUDA profile by kernel. Logs: `logs/h100_laplace.log`,
  `logs/h100_stokes.log`, `logs/a6000_f64_laplace.log`, `logs/h100_profile.log`; the
  builds with the new compression `logs/h100_build_new.log` (its cube rows are from
  the deflated route, before it was kept to the black box) and
  `logs/h100_cube_qr.log` (the cube after).
- **The black box's compression** (`bb_compress.jl`, `--project=.`): the dense
  translations of the class representatives built as `level_operators` builds them,
  then the routes compared on time, ranks and the compressed operators' error, the
  largest `|M2L_f − U·Uᵀ·M2L_f·V·Vᵀ|` over the 316 far offsets relative to the
  largest entry. Log: `logs/compress_183.log`, 18 cores of an Intel Xeon 6960P.
- **The stresslet's decomposition** (`stresslet_id.jl`, `--project=.`): the
  identities of the last section at one source and target, against the package's
  fields, by ForwardDiff.
