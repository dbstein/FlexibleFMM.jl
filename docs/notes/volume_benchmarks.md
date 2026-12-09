# The box code against PVFMM and volumential, measured

Measured 2026-12-03 on an Apple M3 Max (12 performance cores, macOS 26.7), all
three codes on the same machine, Float64. It is the measured companion of
`volume_codes_report.md`, which read the two codes' sources. PVFMM is
`dmalhotra/pvfmm` at `610ce2c`, built Release with `g++-15 -march=native`.
volumential is `xywei/volumential` at `e4cf98c`, on PoCL 7.1's CPU device.

The scripts and logs are in `bench/volume/compare/`, with how to build the other two
codes (`README.md`):

- `vol_bench.cpp`: a PVFMM driver for these problems, built as an example of PVFMM;
- `ours.jl`, `ours2d.jl`, `stages.jl`: our runs;
- `vol2d.py`: volumential's own benchmark;
- the sweep scripts, and `logs/`.

## Summary

- **The papers' hardware.** On the papers' own problem, PVFMM reproduces its
  published errors here. It runs 3.5 to 7 times faster than its 2016 single core
  (TOMS Algorithm 967). Node against node, 12 threads here against a 16-core
  Stampede node (CiCP 2015), it runs 1 to 2 times faster: the trees are a few
  hundred leaves, too few to occupy the threads.
- **PVFMM against ours, at its tuned parameters and our best parameters.** At
  equal error, PVFMM is 0.8 to 2.7 times as fast on the papers' Gaussian, 1.4 to
  2.2 times on our two-Gaussian density, and 0 to 1.9 times on our Stokes flow.
  At `1e-3` in Stokes we are faster.
- **PVFMM against ours, from the tolerance alone.** With our tolerance-to-order
  rule PVFMM is 3 to 6 times faster on the papers' Gaussian. The rule chooses
  orders that are too low and trees 4 to 20 times too fine there.
- **Why PVFMM does less arithmetic.** It keeps both the density and the potential
  of a leaf as Chebyshev coefficients of total degree `≤ q`, so a near table is
  `|S| × |S|` with `|S| = (q+1)(q+2)(q+3)/6`. Ours is `q³ × q³`. The near field is
  60 to 65% of our 3D application and runs near the machine's arithmetic rate.
- **volumential against ours.** On its own 2D benchmark volumential takes 0.55 to
  1.1 s per solve, almost independent of size (1k to 262k nodes). We take 0.4 to
  34 ms, 300 to 1000 times less at equal error. Its time is fixed overhead, not
  arithmetic. At equal nodes on equal trees, however, its Gauss–Legendre leaves
  are 3 to 20 times more accurate than our Chebyshev ones. With Gauss–Legendre
  leaves, now our default, we reproduce its errors.
- **Metal.** The device takes the host's calibration: in 3D the order rules rank
  alike on both within 10%, and in 2D none beats the host's rule on the device by
  more than 13%. Single precision stops it at a few `1e-6` of `scale` with
  `Laplace3D` and at `1e-5` with `Stokeslet3D`.
- **The ghosts**, replaced by tables of a source of twice the target's width: 3D
  applications 6 to 36% faster on the host and up to 27% on Metal, 2D ones within
  a few per cent either way, 3D table builds 2.3 to 2.8 times longer. See "The
  coarse tables in place of the ghosts".
- **BLAS.** Accelerate's DGEMM makes our 3D application 1.7 to 2.5 times faster
  than Julia's OpenBLAS. PVFMM with Homebrew's OpenBLAS collapses beyond 8
  threads, so its rows here use Accelerate, which is what its CMake picks on a
  Mac. AppleAccelerate.jl must not be loaded with the cube method: it takes
  AbstractFFTs' transforms, and vDSP refuses 3D arrays. Forwarding the BLAS with
  `BLAS.lbt_forward` alone works (`ours.jl`).

## What the papers report

See `volume_codes_report.md` for the codes themselves. Here only their numbers:
Malhotra & Biros, CiCP 18(3) 2015, Tables 7–9; ACM TOMS 43(2) 2016 (Algorithm
967), Tables IV–XII; SC14 (Malhotra, Gholami, Biros), Table 3.

Their test is `u = exp(-160|x|²)` on `[-0.5, 0.5]³`, free space, error relative
L∞ against `u`. Two units to watch in PVFMM's tables:

- `q` is the total degree, and `N` counts coefficients, `(q+1)(q+2)(q+3)/6` per
  leaf, not grid points.
- `ε_tree` is relative to `max|f|`, which is 960 here. Today's code takes an
  absolute tolerance, so the papers' `1.7e-5` is `1.6e-2` now. With that scaling
  the papers' trees come back exactly: 176 leaves.

volumential has no published timing of its volume FMM: not in Wei's thesis
(HKUST 2018), not in the Cahn–Hilliard paper (JCP 2020). Its documentation's
benchmarks are 2D Laplace at 1k to 16k nodes, 0.49 to 0.73 s per warm solve on 4
Zen 5 threads, and 3D table builds alone.

## PVFMM: the papers' rows, here

TOMS Table IV, its tuned `(m, q, ε_tree)`. Paper: one 2.7 GHz Sandy Bridge core.
Here: one M3 Max core, Accelerate.

| `m`, `q` | leaves | error, paper | error, here | `T_FMM`, paper | here | ratio |
|---|---|---|---|---|---|---|
| 2, 4 | 176 | 2.2e-2 | 2.1e-2 | 0.003 s | 0.0008 s | 3.8 |
| 4, 6 | 176 | 6.4e-4 | 5.2e-4 | 0.015 s | 0.0043 s | 3.5 |
| 6, 9 | 176 | 2.2e-5 | 1.7e-5 | 0.060 s | 0.0145 s | 4.1 |
| 8, 12 | 176 | 5.4e-7 | 2.8e-7 | 0.207 s | 0.037 s | 5.6 |
| 10, 14 | 176 | 6.2e-8 | 3.6e-8 | 0.438 s | 0.063 s | 7.0 |

The ratio grows with the order, where the GEMMs are larger and Accelerate's
coprocessor counts. On 12 threads the same rows take 0.005 to 0.024 s: slower
than one core for the two smallest (6k and 15k unknowns), 1.9 to 2.6 times faster
for the others.

CiCP Table 7 gives one Stampede node, 16 threads, `T_FMM`. At its `(m, q)` and a
comparable leaf count: `(4, 8)` 0.01 s there against 0.005 s here; `(6, 10)` 0.02
against 0.020; `(10, 13)` 0.12 against 0.092; `(14, 15)` 0.42 against 0.26 to
0.37; `(18, 17)` 1.57 against 1.22 (at 1.6e-14). So **a 2014 node and this
machine are within a factor of 2 for PVFMM at these sizes**, and that is the
adjustment for the papers' hardware.

## PVFMM against ours, same machine

Both on Accelerate and 12 threads. Error is the maximum over each leaf's nodes
(PVFMM: its `(q+1)³` Chebyshev points), relative to `max|u|`. Time is one
application (PVFMM: `RunFMM`), the best of several. The best point of each code
in each error band is taken over a grid of parameters:

- **PVFMM:** the papers' `(m, q)` pairs, each across `ε_tree`.
- **Ours:** order 8 to 16, the method's `p` and the tree's `tol` set
  independently (`tol:order:p` in `ours.jl`), besides the defaults from `tol`.

**The papers' Gaussian.**

| error | PVFMM (`q`, `m`, leaves) | ours (order, `p`, leaves) | ours, from `tol` alone |
|---|---|---|---|
| 2e-4 | 0.0051 s (8, 4, 176) | 0.0052 s (10, 4, 64) | 0.014 s |
| 1e-5 to 2e-5 | 0.0075 s (9, 6, 176) | 0.0134 s (12, 6, 64) | |
| 2e-6 | 0.0094 s (12, 8, 120) | 0.025 s (10, 6, 120) | 0.059 s |
| 3e-8 | 0.024 s (14, 10, 176) | 0.065 s (12, 8, 120) | 0.14 s |
| 1e-10 | 0.22 s (15, 14, 848; 6e-11) | 0.17 s (14, 12, 120; 1.6e-10) | |
| 2e-11 to 3e-11 | 0.26 s (15, 14, 960) | 0.43 s (16, 12, 120) | 1.5 s |

**Our two Gaussians** (`two3`: widths 0.06 and 0.03), Laplace:

| error | PVFMM | ours | PVFMM faster by |
|---|---|---|---|
| 2e-4 | 0.019 s | 0.027 s (from `tol`) | 1.4 |
| 1e-5 | 0.033 s | 0.052 s | 1.6 |
| 2.5e-6 | 0.049 s | 0.090 s | 1.8 |
| 1.5e-7 | 0.087 s | 0.193 s | 2.2 |

**Our Stokes flow** (`flow3`):

| error | PVFMM | ours | PVFMM faster by |
|---|---|---|---|
| 1e-3 | 0.175 s (3.1e-3) | 0.137 s (9.8e-4, from `tol`) | 0.8 |
| 1e-4 | 0.19 s (1.45e-4) | 0.29 s (8.8e-5) | about even |
| 4e-6 | 0.49 s | 0.76 s | 1.5 |
| 7e-7 | 0.78 s | 1.48 s | 1.9 |

**Builds.** PVFMM's cold precomputation takes 1 to 106 s for Laplace (`q` 6 to
17) and 17 to 250 s for Stokes (`q` 8 to 14). It is written to disk
(`Precomp_<kernel>_q<q>_m<m>.data`), and a warm run reads it in 0.05 to 1.2 s;
tree and setup add 0.1 to 0.5 s. Our build recomputes the tables on every run:
0.1 to 14 s for Laplace at orders 8 to 16, and 3 to 64 s for Stokes at orders 8
to 14.

## Sixty Gaussians: CPU and Metal

A harder test of the leaf basis and of the tree: 60 Gaussians, Laplace,
`u = Σ a·exp(-|x - c|²/σ²)` with centres in `[0.3, 0.7]³`, `σ` log-uniform in
`[0.005, 0.04]` and `a` normal (`many3.jl`, seed 1; `max|u|` 2.65). Same
conditions as above. The grids are PVFMM's `(q, m)` from (8, 6) to (14, 10), with
`ε_tree` from 10³ down to 10⁻¹ (absolute in `f`, whose largest values are near 10⁵),
and ours at orders 6 to 14 and `p` 4 to 10.

| error | PVFMM (`q`, `m`, `ε_tree`) | ours (`tol:order:p`) | ours / PVFMM |
|---|---|---|---|
| 3e-4 | 0.25 s (10, 6, 3e1) | 0.39 s (1e-2:6:4) | 1.6 |
| 4e-5 | 0.34 s (10, 6, 1e1) | 1.10 s (1e-2:10:6) | 3.2 |
| 1.1e-5 to 1.5e-5 | 0.53 s (10, 6, 1e0) | 1.53 s (1e-3:8:6) | 2.9 |
| 4e-6 to 5e-6 | 0.82 s (12, 8, 1e0) | 1.58 s (1e-3:10:6) | 1.9 |
| 1e-6 to 1.5e-6 | 1.35 s (12, 8, 1e-1) | 2.9 s (1e-4:8:8) | 2.1 |
| 2e-7 to 6e-7 | 1.57 s (14, 10, 1e-1) | 2.73 s (1e-4:9:8) | 1.7 |
| 6e-8 | none on the grid | 6.5 s (1e-5:10:10) | |

At 1e-5 the two carry about the same unknowns (PVFMM 19,587 leaves × 286
coefficients, 5.6M; ours 11,838 × 512 nodes, 6.1M), so the factor is the near
field's cost per pair, `286²` against `512²`. Orders 12 and 14 do not pay: fewer
leaves, but `q⁶` per pair. `p = 4` caps us near 3e-4; below it `p = 6` suffices and
the leaves set the error. Order 9 lands between 8 and 10 (7.3e-6 in 1.52 s at
`tol = 1e-3`), so the choice of order is not the gap. Our builds took 0.4 to 7 s,
the tables computed cold on every run; PVFMM's setup was 0.1 to 0.4 s with its
operators read from disk.

**Metal**, Float32 (`ours_metal.jl`), against the host in Float32 on Accelerate
and against PVFMM's CPU times in Float64 at the same error:

| error | Metal | host, Float32 | PVFMM |
|---|---|---|---|
| 3e-4 | 0.048 s (1e-2:6:4) | 0.25 s | 0.25 s |
| 1.2e-4 | 0.10 s (1e-2:8:6) | 0.49 s | 0.41 s |
| 4.5e-5 | 0.13 s (1e-2:10:6) | 0.52 s | 0.34 s |
| 1e-5 | 0.33 s (1e-4:8:6; host 4.8e-6) | 1.17 s | 0.53 s |
| 6e-6 | 0.64 s (1e-4:6:6) | 2.0 s | about 0.7 s |

The device is 4 to 5 times faster than PVFMM down to 1e-4 and 1.5 times near 1e-5,
where single precision ends it: at order 10, `tol = 1e-3`, the device's error is
2.1e-5 and the host's 5.5e-6. The device's excess was Metal's GEMM, since fixed
(`docs/boxcode.md`, the device's near field); these rows were not remeasured. PVFMM was not built in single precision.
`1e-3:8:6` took longer on the device than `1e-4:8:6` with 35% fewer leaves: the
machine, not the code. On the same commit two later runs give 0.137 and 0.132 s
for its 11,838 leaves and 0.205 and 0.202 s for the 18,152 of `1e-4:8:6`, 11 µs a
leaf in both (`bench/volume/compare/calibration/metal/logs/anomaly.log`). The
device's column above is high by 16 to 62% where rerun.

## Where our time goes, and why PVFMM's is less

One application on the papers' Gaussian, 120 leaves and 448 ghosts:

| order, `p` | apply | densities | upward | downward | L2T | near |
|---|---|---|---|---|---|---|
| 10, 6 | 0.029 s | 0.002 | 0.002 | 0.005 | 0.0003 | 0.017 |
| 12, 8 | 0.069 s | 0.008 | 0.007 | 0.009 | 0.0014 | 0.045 |
| 12, 10 | 0.088 s | 0.008 | 0.011 | 0.021 | 0.0022 | 0.045 |

At order 10 the near field is about 3,200 pairs of `10⁶` multiply-adds,
6.5 GFlop in 0.017 s, which is about 380 GFlop/s. We are doing more arithmetic,
not doing it slowly. Per pair, PVFMM at the same error does:

- `455²` at `q = 12` against our `1000²` at order 10: 4.8 times less;
- `680²` at `q = 14` against `1728²` at order 12: 6.5 times less.

This is what `volume_codes_report.md` §1 predicted with its two-sided tables:
0.24 to 0.32 of the tensor tables' work per unit volume in 3D, at equal accuracy
and counting the extra leaves. Total degree was decided against there for its
unknowns and its 5.4 times the leaves, before the 3D near field was known to
dominate.

Three things make the measured gap smaller than the per-pair ratio:

- **The far field sets the error.** In both codes the errors compared here are
  set by the far field (`m`, `p`): PVFMM's error is flat across `ε_tree` at fixed
  `m`. A leaf only has to clear that bar, and our orders step by 2 in these
  grids: order 9 (729 nodes) was not run.
- **The test density favours total degree.** A centred Gaussian factorises, so
  its coefficients are ordered by `i+j+k`, the best case for total degree. On our
  two problems the gap is 1.4 to 2.2.
- **Our ghosts cost a little.** Their densities are 12% of an application at
  order 12; PVFMM pays instead with coarse–fine tables. (Measured whole later, the
  ghosts were 9 to 32% of a 3D application, and coarse tables replaced them: "The
  coarse tables in place of the ghosts".)

## The total-degree leaf basis, an option

Item 2 below. `BoxCode(…; degree = n)` keeps the Chebyshev coefficients
`k ∈ [0, q−1]^D` with `Σk ≤ n`, at both ends: densities and potentials are
coefficient vectors, and the near tables are `A·T·V`. The default,
`degree = nothing`, is the tensor basis. The host only: the device refuses a degree.
Measurements are in `bench/volume/compare/total_degree`.

On a fixed tree it does what was predicted: the near field is 2 to 4 times cheaper.
It also costs 10 to 30 times in error. So a degree refines on what it keeps: the
tail is the coefficients outside S plus S's last two shells, and the children's
values are compared with the parent's projection onto S. The finer tree that wins
the error back grows the downward pass.

Against the tensor basis at about equal error, on the same code: the near field's
loops on threads (`4ccec0b`), best of 3, Accelerate, 12 threads, a machine loaded
to about 9 by other work.

| problem | error | tensor | total degree |
|---|---|---|---|
| sixty Gaussians | 3–5e-4 | **0.207 s** (q6 p4) | 0.39–0.43 s (q8 n10, q10 n12) |
| sixty Gaussians | 1.16e-5 | **0.730 s** (q8 p6) | 0.752 s (q8 p6 n10) |
| sixty Gaussians | 5–6e-6 | **1.14 s** (q10 p6) | 1.28 s (q8 p8 n11) |
| `two3` | 1.4–2.3e-6 | **0.055 s** (q8 p6) | 0.128 s (q10 p10 n13) |
| papers' Gaussian | 1.6–2e-6 | 0.022 s (q10 p6) | **0.0152 s** (q10 p8 n12) |

Total degree is ahead only on the single centred Gaussian, by 1.45 times (PVFMM:
0.0094 s). A first version, with the near field's loops on one thread, came out the
same way. With the loops on threads its near field is small: 0.21 s against the
tensor basis's 0.39 s at 1.2e-5. What it loses is in the downward pass, on a tree
of 17.0k leaves against 11.8k, at the same cost per leaf.

**So the tensor basis stays the default.** Total degree stays as an option, to
compare leaf representations (Gauss–Legendre nodes, item 4) with and without
truncation. Both bases are now in the same position against PVFMM, whose tree at
1.5e-5 is 19.6k leaves of degree 10 (286 coefficients) in 0.53 s: the downward pass
is what remains (ours 0.29 s on 11.8k leaves and 21.8k ghosts, PVFMM's V list 0.29
s).

## Gauss–Legendre leaf nodes, the default

Item 4 below. `BoxCode(…; nodes = :legendre)`, the default, puts a leaf's nodes at
the Gauss–Legendre points; `nodes = :chebyshev` keeps the first-kind Chebyshev
points of everything above. The coefficients, the tables' construction and the
refinement rule are the same (`boxcode.md`, The nodes), so the work on a given tree
is the same and only the tree and the error can move. Measurements are in
`bench/volume/compare/leaf_nodes`, each case run on both node families in turn,
Accelerate, 12 threads, a machine loaded to about 9 by other work.

On the same tolerance the trees are within a few percent (either way) and the error
is lower with Gauss–Legendre nodes in nearly every case, the truncated bases
included:

| problem | case | leaves, Chebyshev → GL | error, Chebyshev | error, GL |
|---|---|---|---|---|
| sixty Gaussians | q8 p6, `1e-3` | 11,838 → 11,873 | 1.16e-5 | 7.67e-6 |
| sixty Gaussians | q10 p6, `1e-3` | 7,883 → 8,310 | 4.97e-6 | 3.34e-6 |
| sixty Gaussians | q8 p6 n10, `1e-3` | 12,783 → 12,622 | 9.93e-5 | 8.28e-5 |
| `two3` | q8 p8, `1e-4` | 1,849 → 1,849 | 9.61e-8 | 4.11e-8 |
| papers' Gaussian | q8 p8, `1e-3` | 568 → 568 | 1.08e-6 | 7.19e-8 |
| papers' Gaussian | q8 p8, `1e-2` | 120 → 120 | 2.38e-5 | 1.58e-6 |

At equal error, the tolerance swept:

| problem | error | Chebyshev | Gauss–Legendre |
|---|---|---|---|
| sixty Gaussians | 3.1e-4 | 11,586 leaves, 0.184 s (q6 p4, `1e-2`) | 10,368 leaves, 0.168 s (`2e-2`) |
| sixty Gaussians | 1.2e-5 | 11,838 leaves, 0.743 s (q8 p6, `1e-3`) | 10,907 leaves, 0.686 s (`2e-3`) |
| sixty Gaussians | 1.9e-4 | 10,879 leaves, 0.449 s (q8 p6 n10, `3e-3`) | 10,417 leaves, 0.467 s (`3e-3`) |
| papers' Gaussian | 1.1–1.6e-6 | 568 leaves, 0.039 s (q8 p8, `1e-3`) | 120 leaves, 0.016 s (`1e-2`) |

4 to 10% fewer leaves on the sixty Gaussians, and 2.5 times less time on the single
smooth one, where the coarse tree was already resolved in `f` and its error was
the moments'. The times at equal work agree within the noise. The gain is in the
error, not in the tree the tolerance asks for: it becomes time when the mapping from
`tol` to the delivered error is recalibrated (item 1).

The reason is the far field's view of a leaf: the error of `u` is `∫K·(f - p_f)`,
and away from the leaf it is set by the low moments of `f - p_f`, which on
Gauss–Legendre nodes are Gauss sums (exact for `f` of degree `2q - 1 - k`) and on
Chebyshev nodes Fejér sums (degree `q - 1`). The interpolation error of `f`, which
the refinement controls, is about the same on both. In 2D on uniform trees the
effect is larger (below, volumential): at `q = 4` the error falls by about 64 per
halving of the width, against 19.

On Metal (`bench/gpu/metal_boxcode.jl`, Float32) the device agrees with the host
as before on both node families, at the same times, and the errors against the exact
solutions are equal or lower with Gauss–Legendre nodes, 9.5 times on the adaptive
400 Gaussians in 2D; at order 12 on a uniform 2D tree they are 2.8e-5 against
1.5e-5, near the precision of Float32 on both host and device.

## The refinement constant in 3D

The refinement splits a box while `δ·w² > c·tol·m`. In three dimensions `c` is now
10, where it was 1 (two dimensions: the next section). The order rule and the cube method's `p`
are unchanged. Scripts and logs: `bench/volume/compare/calibration/`.

**The sweep.** Six densities on the unit cube, `Laplace3D` unless said:

- the papers' Gaussian;
- our two Gaussians;
- a Gaussian of width 0.09 with one of width 0.008 beside it (`multi`);
- a Gaussian wave packet, `exp(-|x-c|²/0.09²)·cos(k·x)`, `k = (25, 10, 5)` (`packet`);
- the two-Gaussian Stokes flow (`Stokeslet3D`);
- the sixty Gaussians.

Each was run at orders 5 to 12, `p` 4 to 12, and the refinement's tolerance on
half-decades from `1e-1` to `1e-9`. Every run records the error over all nodes
(of `scale`), the leaves and one application (best of 3). Any rule, `q(tol)`,
`p(tol)` and `c`, is then scored offline against the same runs at each `tol` on
half-decades from `1e-2` to `1e-8`.

A first version of `multi` and `packet` had width 0.15 centred in the cube. At the
faces the potential is still 1.5e-5 of its peak there, so the box cuts off density
that the closed form counts. Every run sat at 1e-4 whatever the parameters, so the
width is now 0.09 (4e-14 at the faces).

**What sets the error.** The far field does, at the calibrated `p`: the fastest `p`
is the calibrated one at every tolerance. The error over `tol` cycles with the
steps of `p`, between 0.02 and 0.67, almost independent of `c` and `q`. The tree's
own error, in the runs where the far field is not the floor, is at most 0.1 of the
refinement's tolerance (`many3`), and typically 1e-3. The tree is quantized: one
more split cuts a leaf's `δ·w²` by about `2^(q+2)`, so leaves are accepted anywhere
below the bound. Each problem's fastest run within `tol` is at `c` from 100 to
30,000.

**Rules with a constant `c`, `p` the calibrated one** (over all problems and
tolerances):

| rule | over `tol` | worst error / `tol` | speedup over `c = 1` (geometric mean, 71 cases) |
|---|---|---|---|
| `c = 1`, `default_order` | none | 0.62 | 1 |
| `c = 3.16` | none | 0.61 | 1.37 |
| `c = 10` | none | 0.60 | 1.83 |
| `c = 31.6` | none | 0.67 | 2.40 |
| `c = 100` | `many3` and the Stokes flow, at some orders | | |
| `c = 316` | every problem, at some tolerance | | |

The best smooth order rule, `q = round(a + b·log₁₀(1/tol))`, gains about 10% over
`default_order` at each `c`, which is within the noise; the order rule stays.
`c = 10` is chosen over 31.6 for the margin: at the worst tree seen it keeps the
tree's share at most `tol`.

**Verification**, alternating the two rules per case, same `p` and order, best of
5 applications. Speedup of `c = 10` over `c = 1`, by `tol`:

| problem | `1e-2` | `1e-3` | `1e-4` | `1e-5` | `1e-6` | `1e-7` | `1e-8` | worst error / `tol` (`c = 10`) |
|---|---|---|---|---|---|---|---|---|
| papers' Gaussian | 2.30 | 2.54 | 2.19 | 1.25 | 2.87 | 2.21 | 1.28 | 0.57 |
| two Gaussians | 1.33 | 2.47 | 1.70 | 1.54 | 1.60 | 1.56 | 1.68 | 0.31 |
| `multi` | 1.58 | 1.50 | 1.53 | 1.38 | 1.68 | 1.55 | 1.19 | 0.60 |
| `packet` | 2.31 | 1.63 | 2.45 | 1.96 | 1.63 | 2.20 | 1.86 | 0.46 |
| Stokes flow | 1.90 | 3.28 | 2.00 | 1.54 | 1.88 | 1.64 | 1.61 | 0.60 |
| sixty Gaussians | 1.60 | 1.87 | 1.97 | 1.71 | 1.63 | 1.56 | 1.49 | 0.21 |

1.78 in geometric mean. The errors are within 0.07 of `tol` of those at `c = 1` in
every case: the far field's floor, as above. The tree at `c = 10` is the tree of
`c = 1` at `10·tol`.

What remains is not a constant: each problem's optimum is still 2 to 3 times faster
than the rule (geometric mean). Closing that gap needs a sharper estimate of a
leaf's error in `u` than `δ·w²`. When the tree is given (a PDE solver's), none of
this applies: `tol` then sets only `p` and the order.

## The refinement constant and the order in 2D

Two dimensions now take `c = √10` and the order `s + 4` within 8:16, where
`s = 2·⌈(2/3)·log₁₀(1/tol)⌉` was the rule (within 4:16). The methods' parameters are
unchanged. Scripts and logs: `bench/volume/compare/calibration/2d/`.

**The sweep.** Six densities on the unit square, the 2D versions of the 3D set, all
with negligible tails at the edges:

- the papers' Gaussian, `exp(-120|x-c|²)`;
- two Gaussians, widths 0.06 and 0.03;
- a Gaussian of width 0.09 with one of width 0.008 beside it (`multi`);
- a wave packet, width 0.09, `k = (25, 10)` (`packet`);
- the two-Gaussian Stokes flow of the tests (`Stokeslet2D`);
- sixty Gaussians, widths 0.005 to 0.04, signs mixed.

Both `KernelIndependent` (the default) and `SquareKernelIndependent`, each at its
calibrated parameter for `tol` and one step either side, orders 4 to 16, and the
refinement's tolerance `c·tol` for `c` from 1 to 1000 on half-decades, `tol` from
`1e-2` to `1e-12`. One application is the best of at least 3 and 0.2 s. A first run
logged the time to 0.1 ms, which is most of a 2D application at loose tolerances,
and was discarded.

**What sets the error.** Unlike 3D, the tree. The criterion's bound is close to
tight in 2D: at the old order rule, `c = 3.16` left every case within `tol` (worst
0.76 of it with the circle method, 0.86 with the square), and at `c = 10` the sixty
Gaussians went over at `1e-2` to `1e-3`, by up to 1.54. A larger parameter does not
lower that error, so it is the tree's. The calibrated parameters hold: one step
down goes over `tol` at most tolerances, one step up costs 5 to 20%.

**Rules with a constant `c`, the old order rule** (geometric mean over the six
problems and 21 tolerances):

| `c` | over `tol` | circle: speedup over `c = 1` | square: speedup over `c = 1` |
|---|---|---|---|
| 1 | none | 1 | 1 |
| 3.16 | none | 1.39 | 1.29 |
| 10 | the sixty Gaussians at `1e-2` … `1e-3` | | |
| 31.6 | 4 problems | | |

**The order.** The fastest orders are well above the old rule's: 8 to 13 at loose
tolerances and 12 to 16 at tight ones, where the rule gave 4 to 8 and 12 to 16. The
fewest unknowns no longer mark the fastest order. Order rules at `c = 3.16`, speedup
over the old plan (old rule, `c = 1`), geometric mean:

| rule | circle | square | circle, `tol ≤ 1e-7` | square, `tol ≤ 1e-7` |
|---|---|---|---|---|
| `s` within 4:16 (old) | 1.39 | 1.29 | 1.24 | 1.19 |
| `s + 4` within 8:16 | 1.93 | 1.93 | 1.22 | 1.58 |
| `s + 4` within 8:14 | 1.95 | 1.83 | 1.24 | 1.42 |
| `s + 2` within 8:16 | 1.96 | 1.78 | 1.30 | 1.48 |
| best smooth rule, circle (`5 + log₁₀(1/tol)` within 8:16) | 2.03 | 1.78 | | |
| best smooth rule, square (`13 + ¼·log₁₀(1/tol)` within 4:16) | 1.68 | 2.26 | | |

One rule serves every method, and `s + 4` is within 5% of the circle's best and 15%
of the square's. No rule went over `tol`. Orders above 16 were not tried.

**Verification**, alternating the old plan and the new one per case, best of 5
applications; speedup of the new over the old, by `tol`, and the worst error over
`tol` of the new (the old's worst: 0.76 circle, 0.86 square).

`KernelIndependent`:

| problem | `1e-2` | `1e-3` | `1e-4` | `1e-5` | `1e-6` | `1e-7` | `1e-8` | `1e-9` | `1e-10` | `1e-11` | `1e-12` | worst error / `tol` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| papers' Gaussian | 4.68 | 2.67 | 2.44 | 1.22 | 7.60 | 1.60 | 0.63 | 1.72 | 0.99 | 1.25 | 1.64 | 0.72 |
| two Gaussians | 13.41 | 14.76 | 4.45 | 5.60 | 4.71 | 2.26 | 1.25 | 1.39 | 1.15 | 1.05 | 1.33 | 0.17 |
| `multi` | 0.80 | 6.65 | 2.87 | 1.43 | 1.92 | 0.98 | 0.72 | 1.06 | 0.78 | 1.16 | 1.29 | 0.71 |
| `packet` | 2.29 | 17.61 | 6.96 | 2.03 | 5.45 | 2.88 | 1.89 | 2.08 | 1.32 | 1.26 | 1.05 | 0.30 |
| Stokes flow | 4.36 | 7.63 | 3.17 | 1.68 | 1.90 | 1.04 | 0.78 | 0.99 | 0.86 | 1.03 | 1.00 | 0.78 |
| sixty Gaussians | 1.59 | 2.31 | 1.96 | 1.46 | 1.76 | 1.37 | 1.01 | 1.22 | 1.34 | 1.07 | 1.07 | 0.09 |

`SquareKernelIndependent`:

| problem | `1e-2` | `1e-3` | `1e-4` | `1e-5` | `1e-6` | `1e-7` | `1e-8` | `1e-9` | `1e-10` | `1e-11` | `1e-12` | worst error / `tol` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| papers' Gaussian | 2.86 | 2.84 | 2.03 | 1.44 | 3.40 | 1.60 | 1.13 | 2.25 | 1.36 | 1.22 | 1.47 | 0.86 |
| two Gaussians | 3.20 | 4.71 | 2.54 | 3.21 | 2.95 | 1.84 | 1.47 | 1.66 | 1.15 | 1.00 | 1.25 | 0.21 |
| `multi` | 1.18 | 3.33 | 1.82 | 1.28 | 1.46 | 1.09 | 0.85 | 1.15 | 0.94 | 1.12 | 1.26 | 0.40 |
| `packet` | 1.78 | 4.95 | 2.95 | 1.88 | 2.76 | 2.01 | 2.31 | 2.09 | 1.54 | 1.06 | 0.98 | 0.19 |
| Stokes flow | 2.83 | 4.30 | 2.36 | 1.48 | 1.87 | 1.13 | 0.69 | 0.92 | 0.89 | 1.00 | 1.01 | 0.79 |
| sixty Gaussians | 1.55 | 2.27 | 1.92 | 1.33 | 1.64 | 1.27 | 1.13 | 1.22 | 1.18 | 1.05 | 1.09 | 0.04 |

1.91 (circle) and 1.64 (square) in geometric mean, 2 to 6 times from `1e-2` to
`1e-6` and 1.0 to 1.5 beyond. The slower cases (0.63 to 0.85) are at `1e-8`, where
the new order is 16 against 12, on applications of 0.4 to 10 ms. Most 2D
applications here are well under a millisecond, so single cases are noisy.

**The sweep found a bug**, now fixed: with the check-to-multipole map folded into
the S2M, the leaves' product writes multipoles, one row longer than the check data
for a Stokeslet (the point source), and the workspace was sized for the check data.
Order 4 with 64 circle points overran it (`test_boxcode.jl`, "a multipole longer
than a parent's children's data").

## The calibration on Metal

The order rule and the refinement constant were calibrated on the host. The device
is GEMM-bound and pays per launch, so the same sweeps were run with the device's
error and application (scripts and logs: `bench/volume/compare/calibration/metal/`):

- **3D**, the six densities of "The refinement constant in 3D", on Float64 plans
  applied in Float32 (`DeviceBoxCode(bc, MtlArray; eltype=Float32)`): orders 5 to
  12, `p` the calibrated one, the refinement's tolerance `c·T` for `c = 1` to 1000,
  `T` on half-decades from `1e-2` to `1e-6`.
- **2D**, the six densities of the next section, both methods, on Float32 plans:
  `T` from `1e-2` to `1e-4`, orders 4 to 16, `c = 1` to 1000; on 9404708, before
  the near field was batched by slot.

**3D.** The same rules scored on the device's runs and on the host's, over the same
`T` and `p` (54 cases on the host, 49 on the device, which meets no `T` below
`3e-6` on some densities). Slowdown: against each problem's fastest run within `T`;
gain: over the rule; both geometric means.

| rule | host: slowdown | gain | over `T` | Metal: slowdown | gain | over `T` |
|---|---|---|---|---|---|---|
| `default_order`, `c = 10` (the rule) | 2.85 | 1 | 0 | 2.49 | 1 | 1 |
| `default_order`, `c = 3.16` | 3.89 | 0.73 | 0 | 3.22 | 0.77 | 1 |
| `default_order`, `c = 31.6` | 2.11 | 1.35 | 0 | 1.90 | 1.31 | 0 |
| `default_order`, `c = 100` | 1.64 | 1.73 | 1 | 1.53 | 1.62 | 2 |
| two orders more, `c = 10` | 2.65 | 1.07 | 0 | 2.09 | 1.19 | 3 |
| `round(5 + L/2)` within 6:12, `c = 100` | 1.57 | 1.81 | 0 | 1.43 | 1.73 | 1 |

The rules rank alike on the two, within 10%, and each problem's optimum is 2.5 to
2.9 times faster than the rule on both, at `c` from 10 to 3200 (median 320): the
tree's estimate (above), not the device. The device leans to higher orders (two
more gain 19% against 7%) but goes over `T` with them. The one case over `T` at the rule is the
Stokes flow at `1e-5`: the floor, next.

**The floor in Float32.** At `p = 4` and 6 the device's error is the host's within
10%. At `p = 8` it stops, whatever the order and the tree, at 0.5 to 3.8e-6 of
`scale` for the five Laplace densities (the host's at 3.5e-8 to 1e-7) and at 0.8
to 1.2e-5 for the Stokes flow (the host's 5.5e-7). A plan built in Float32 does no
better: the Stokes flow at order 8, `p = 8`, is 1.2e-5 on the host in Float32 and
on the device, and 1.0e-5 from the Float64 plan (`floor.jl`). So single precision
sets it, ten times higher with `Stokeslet3D` than with `Laplace3D`. The rule's
runs of the Stokes flow at `1e-5`, `3.2e-6` and `1e-6` are 1.3, 4.5 and 15 times
`tol`.

**2D.** On the device the rule (`s + 4` within 8:16, `c = √10`) is 1.31 times
(circles) and 1.34 times (squares) slower than each problem's fastest run; the best
alternatives, order 12 or 16 throughout, gain 6 to 15%, and no rule goes over `T`.
These applications take 1 to 8 ms, mostly launches. At the rule the circles are 1.7
to 2.8 times slower than the squares on the device: an operator per far offset (40)
against one per class. That was before the circles had classes on the device (the
commit after these notes): with them they take the squares' time on the trees of
`docs/boxcode.md`'s Metal tables. The 2D sweep was not rerun.

The rules stand on Metal.

**Two bugs, found by the sweep and fixed.** The batched near field leaked the
device's buffers (`Metal.MPS.matmul!` outside an autorelease pool, e353850): a first
sweep grew to 77 GB on the Stokes flow and was killed, and its Laplace runs were up
to 42% slower than the rerun reported here (geometric mean over the runs above 50
ms of one density; 2.1 times on one run). And the device box code stacked its
tables whole in the kernel's precision before converting them: a peak of 15 GB for
`Stokeslet3D` at order 10 and over 41 GB at order 12, now 7 and 16 GB, slice by
slice.

## The coarse tables in place of the ghosts

Measured 2026-12-05 on the same machine. "Ghosts" is the code at `23240a6`, "none"
the box code without them (`docs/boxcode.md`, The near field, without ghosts), with
one host list per class of tables. Host: Accelerate, 12 threads, one application,
the best of two runs, each alternated with the other code's (the machine was not
quiet). Metal: Float32 from a Float64 plan, the best of five quarter-seconds of
applications in a run and of two runs. The problems are those above, everything
from `tol`: the papers' Gaussian (`paper`), `two3`, the sixty Gaussians (`many3`)
and the Stokes flow (`flow3`); in 2D the papers' Gaussian (`paper2d`) and the 400
Gaussians of `docs/boxcode.md` (`many2`).

| problem | `tol` | order | leaves | nodes, ghosts / none | apply, ghosts | none | faster by | downward | near | build |
|---|---|---|---|---|---|---|---|---|---|---|
| paper | `1e-03` | 6 | 568 | 1097 / 649 | 0.0081 s | 0.0075 s | 7% | 0.0029 → 0.0025 | 0.0040 → 0.0042 | 0.09 → 0.14 s |
| paper | `1e-04` | 6 | 1128 | 3593 / 1289 | 0.0405 s | 0.0284 s | 30% | 0.0250 → 0.0149 | 0.0116 → 0.0118 | 0.14 → 0.16 s |
| paper | `1e-05` | 8 | 736 | 1865 / 841 | 0.0388 s | 0.0365 s | 6% | 0.0141 → 0.0091 | 0.0203 → 0.0232 | 0.27 → 0.34 s |
| paper | `1e-06` | 8 | 904 | 2249 / 1033 | 0.0700 s | 0.0614 s | 12% | 0.0392 → 0.0273 | 0.0262 → 0.0293 | 0.38 → 0.47 s |
| two3 | `1e-03` | 6 | 869 | 2545 / 993 | 0.0161 s | 0.0137 s | 15% | 0.0054 → 0.0037 | 0.0083 → 0.0088 | 0.07 → 0.09 s |
| two3 | `1e-04` | 6 | 2255 | 7241 / 2577 | 0.0809 s | 0.0585 s | 28% | 0.0513 → 0.0325 | 0.0229 → 0.0225 | 0.15 → 0.19 s |
| two3 | `1e-05` | 8 | 1849 | 5905 / 2113 | 0.1172 s | 0.0983 s | 16% | 0.0421 → 0.0263 | 0.0634 → 0.0667 | 0.27 → 0.34 s |
| many3 | `1e-03` | 6 | 11698 | 35009 / 13369 | 0.1832 s | 0.1535 s | 16% | 0.0713 → 0.0455 | 0.0956 → 0.1022 | 0.33 → 0.34 s |
| many3 | `1e-04` | 6 | 21715 | 68089 / 24817 | 0.7777 s | 0.5540 s | 29% | 0.5516 → 0.3246 | 0.2025 → 0.2148 | 0.66 → 0.64 s |
| many3 | `1e-05` | 8 | 18432 | 56761 / 21065 | 1.1641 s | 0.9720 s | 17% | 0.4674 → 0.2883 | 0.6182 → 0.6749 | 1.28 → 1.28 s |
| flow3 | `1e-03` | 6 | 876 | 2553 / 1001 | 0.2098 s | 0.1514 s | 28% | 0.1631 → 0.0992 | 0.0399 → 0.0408 | 3.40 → 4.27 s |
| flow3 | `1e-04` | 6 | 2311 | 7497 / 2641 | 0.7093 s | 0.4533 s | 36% | 0.5806 → 0.3111 | 0.1159 → 0.1279 | 1.59 → 2.42 s |
| flow3 | `1e-05` | 8 | 1814 | 5897 / 2073 | 1.4322 s | 1.0182 s | 29% | 0.9376 → 0.4737 | 0.4675 → 0.5003 | 4.67 → 7.19 s |
| paper2d | `1e-04` | 10 | 28 | 85 / 37 | 0.0001 s | 0.0001 s | 0% | 0.0000 → 0.0000 | 0.0001 → 0.0001 | 0.01 → 0.01 s |
| paper2d | `1e-06` | 12 | 28 | 85 / 37 | 0.0002 s | 0.0002 s | 0% | 0.0000 → 0.0000 | 0.0001 → 0.0002 | 0.01 → 0.04 s |
| paper2d | `1e-09` | 16 | 28 | 85 / 37 | 0.0007 s | 0.0010 s | -43% | 0.0001 → 0.0001 | 0.0005 → 0.0009 | 0.06 → 0.06 s |
| many2 | `1e-04` | 10 | 4705 | 9049 / 6273 | 0.0145 s | 0.0141 s | 3% | 0.0050 → 0.0046 | 0.0068 → 0.0080 | 0.23 → 0.22 s |
| many2 | `1e-06` | 12 | 6202 | 12813 / 8269 | 0.0243 s | 0.0216 s | 11% | 0.0084 → 0.0074 | 0.0135 → 0.0126 | 0.26 → 0.26 s |
| many2 | `1e-09` | 16 | 7279 | 15085 / 9705 | 0.0487 s | 0.0498 s | -2% | 0.0132 → 0.0113 | 0.0302 → 0.0349 | 0.57 → 0.58 s |

Before the change, by ablation on the same problems (each piece of the ghosts' work
removed: wrong potentials, right times), the ghosts' prolongation, S2M, near pairs
and translations were 9 to 32% of a 3D application on the host and 10 to 25% of a
2D one. Without them a 3D tree has 1.7 to 2.8 times fewer nodes (a 2D one 1.4 to
2.3), the downward pass loses 14 to 49% of its time and the densities and the
upward pass most of theirs, and the near field grows by up to 14%: the coarse
pairs, one product each, against the ghosts' near pairs. In 2D a separated coarse
source is a `q² × q²` product where the ghosts took two to four M2L of 20 to 44
coefficients, and the near field of `many2` grows by 16 to 18% at orders 10 and 16
(it shrinks by 7% at order 12): at order 16 the application is 2% slower, and on the
28 leaves of `paper2d` 0.3 ms.

The 2D figures are with one host list per class. With a list per level and class,
the 2D lists of the fine and coarse sources were 70 to 190 columns long on `many2`
and ran at 50 to 200 GFlop/s, against 160 to 370 for the colleagues' lists of 1400
to 2000; with those lists the change was 0 to 6% slower on `many2`. One list per class made the
near field 3 to 24% faster on `many2` and 2 to 21% in 3D.

Metal, alternated the same way:

| problem | `tol` | order | Metal, ghosts | none | faster by | against the host, of `scale` |
|---|---|---|---|---|---|---|
| paper | `1e-03` | 6 | 3.5 ms | 3.6 ms | -3% | 2.2e-06 / 1.7e-06 |
| paper | `1e-04` | 6 | 10.6 ms | 8.5 ms | 20% | 2.1e-06 / 1.9e-06 |
| paper | `1e-05` | 8 | 8.4 ms | 8.4 ms | 0% | 2.6e-06 / 2.8e-06 |
| paper | `1e-06` | 8 | 19.6 ms | 14.4 ms | 27% | 2.6e-06 / 2.5e-06 |
| two3 | `1e-03` | 6 | 5.2 ms | 4.9 ms | 6% | 8.1e-07 / 8.6e-07 |
| two3 | `1e-04` | 6 | 20.1 ms | 16.2 ms | 19% | 6.1e-07 / 5.5e-07 |
| two3 | `1e-05` | 8 | 23.9 ms | 21.0 ms | 12% | 8.1e-07 / 7.2e-07 |
| many3 | `1e-03` | 6 | 44.9 ms | 39.8 ms | 11% | 5.1e-07 / 5.2e-07 |
| many3 | `1e-04` | 6 | 169.9 ms | 131.0 ms | 23% | 3.2e-07 / 3.2e-07 |
| many3 | `1e-05` | 8 | 210.8 ms | 185.2 ms | 12% | 5.5e-07 / 5.6e-07 |
| flow3 | `1e-03` | 6 | 30.3 ms | 23.4 ms | 23% | 1.1e-06 / 9.6e-07 |
| flow3 | `1e-04` | 6 | 79.5 ms | 64.4 ms | 19% | 1.3e-06 / 1.4e-06 |
| paper2d | `1e-06` | 12 | 1.7 ms | 2.0 ms | -18% | 3.5e-07 / 3.8e-07 |
| many2 | `1e-04` | 10 | 3.8 ms | 4.1 ms | -8% | 1.4e-08 / 1.7e-08 |
| many2 | `1e-06` | 12 | 5.8 ms | 6.0 ms | -3% | 1.5e-08 / 1.4e-08 |
| many2 | `1e-09` | 16 | 9.0 ms | 8.8 ms | 2% | 1.7e-08 / 1.5e-08 |

On the device the ghosts cost less to begin with (17 to 28% of a 3D application by
the same ablation, 0 to 11% of a 2D one): in the same-level near field a ghost
is one more slot of the stack, and what it cost was its prolongation, S2M and
translations. The coarse pass is one more gather, GEMM and scatter per class of
slots and chunk, so the trees bound by launches lose: `paper` at `1e-3` and the 2D
trees, by 0.1 to 0.3 ms. The potentials agree with the host's as before.

The builds: the 3D tables take 2.3 to 2.8 times as long (`Laplace3D` 0.21 → 0.58 s
at order 8 and 1.6 → 3.6 s at order 12, `Stokeslet3D` 2.7 → 6.7 s at order 8), which
is most of `flow3`'s builds above; the 2D tables 1.3 to 2.7 times, 0.05 s at order
16. Tables on disk (What follows for us, 3) make that a first run's cost.

At our points of the PVFMM tables above (`tol:order:p`, high orders on coarse trees,
where the coarse sources are few), the errors are the same to three digits and the
application is 0 to 8% faster on the papers' Gaussian, 1 to 10% on `two3`, 10 to
18% on `flow3` and 5 to 24% on the sixty Gaussians; the builds at orders 8 to 14
take 12 to 80% longer, the most for the Stokeslet (`flow3` at order 10: 9.4 →
16.2 s). Those points no longer
give the trees of the tables, which predate the refinement constants of 3D, so the
PVFMM tables are not updated here: that wants the grids again.

## volumential against ours, 2D

volumential's own benchmark (`scripts/benchmark_laplace_volume.py`, run as
`vol2d.py`). The Linux check is dropped, peak RSS is read in bytes on Darwin, and
the best warm time and the max error are added. Its problem: `u = exp(-120|x|²)`
on the unit square centred at the Gaussian, `q = 4` Gauss–Legendre nodes per axis,
FMM order 12 (16 at `q` = 6, 8). PoCL and OpenMP at 12 threads, OpenBLAS at 1, as
its docs set them (they use 4). Its error at 1,024 nodes reproduces the docs' to
every digit, `relative_l2 = 0.0026363`, in 0.56 s against their 0.49 s.

Ours on the same uniform trees and orders (first-kind Chebyshev nodes), `tol =
1e-9` so that the far field is not what is measured, Accelerate:

| tree, `q` | nodes | volumential | its error | ours | our error |
|---|---|---|---|---|---|
| uniform 4, 4 | 1,024 | 0.555 s | 1.4e-3 | 0.00038 s | 4.4e-3 |
| uniform 5, 4 | 4,096 | 0.692 s | 1.4e-5 | 0.0012 s | 1.4e-4 |
| uniform 6, 4 | 16,384 | 0.808 s | 3.8e-7 | 0.0031 s | 7.7e-6 |
| uniform 7, 4 | 65,536 | 0.948 s | 3.1e-7 | 0.0094 s | 4.6e-7 |
| uniform 8, 4 | 262,144 | 1.10 s | 3.3e-7 | 0.034 s | 2.8e-8 |
| uniform 5, 8 | 16,384 | 0.709 s | 5.4e-9 | 0.0013 s | 8.8e-10 |
| uniform 6, 8 | 65,536 | 0.864 s | 5.9e-9 | 0.0035 s | 2.9e-11 |
| from `tol = 1e-7` | 11,200 | | | 0.00074 s | 1.0e-8 |

Errors are max over nodes relative to `max|u|`. volumential's floor of `3e-7`
at `q = 4` is its FMM order 12. Its graded trees behave alike: 0.61 to 1.13 s for
640 to 46k nodes.

The accuracy column is a finding for us. At equal nodes and trees, volumential's
leaves are 3 to 20 times more accurate. They converge by about 36 per halving of
the width against our 19, one order more. The reason was the nodes: with
Gauss–Legendre leaves (`nodes = :legendre`, now the default) the same runs give

| tree, `q` | volumential | ours, Chebyshev | ours, Gauss–Legendre |
|---|---|---|---|
| uniform 4, 4 | 1.4e-3 | 4.4e-3 | 1.40e-3 |
| uniform 5, 4 | 1.4e-5 | 1.4e-4 | 1.34e-5 |
| uniform 6, 4 | 3.8e-7 | 7.7e-6 | 3.46e-7 |
| uniform 7, 4 | 3.1e-7 | 4.6e-7 | 6.06e-9 |
| uniform 8, 4 | 3.3e-7 | 2.8e-8 | 9.78e-11 |
| uniform 5, 8 | 5.4e-9 | 8.8e-10 | 9.28e-11 |

volumential's errors to two digits until its FMM's floor, then about 64 per halving
(`logs/ours2d_legendre.log`; the Chebyshev column is `logs/ours2d.log`).

## What follows for us

1. **The tolerance-to-order rule in 3D.** On these problems the best points are
   coarse trees at orders 10 to 16 (64 to 270 leaves), where the rule picks 6 to
   12 on trees 4 to 20 times finer. Refinement also overshoots: `tol = 1e-2`
   delivers `1.6e-4` of `max|u|` on the papers' Gaussian. This is 2 to 5 times of
   application time on these problems. Single smooth features favour high orders
   most, so the rule should be recalibrated on a wider set of densities before it
   changes. Done for the refinement: in 3D it takes `10·tol`, 1.8 times faster at the
   same error, and the order rule and `p` stand. See "The refinement constant in 3D".
   In 2D the refinement takes `√10·tol` and the order is four higher, 1.6 to 1.9 times
   faster; see "The refinement constant and the order in 2D".
2. **The leaf basis in 3D.** Revisit total and Euclidean degree with both sides
   truncated, which the report of §1 left as an option for 3D. It is now the
   largest measured difference from PVFMM. Order 9, our odd step, was the cheap
   first check: it works and lands between 8 and 10 (sixty Gaussians, above).
   Done, as an option (`degree`), not the default: see "The total-degree leaf basis,
   an option".
3. **Tables on disk.** PVFMM's cache makes its warm setup cost about a second;
   our Stokes builds cost 3 to 64 s every time.
4. **Gauss–Legendre leaf nodes in 2D** (and 3D) deserve a check against
   Chebyshev, given volumential's accuracy at equal nodes. This reverses an item
   of `boxcode.md`'s Decided against ("Legendre nodes"), which was decided for
   the nodes the package already had, not for accuracy. Done: the default
   (`nodes = :legendre`), Chebyshev an option; see "Gauss–Legendre leaf nodes, the
   default".
5. **Accelerate.** 1.7 to 2.5 times on 3D applications on this machine. Taking it
   needs only `BLAS.lbt_forward`, not AppleAccelerate.jl, which breaks the cube
   method's FFTs. Done: `use_accelerate()`.

## Caveats

- PVFMM's parameters are the papers' tuned pairs and a few `ε_tree` around them;
  ours a grid of order, `p` and `tol`. Neither search is exhaustive, and the
  "best" in a band is the best measured.
- The error measures agree in kind (max at each code's own nodes, relative to
  `max|u|`) but not in points: PVFMM evaluates its expansion at `(q+1)³` points of
  each leaf, we at our `q³` nodes.
- `max|u|` is the scale here, not our `tol·scale`, for comparison with PVFMM.
- PVFMM on Homebrew's OpenBLAS: 1.62 s against Accelerate's 0.10 s at 12 threads
  (`q = 12`, `m = 8`), 0.21 s at 8. PVFMM runs on GCC's OpenMP and this OpenBLAS
  on LLVM's. Not pursued.
- volumential needed: pyopencl built from source against the environment's ICD
  loader (as its docs say), Apple clang through a `-fopenmp` wrapper for
  pytential, and an ad-hoc re-signature of pyopencl's extension, which the build
  left with an invalid signature (the import was killed).
