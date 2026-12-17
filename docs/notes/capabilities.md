# What is implemented: methods, kernels, devices, planning

As of 2026-12-16 (`threadteams`, which holds every development branch: the
KernelAbstractions CPU path, the host's threaded loops, the host box code's products on
Julia threads and the device box code's on the CPU backend, BLAS held through the device
box code's application there and its near field by threads, on top of `boxcode-cuda`; the
Genoa node's wisdom, and the fix of the wisdom's fit; the tests restructured into a main
suite and extended files).
Kept up to date as capabilities change.
Where no test covered a combination, it was run once on an RTX A6000 on 2026-12-11
and is marked "checked".

The package has two solvers on one tree and one set of translation passes:
- **The particle FMM** (sums over points). Every method, kernel, singularity and
  output runs on the host and most run on GPUs; the black box takes any kernel in 2D
  and 3D, on GPUs too; nothing plans it.
- **The box code** (volume integrals of a smooth density). Four kernels, the
  potential only, the kernel-independent methods on GPUs; a planner for 3D Laplace
  and Stokes that chooses between the cube method and the black box.

## 1. The particle FMM, by method

| method | dim | kernels | densities | outputs | GPU |
|---|---|---|---|---|---|
| `KernelIndependent` (circles) | 2D | any 2D kernel | all of the kernel's | all | yes |
| `SquareKernelIndependent` | 2D | any 2D kernel | all | all | yes |
| `CubeKernelIndependent{3}` | 3D | any 3D kernel | all | all | yes |
| `BlackBox` (Chebyshev) | 2D, 3D | any smooth translation-invariant kernel | all (stresslets with `stresslets=true`) | all (pressure with `pressure=true`) | yes |
| `SphericalHarmonics` | 3D | `Laplace3D`, `Yukawa3D` | charges, dipoles | potential, gradient | Laplace only |
| `StokesHarmonics` | 3D | `Stokeslet3D` | stokeslets, stresslets, doublets (no rotlets) | velocity, gradient, pressure | yes |

- **Densities:** "all" is charges and `Dipole`, and for the Stokes kernels the
  stokeslet (an `SVector`), `Stresslet`, `Doublet` and `Rotlet`. Tuples of them,
  groups of points with different density types, and target-only groups work too.
- **Outputs:** `Potential()`, `Gradient()`, and `Pressure()` for the Stokes kernels.
- **The black box's Stokes extensions:** `stresslets=true` and `pressure=true` make it
  interpolate the Stokeslet extended by a point source's column and the pressure's
  row. Both together cost up to 1.1 times a plain matvec on a GPU and 1.3–1.5 times on
  a CPU. They are on by default in `StokesFMMPlan(...; method=:bb)`, and `StokesFMMKernel`
  turns on what it needs. On a device they work with the compressed translations only
  (`docs/bbfmm.md`). With `pressure=true` alone, the rotlets' and doublets' pressure
  (exactly 0) comes from the interpolated kernel's derivatives: accurate against their
  velocity gradient (1e-5 at p = 6), not against the forces' pressure. On clustered
  points at p = 4, against the forces' pressure, the doublets' came to 16 and the rotlets'
  to 0.07. The source column (`stresslets=true`) took the doublets' to 0.011 and left the
  rotlets' at 0.065 (`test/extended/3d_bb_stokes_extensions.jl`).
- **Translations:** the square and cube methods translate by FFT on the host
  (`spectral_m2l.jl`). The black box compresses its translations (shared bases, a
  hundredth of the interpolation error) on the host and on devices; on a device,
  dense sibling groups as one GEMM and the rest by offset in batched GEMMs (in the
  device box code by pairs of parents where the tree has about 16 per slot, 0.85–1.00
  times the groups' time), and its M2M/L2L by tensor products (`docs/bbfmm.md`,
  `docs/boxcode.md`). Its bases come from Gram matrices
  split by the coefficients' parities, deflated below a cutoff of `1e-8` (Float64 at
  `p ≥ 10`), which builds Laplace at `p = 10`, 12 and 14 in 6, 15 and 42 s on an
  H100 node's 8 cores, 5–8 times faster than the QR it replaces; the cube and the
  harmonics keep the QR below `1e-8`. On a device the 3D cube and both
  harmonic methods use the same compressed translations by default (the cube's
  cutoff `2e-8·10^(−0.7(p−6))`, at least `8ε`; the harmonics' full rank);
  `DevicePlan(…; compress=false)` keeps one GEMM per symmetry class, as the 2D
  methods do.
- **The 3D methods on GPUs, side by side** (a million points;
  `docs/notes/method_comparison.md`):
  - Float32 on an A6000: for Laplace the cube, the harmonics and the black box are
    within 15% of each other at matched accuracy; for the Stokeslet the black box is
    fastest, the cube 2–12% slower (with 1.5–2.2 times the error), the harmonics
    1.3–2 times.
  - Float64 on an H100, Laplace: the black box is fastest down to about 1e-8, and
    on uniform points to 2e-11 (1.2–1.6 times the cube); on clustered points the cube
    is about 10% faster below 1e-9. The harmonics are slowest and stop near 2e-9.
  - Float64 on an H100, the Stokeslet: the black box is fastest at every accuracy,
    1.7–1.9 times the cube and the harmonics at 2e-6, 2.4 times the cube at 1e-7.
  - Float64 on an A6000 runs 26–37 times slower than on the H100.
  - A user kernel runs at the cost of its own evaluations (`kernel=odd` in
    `bench/bench.jl`: 9.7–15.8 ms on the Blackwell at `p = 8`, mostly its near
    field).
- **The black box and derivative densities:** dipoles, rotlets and doublets converge
  more slowly in `p` than charges (the interpolant is differentiated): the worst 3D
  M2L error at p = 6 is up to 1e-3 for charges, 3e-3 for dipoles, 5.5e-3 for rotlets and
  0.11 for doublets. End to end the errors are one to two orders smaller (`p = 6`:
  1e-5 to 3e-5 for all of them, `docs/bbfmm.md`).

## 2. By kernel

| kernel | particle methods | particle FMM on a GPU | box code | planning |
|---|---|---|---|---|
| `Laplace2D` | circles, squares, black box | yes, every method | yes | default rule |
| `Helmholtz2D` (complex) | circles, squares, black box | CUDA: matches the host to 7e-16 (checked; the black box 2e-15); Metal: no complex GEMM | no | – |
| `Yukawa2D` | circles, squares, black box | fails: `besselk` does not compile in a GPU kernel (CUDA checked, the black box too) | no | – |
| `Stokeslet2D` | circles, squares, black box | yes | yes | default rule |
| `Laplace3D` | cube, harmonics, black box | yes | yes | `plan_boxcode` |
| `Helmholtz3D` (complex) | cube, black box | the black box on CUDA matches the host to 1e-14 (checked); the cube on the KernelAbstractions CPU backend only; Metal: no | no | – |
| `Yukawa3D` | cube, harmonics, black box | cube and black box yes; harmonics "not on the device yet" | no | – |
| `Stokeslet3D` | cube, harmonics, black box | yes | yes | `plan_boxcode` |
| a user function | the methods of its dimension; `BlackBox{D}(f)` needs only `f(source, target)` | if it compiles for the GPU (the black box on CUDA matches the host to 1e-14, checked); declare `covariant` for the class operators, else one operator per offset (the black box compresses either way) | no: the tables need a scaling law | – |

## 3. The box code

- **Output:** the potential (the velocity) at the leaf nodes, and the leaf
  interpolant anywhere (`evaluate`, host). No gradient, pressure or stress: those
  need tables of the kernel's gradient.
- **Input:** a smooth density, a host callable, on a square or a cube, in free space.
  The tree is refined on the host.
- **On a device:** Float32, Float64, complex and dual densities; Metal in Float32.
  Translations by parent pairs; `DeviceBoxCode(…; compress=true)` takes the particle
  FMM's compressed ones instead, 0.72–1.08 times as fast on CUDA (`docs/boxcode.md`).
  On the CPU backend the near field runs by threads (`NearByThreads`: the kernels' lists
  and tables, each thread gathering a block of a list's items in cache, nothing padded;
  `near_kernels=true` runs the GPUs' kernels there instead): in fresh runs the
  application 0.84–0.92 times the host box code's on the Genoa node with 94 pinned
  threads (0.92–1.23 on 96 unpinned; 1.25–1.65 with the kernels before) and 0.92–1.07
  on the Icelake node with 62 pinned (1.06–1.13 on 64), its near field 0.73–1.47 times
  the host's on the Genoa node and 1.03–1.44 on the Icelake node (`docs/boxcode.md`, "On the CPU backend").
  `host_near=true` takes the host's near field in its place (Float64); the application
  by threads takes 0.86–1.18 times as long as with it.

| method | host | GPU |
|---|---|---|
| circles, squares (2D) | yes | yes |
| `BlackBox` (2D) | yes | yes, the plan's compressed translations (checked on the CPU backend) |
| cube (3D) | yes | yes |
| `BlackBox` (3D) | yes, checked against the cube at `p = 12`; 1.2–2.4 times the cube's time at the same error on 64–96 threads (Genoa, Icelake, with the cutoff floor), 1.3–3.1 on 16 before it (`docs/boxcode.md`, "The black box in 3D") | yes: 0.87–1.14 times the cube's time at the same error on an RTX A6000 in Float32; through POCL 0.85–1.27 times the host cube's on the largest problems (`DeviceBoxCode`'s black box agrees with the host's to 1e-15) |
| `SphericalHarmonics` (3D Laplace) | given the method, `order` and `tol`: agrees with the cube box code to 3.7e-8 (checked) | no: "written for the kernel-independent methods" (checked) |
| `StokesHarmonics` | untested | no |

## 4. Planning

- **`plan_boxcode`:** the order, the basis (tensor or total degree), `p` and the
  refinement, from an error model and measured machine costs (`docs/boxcode.md`).
  - 3D only, `Laplace3D` and `Stokeslet3D`, the cube method and the black box
    (`methods`; the black box's `p` and translation cutoff too). The black box needs
    its costs in the wisdom (`calibrate_boxcode(method=:bb)`: 14 minutes for
    Laplace and 41 for the Stokeslet on an A6000 in Float32). Measured on the A6000
    and an RTX PRO 6000 Blackwell in Float32 and an H100 in Float64 (the wisdom files
    are not in the repository). On the A6000 with both it chose within 5% of the
    faster method, the black box 1.2–2.2 times faster on the Stokes flows; on the
    Blackwell it took the black box in 10 of 13 cases; on the H100 in Float64, at
    1e-6 to 1e-10, within 10%, the black box measured to `p = 12` for both kernels,
    so refused below about 1e-9 of `S` for Laplace and 1.5e-8 for the Stokeslet (its
    `p = 11` and 12 added 2026-12-15: the Stokes flows at 1e-7 in 0.61–0.74 of the
    cube's time; `docs/boxcode.md`, "The black box in 3D"). `calibrate_boxcode(method=:bb)`
    keeps the wisdom's entries at the `p` it does not measure.
  - The host in Float64, GPUs in Float32. Float64 on a GPU is accepted but refused
    until that backend is calibrated in Float64 (done on an H100).
  - Wisdom shipped: Apple M3 Max, host Float64 and Metal Float32, Laplace only (the
    Stokeslet's is scaled from it). Other machines run `calibrate_boxcode`: 23
    minutes for Laplace and 41 for the Stokeslet on an A6000; on the Genoa node 10 to
    11 for the host and 21 to 22 for the CPU backend (Laplace, 2026-12-16, at `-t 94`
    pinned and `-t 96`).
  - On the 96-core Genoa node its predicted times are 0.56 to 1.42 of the measured on
    the host and 0.50 to 1.80 on the CPU backend (the shipped wisdom's 0.76 to 3.6),
    but its choices are no better than the shipped wisdom's on the host or the CPU
    backend's older wisdom: as fast in 10 of 16 cases, 1.14 to 1.28 times slower in
    four, 0.86 to 0.90 in two. The device model's error grows with the tree's size (the
    passes' operators read once a level; the near field by threads idle on small
    trees), and the unit trees end at 4096 leaves (`docs/boxcode.md`, "The planner").
  - The x86 host wisdom measured before 2026-12-16 has its near field zero from order
    10 or 11 up (a fit's tolerance, fixed): measure it again.
  - In Float32 it refuses tolerances below about 1e-5 of the potential's scale; for
    the Stokeslet about 3e-5 with the cube and 1.2e-5 with the black box.
  - Planning takes 1 to 7 s on small and mid problems and 29 to 73 s on the largest
    bench cases (16 cores), about 4 times faster since 2026-12-14; most of it is
    sampling `f`. A session keeps the near tables a box code holds, so a second box
    code of the kernel, order and basis skips their build (`docs/boxcode.md`, "Setup:
    the plan and the build").
- **The default rule** (`BoxCode(kernel, f; tol)` without a plan): all four box code
  kernels, 2D and 3D. The order and the method's parameter from fitted tables
  (`KernelIndependent`, `SquareKernelIndependent`, `BlackBox`,
  `CubeKernelIndependent{3}`), refinement at `10·tol`. Not tuned for speed (the
  planner is 1.1 to 1.8 times faster on the Stokes flows); on 3D Stokes it misses
  `tol` in four of six bench cases, its tree too coarse.
- **The particle FMM:** no planner and no tolerance rule. The method, `p` or `nequiv`
  and `ppl` are the user's, from the accuracy notes in `docs/kifmm.md` and
  `docs/harmonics.md`. `StokesFMMPlan` has fixed defaults; `DevicePlan(tol=…)` gives
  low-rank class translations.

## 5. Where it runs

| | host | KernelAbstractions CPU | CUDA | Metal | AMD, Intel GPUs |
|---|---|---|---|---|---|
| particle FMM | Julia threads and BLAS | yes (the tests' backend) | tuned (A6000, Blackwell) | the first target | never run (no extension) |
| box code | yes | yes | tuned | yes, Float32 | never run |
| tree | host | – | particle FMM: on the device; box code: host | same | – |

- **Precision:** Metal is Float32 only. Complex expansions need complex GEMMs: CUDA
  yes, Metal no.
- **ForwardDiff (forward mode):** throughout on the host. A particle FMM with dual
  numbers on a device runs its passes on the CPU and its evaluation on the device;
  the device box code takes dual densities. No reverse mode.
- **`StokesFMMPlan`** (the JellySim-shaped API): the host only.
- **Many-core CPUs:** the host's threaded loops run on ThreadTeams.jl's pool, the one
  KernelAbstractions' CPU backend runs its kernels on (`FLEXIBLEFMM_THREADS=static`,
  `dynamic` or `measure` restores `Threads.@threads`; `docs/framework.md`,
  "Threading"): against the earlier schedules the box code took 0.59–1.06 times as
  long on the Genoa and Icelake nodes with a core or two free and the threads pinned,
  and the particle FMM's matvec 0.68–1.02; with one thread a core (plus Julia 1.12's
  interactive one) the box code's `flow` was up to 1.1 (Genoa) and 1.27 (Icelake)
  times slower on KA. On 64 and 96 cores, KernelAbstractions' CPU backend runs the
  black box particle FMM at 0.50–0.69 times the host's time on 94 pinned Genoa threads
  and 0.66–0.90 on 64 Icelake ones (10⁶ points, `p = 4` and 6; one session each), its
  passes holding BLAS and splitting their products, those on views too (`_gemm!`;
  0.63–0.95 before the hold), its self evaluation on
  Julia threads with the host's loops (`_evaluate_leaves_threads!`, the default there,
  also on KernelAbstractions 0.9; 0.7–1.4 times through POCL's kernel before it),
  and the box code at 1.0–2.3 times (0.84–0.92 on the Genoa node and 0.92–1.07 on the
  Icelake node, a core or two free and the threads pinned, with BLAS held through its
  application and its near field by threads;
  `docs/boxcode.md`, "On the CPU backend";
  `docs/notes/ghostfmm_design.md`, open problem 1). `OPENBLAS_THREAD_TIMEOUT=4` helps
  both there. The host box code runs its products as single-threaded GEMMs on Julia
  threads under OpenBLAS (not under Accelerate; `FLEXIBLEFMM_PRODUCTS=blas` turns it
  off): 1.5 to 4.8 times faster on those nodes, and 2 to 3 times slower per core than
  an M3 Max on the largest problems (`docs/boxcode.md`, "On many-core x86 nodes"). A
  particle FMM's passes do the same (BLAS held through them, the products between
  their loops split over the threads), so its results agree to rounding, not bitwise,
  across Julia thread counts; not yet measured on the M3 Max or the workstation.
- **MKL and AOCL** (loading MKL.jl or AOCL.jl) work, with `KMP_BLOCKTIME=0` and
  `OMP_WAIT_POLICY=PASSIVE` respectively: every threaded loop holds BLAS at one thread,
  without which their OpenMP teams per caller hung the box code's table build. AOCL
  runs the box code 1.2–1.3 times faster on the Genoa node, and the particle FMM, its
  passes holding BLAS, 1.07–1.22 times faster in 9 of 12 cases (1.13 times slower in
  one; up to 3.5 times slower in three before the hold); MKL is 1.0–1.3 times faster
  on the Icelake node; OpenBLAS stays the default (`docs/framework.md`, "Other BLAS
  libraries").

## 6. Gaps and failures

- **Broken:** `Yukawa2D` on GPUs.
- **Missing:** the Yukawa harmonic method on GPUs; complex expansions on Metal;
  rotlets with `StokesHarmonics`.
- **Not run:** the black box on Metal (`docs/notes/boxcode_cuda_to_metal.md`,
  section 9).
- **The box code:** no gradients or pressure, no Helmholtz or Yukawa, the harmonic
  methods on the host only.
- **Planning:** none for 2D box codes or the particle FMM.
- **Metal** has not been rerun since the CUDA work (parent-pair translations, the
  Stokes planner): `docs/notes/boxcode_cuda_to_metal.md` lists what to check.
- **Failing tests:** none in the main suite (2032 passed at 96 threads of the Genoa
  node, after the merge of `tests-restructure`). Yukawa 2D and Helmholtz 2D are not run
  on the device: their kernels' `besselk` calls C, which POCL cannot compile. The
  device M2L's low-rank workspace is marked `@test_broken` in
  `test/extended/device_passes.jl`.
