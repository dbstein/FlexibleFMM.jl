# GhostFMM.jl: a design note

As of 2026-12-11. FlexibleFMM.jl stops growing at `boxcode-cuda` (`02ab6ed`, to be
merged to `main` once Metal is checked). New work goes into a new package, GhostFMM.jl:
the black-box FMM only, written for KernelAbstractions, devices first. This note covers:
- why the change;
- what carries over from FlexibleFMM and what does not;
- the design decisions to make at the start, reverse-mode differentiation among them;
- the open problems;
- a first set of milestones.

## Why

FlexibleFMM was built on the assumption that generality costs speed: the black box
slower than the kernel-independent cube, the cube slower than spherical harmonics.
After the same device design was given to all three (compressed translations in
sibling groups, batched lists by offset; `docs/notes/method_comparison.md`), that
assumption no longer holds. At matched accuracy, a million points:

- **Float32, RTX A6000:**
  - Laplace: the three methods are within 15%.
  - The Stokeslet: the black box is fastest. The cube takes 2–12% longer with 1.5–2.2
    times the error; the harmonics take 1.3–2 times as long.
- **Float64, H100:**
  - Laplace: the black box is fastest everywhere except clustered points below 1e-9,
    where the cube is about 10% faster.
  - The Stokeslet: the black box is 1.7–2.4 times faster.
- **The black box's build** at high orders, its weak point, is 5–8 times faster
  with the new compression: 6, 15 and 42 s for Laplace at `p = 10`, 12 and 14.

The most general method is as fast as or faster than the specialized ones. Keeping
every kernel, density and output at parity across five methods, each on the host and
on devices, is most of FlexibleFMM's development and maintenance cost. GhostFMM drops
that cost by having one method.

The name is the tree's. Every leaf next to a finer leaf gets ghost children
(`docs/tree.md`), so the FMM has two kinds of interaction only:
- the near field over a leaf's colleagues;
- same-width translations (40 offsets in 2D, 316 in 3D).

There are no W or X lists. This is what keeps the device code to a few regular
kernels and the translation operators to one set per level.

## Scope

- **One method:** the Chebyshev black box (Fong and Darve), for any smooth,
  translation-invariant kernel, user functions included, in 2D and 3D.
- **KernelAbstractions throughout:** CUDA and Metal first, the CPU through KA's CPU
  backend. No separate threaded host path unless the CPU check below says one is
  needed.
- **Densities and outputs:**
  - every density FlexibleFMM has (charges, dipoles, stokeslets, stresslets, rotlets,
    doublets);
  - every output (potential, gradient, pressure);
  - adjoint outputs for reverse mode (below).
- **Differentiation:** forward and reverse mode, with respect to densities, source and
  target positions, and kernel parameters.
- **The box code:** volume potentials of smooth densities, on the black box.
- **Performance:** the device numbers of `docs/notes/method_comparison.md` and
  `docs/bbfmm.md` as the floor, Float32 and Float64.

## What carries over from FlexibleFMM

| piece | where in FlexibleFMM | note |
|---|---|---|
| the ghost-cell tree, host and device builders | `src/tree/` | the device builder serves the particle FMM; the box code's tree is built on the host |
| the device tree and lists, pair lists by offset, empty-leaf skipping | `src/device.jl`, `src/device_lists.jl` | |
| the device plan, near field, S2M and evaluation kernels (shared-memory tiles, four targets per work-item) | `src/device_passes.jl` | strip the cube and harmonic branches |
| the black box on a device: compressed translations (sibling groups as one GEMM, the rest in strided-batched GEMMs, no atomics), M2M/L2L by tensor products as in DMK | `src/device_bbfmm.jl` | the core of GhostFMM |
| the black box's operators and their compression (Gram by parity sectors, deflated Gram below `1e-8`, QR as the fallback), the symmetry classes, the operator cache | `src/operators/bbfmm.jl`, `symmetry.jl`, `cache.jl` | |
| Chebyshev tools, kernels, density types | `src/chebyshev.jl`, `src/kernels.jl`, `src/sources.jl` | the 2D Bessel functions call C: not in GPU or POCL kernels |
| the box code: tables, quadrature, refinement, the device box code, parent-pair translations, the planner and its calibration | `src/volume/` | written for the cube method in 3D; see "The box code" below |
| the CUDA and Metal extensions (cuBLAS without per-call uploads, memory queries) | `ext/` | |
| benchmarks and their problems | `bench/bench.jl`, `bench/common.jl`, `bench/volume/bench.jl`, `bench/method_comparison/` | |

What is left behind:
- the circle, square, cube and harmonic methods (`kifmm.jl`, `ki_common.jl`,
  `cubeki.jl`, `spectral_m2l.jl`, `harmonics*.jl`) and their device branches;
- the FFT translations;
- the threaded host FMM (`src/fmm.jl`), unless the CPU check says otherwise;
- the per-method interface layer (`src/operators/interface.jl`), which exists to make
  five methods interchangeable.

`StokesFMMPlan`, the JellySim-shaped API, is worth keeping as an API on top of the
new core.

**FlexibleFMM as the test oracle.** GhostFMM's tests should depend on a tagged
FlexibleFMM, not on themselves. Its cube and harmonic methods give an independent
answer for every built-in kernel. Direct sums cover the rest.

## Decisions to make at the start

### A transposed mode for every pass

Reverse mode (next section) needs the transposed FMM. For the black box this is the
same operators transposed, run in reverse order:
- the evaluation (L2T, a Chebyshev sum at the targets) transposed is an anterpolation
  at the targets;
- L2L transposed is M2M;
- each compressed translation `U·C·Vᵀ` becomes `V·Cᵀ·Uᵀ`, the same bases swapped;
- the near field runs with the roles of sources and targets exchanged.

No new operators are built or compressed. It costs little if every pass kernel and
the plan are written for both directions from the start. Added later, it means
revisiting every kernel.

### Densities and outputs in adjoint pairs

The transposed FMM of a density type is the forward FMM of its partner output, and the
reverse:

| density | its partner output |
|---|---|
| charge | potential |
| dipole | gradient |
| stokeslet | velocity |
| stresslet | the velocity gradient contracted with the normal (a traction-like output) |
| rotlet, doublet | the corresponding derivatives of the velocity |

Reverse mode for a density type needs its partner as an output. The type system should
make the pairs explicit.

### Outputs at sources

The gradient of a loss with respect to source positions is a gradient output of the
transposed FMM evaluated at the sources. Sources and targets should be able to share
points, with the self term excluded, and either set should be able to take outputs.

### Linear in the density: batched right-hand sides

The FMM is linear in the density. A forward-mode tangent in the density, an adjoint
density, or several densities at once are all extra columns through the same GEMMs.
Several right-hand sides a plan should be a first-class operation. It is also how
dual numbers should reach the device (below).

## Differentiation

### Reverse mode

For `u_i = Σ_j K(x_i − y_j) f_j` and a loss `L(u)`, with `ū = ∂L/∂u`:

- **Densities:** `f̄ = Kᵀ·ū`, the transposed FMM, with `ū` as the density at the
  targets, evaluated at the sources. The kernel is `K̃(d) = K(−d)ᵀ`; for a symmetric
  kernel it is the same FMM.
- **Target positions:** `x̄_i = (∇u(x_i))ᵀ·ū_i`, the forward FMM with gradient output.
- **Source positions:** `ȳ_j = (∇v(y_j))ᵀ·f_j`, with `v = Kᵀ·ū`: the transposed FMM
  with gradient output at the sources.
- **Kernel parameters** (a Helmholtz `k`, a user kernel's constants): there are few,
  so forward mode: an FMM of `∂K/∂θ`, the kernel differentiated with ForwardDiff.

A full gradient therefore costs one or two FMM applications beyond the forward one.

**Exactness.** Because the operators are exactly transposed, `f̄` is the exact
transpose of the computed approximation, not of the exact sum: the gradient is
consistent with the function, to rounding.

The black box's gradient output differentiates the same Chebyshev interpolant it
evaluates (`docs/bbfmm.md`, the derivative of the Clenshaw sum). So the position
gradients are also exact derivatives of the computed approximation, except where a
point crosses a box boundary: there the approximation jumps by about `tol`. A plan
rebuilt as points move jumps likewise.

**Complex kernels.** In the ChainRules convention `f̄ = Kᴴ·ū`: the transposed FMM
with `ū` conjugated on the way in and the result conjugated on the way out.

**The box code.** It is linear, `u = A·f` on fixed nodes, so `f̄ = Aᵀ·ū`: the near
tables transposed and the transposed FMM. Its gradients are for the density and the
kernel parameters only.

### Forward mode

Forward mode in positions takes the same pieces, with no dual numbers in the device
kernels:
- a tangent `ẋ_i` of a target contributes `∇u(x_i)·ẋ_i`, a gradient output;
- a tangent `ẏ_j` of a source is a dipole-like density `f_j ⊗ ẏ_j` at the source.

FlexibleFMM sends dual numbers through the passes. On a device the passes fall back
to the CPU, because cuBLAS has no dual GEMM. In GhostFMM, dual inputs should be split
at the API:
- the values and the partials of the densities as batched right-hand sides;
- the position partials as the gradient outputs and dipole densities above.

The device then runs real GEMMs only.

### In Julia

- **Rules, not tracing:** an `rrule` and an `frule` (ChainRulesCore) per entry point.
  Zygote uses them, and Mooncake can import them.
- **Enzyme:** the main reverse-mode tool for GPU code; it gets its own `EnzymeRules`.
- **Not differentiating the device kernels:** Enzyme can in principle differentiate
  KernelAbstractions kernels, but it would store every intermediate and runs into
  cuBLAS calls. It is not the route.
- **Testing:** the dot-product test against forward mode, `⟨ū, J·v⟩ = ⟨Jᵀ·ū, v⟩`, for
  every density and output type and every input.
- **Hessian-vector products:** forward over reverse comes nearly free, as batched
  right-hand sides through the transposed FMM.

## The box code

FlexibleFMM's box code runs the cube method in 3D on devices, with parent-pair
translations and a planner. Its black box box code exists only in 2D, on the host. For
GhostFMM, the 3D black box box code on devices is new work.

**Where the time goes.** On the A6000, in Float32, on the planned bench cases:
- the near field takes 55–62% of an application;
- the translations take 17–41%.

The black box may save some of the S2M and evaluation work, since the density already
lives on a Chebyshev grid: a leaf's moments are a tensor-product transform of its
values, and its evaluation is an interpolation to its nodes. That is a fraction of the
remaining 20–45%. Most of a box code's time is in the near tables, whichever method
translates.

**What to carry or redo:**
- **The tables and quadrature carry over.** For a user kernel without a scaling law
  the near tables are needed per level, which is new.
- **The planner** (`plan_boxcode`: an error model, measured machine costs, wisdom
  files) has to be redone for the black box: its error tables and a calibration per
  backend.
- **Parent-pair translations against compressed ones:** in FlexibleFMM's box code the
  parent pairs were 0.72–1.08 times as fast as the compressed translations at
  `p = 4`–`8` (`docs/boxcode.md`). The black box's ranks fall further below its
  multipole length than the cube's do, so this needs measuring again.

## Open problems

From FlexibleFMM's measurements, in rough order of importance:

1. **The CPU through KernelAbstractions** costs 1.1–1.9 times the threaded host's
   time on Linux and 0.9–1.3 times on the Mac in 3D (KernelAbstractions 0.10, whose
   CPU backend is POCL). Setup: FlexibleFMM's black box, Float64, 10⁶ points, the same
   threads on both paths: 16 on Linux (2× Xeon Gold 6244), 12 on the Mac (M3 Max).
   Each path ran at 100–800 points per leaf, and the tables give its best. Errors match. Linux:

   | case | host | KA (POCL) | ratio |
   |---|---|---|---|
   | 3D Laplace p6, uniform / clustered | 517 / 823 ms | 845 / 1230 ms | 1.63 / 1.50 |
   | 3D Laplace p8, uniform / clustered | 781 / 1532 ms | 974 / 1953 ms | 1.25 / 1.27 |
   | 3D Stokes p6, uniform / clustered | 1580 / 2620 ms | 1889 / 3473 ms | 1.20 / 1.33 |
   | 3D Stokes p8, uniform / clustered | 2197 / 5459 ms | 2550 / 5869 ms\* | 1.16 / 1.08 |
   | 2D Laplace p12, uniform / clustered | 385 / 398 ms | 557 / 656 ms | 1.45 / 1.65 |
   | box code, `paper` to `many`, fixed plans | 0.057–3.80 s | 0.096–4.87 s | 1.28–1.92 |

   - **Where the gap is:** the ratio is largest where the near field dominates, at low
     order and on the box code's small problems. The Mac's stage timings (below) put
     it in POCL's near-field kernels.
     The host's M2M and L2L are still dense GEMMs, so a tuned host would gain a little.
   - **POCL wants larger leaves:** its best was at 400–800 points per leaf, against
     200–400 on the host.
   - \* **Stokes p8 needed a larger group budget.** As measured, POCL took 88–289 s at
     100–200 points per leaf and 2.4–2.8 times the host's time at 400–800. FlexibleFMM's
     CPU backend reports no memory (`_device_memory`), so its sibling-group operators
     get the 2 GiB floor. Stokes p8 in Float64 needs 3.0 GB, so every pair went through
     the lists by offset. There, one kernel, `_bb_list_sum!`, took 113 of the 138 s: each
     batch's launch covers all targets and skips the pairs outside the batch
     (1.7·10¹² loop steps at 542 batches). With an 8 GB budget the matvec takes 2.6 and
     5.9 s, the table's starred numbers. FlexibleFMM's CPU backend now reports the
     machine's memory, which brought the 138 s case to 7.8 s with no setting changed.

   The Mac, OpenBLAS on both paths (the box code on Accelerate, as bench/volume runs
   it), with KernelAbstractions 0.9's CPU backend (no local-memory tiles) for comparison:

   | case | host | KA 0.9 | KA 0.10 (POCL) | POCL/host |
   |---|---|---|---|---|
   | 3D Laplace p6, uniform / clustered | 498 / 716 ms | 805 / 960 ms | 618 / 875 ms | 1.24 / 1.22 |
   | 3D Laplace p8, uniform / clustered | 632 / 1421 ms | 1005 / 1765 ms | 704 / 1381 ms | 1.11 / 0.97 |
   | 3D Stokes p6, uniform / clustered | 1547 / 2932 ms | 2029 / 3406 ms | 1954 / 3260 ms | 1.26 / 1.11 |
   | 3D Stokes p8, uniform / clustered | 2506 / 6580 ms | 3168 / 8715 ms | 3253 / 6079 ms | 1.30 / 0.92 |
   | 2D Laplace p12, uniform / clustered | 216 / 233 ms | 386 / 403 ms | 529 / 590 ms | 2.45 / 2.53 |
   | box code, `paper` to `many`, fixed plans | 0.025–2.21 s | 0.027–2.69 s | 0.029–2.73 s | 1.03–1.39 |

   - **Metal.jl no longer holds the Mac on KernelAbstractions 0.9:** Metal.jl 1.12.1
     and later require 0.10, so Metal and POCL share one environment. Under Metal.jl
     1.13, FlexibleFMM's device passes ran 2–27% faster than under 1.11 with 0.9, with
     the same errors, and their plans built 1.2–4.4 times faster.
   - **Where the gap is** (the Mac, stages timed on the same points):
     - *The near field:* POCL's self evaluation costs 1.2–1.6 times the host's at 800
       points per leaf, and 2.3–5.4 times at 200. A workgroup takes 128 targets of one
       leaf, and in small leaves most of them idle. Both paths did best at 400–800
       points per leaf here, but POCL lost more below that. The host's inner loop, run
       in a KernelAbstractions 0.9 kernel, came to 1.02–1.13 times the host's. That
       loop is `@simd` with reassociation, and takes four targets per source where the
       value is real. The device kernels' plain `acc +=` does not vectorize on a CPU.
     - *The order of the work:* KernelAbstractions 0.9 cuts a launch into equal
       contiguous chunks, one per thread. `_eval_items` puts the heaviest leaves first,
       so they all land on the first threads. The host-loop kernel ran 2.5–2.7 times
       slower on clustered points with the items in that order than dealt round-robin
       (1.1 times on uniform points).
     - *Elementary functions:* SPIRVIntrinsics replaces `Base.log`, `exp` and `sincos`
       (so `cis`) with OpenCL's builtins. Julia's own code, compiled by POCL, runs the
       near field faster: 2.0–2.2 times in 2D Laplace (`log`; Stokes 1.3–1.5), 1.6–2.7
       times in 3D Helmholtz (`sincos`, k = 10) and 1.0–1.3 times in 3D Yukawa (`exp`).
       FlexibleFMM's kernels now take Julia's code on POCL: `_klog`, `_kexp` and
       `_ksincos`, overlaid in POCL's method table. Its `sincos` stops short of
       Payne–Hanek (|x| ≥ 2²⁰·π/2), whose UInt128 arithmetic POCL does not compile. The
       host's loops called `log`, `exp` and `sincos` too (Base's `exp` is `@noinline`).
       Inlined, the host's near field runs 1.2–1.4 times faster in 2D, 1.2–1.3 in 3D
       Helmholtz and 1.0–1.1 in 3D Yukawa. After both changes, POCL's near field takes
       1.2–1.3 times the host's at 800 points per leaf in 2D, 1.0–1.25 in Helmholtz and
       0.9–1.0 in Yukawa. At 200 points per leaf it takes 1.7–4.5 times. The host's 2D
       is fastest at 100–200 points per leaf, so the 2D row's ratio stays near 2.5.
       The Linux table's 2D row predates both. The near field's kernel calls four
       other builtins: `fma` (`_sqnorm`, `_dot`), `sqrt` (the radial kernels), `fabs`
       and the integer `abs`. `fma` and `sqrt` run at the host's speed and match it bit
       for bit: in the 3D Laplace interaction, 1.00–1.12 times the host loop, through
       the builtins, `Base.sqrt_llvm` or `muladd` alike. OpenCL's double `rsqrt` is
       1/√x bit for bit, and no faster. No other builtin slows POCL
       (`mac_pocl_builtins.jl`, `mac_sqrt.jl`).
     - *`sqrt`'s domain check, to measure on x86:* the radial kernels (`Yukawa3D`,
       `Helmholtz3D`) take `Base.sqrt`, which throws on a negative argument. Laplace
       and Stokes avoid the check with `_sqrt` (`Base.sqrt_llvm`), because on x86 its
       throw kept LLVM from vectorizing the near field's loop over the sources. On the
       M3 Max, LLVM removes the check from the radial kernels' loops: it proves
       `_sqnorm`'s `fma(d₃, d₃, fma(d₂, d₂, d₁²))` non-negative, and Yukawa's loop
       vectorizes its `sqrt`. If the throw survives on x86 (`code_llvm` of
       `_direct_range` for `Yukawa3D`), `AbstractRadialKernel` should take `_sqrt` too,
       a one-line change. GhostFMM's kernels should avoid the check either way.
     - *The expansions* cost 0.80–1.43 times the host's on POCL, less on clustered points,
       where POCL gets the tensor M2M and L2L. Both paths are bound by GEMMs. The device
       path's group GEMM reaches 350–490 GFlop/s with OpenBLAS (3D Laplace). With
       Accelerate (`use_accelerate()`) it reaches 740–790 GFlop/s, and the GEMM runs
       1.6–2.3 times faster; the host's down pass runs 1.8–3.0 times faster. The
       KernelAbstractions 0.9 expansions are then 1.15–1.56 times the host's. The rest
       is the lists' sums, an S2M that recomputes each source's Chebyshev values for
       each row, and the dense M2M and L2L.
   - **bench.jl favours the host:** it adds each stage's best of three, against the device
     path's best whole matvec. The device path's stages vary by ±20% from call to call,
     and its evaluation runs 30–60% slower right after the expansions than on its own.
     This holds for the Linux table as well.
   - **For GhostFMM:** on the CPU, the host's inner loop for the near field, workgroups
     sized to the leaves, work dealt round-robin where a backend chunks statically, and
     Julia's `log`, `exp` and `sincos` in place of OpenCL's builtins. Take the group budget from the CPU's
     memory, as FlexibleFMM now does, and launch each batch's list sum over just the
     targets the batch touches. On GPUs, with groups,
     the list sum is at most 3.5% of a matvec (A6000, Float32, 10⁶ clustered points).
     It matters wherever the groups don't fit: Float64 at high orders (the A6000 at
     Stokes p10), and Metal, which also reports no memory.
   - **Conclusion:** no separate host path. KernelAbstractions on the CPU costs
     1.1–1.9 times the host on Linux and 0.9–1.3 times on the Mac in 3D. Each gap
     measured on the Mac has a cause GhostFMM's kernels can avoid. FlexibleFMM now
     uses Julia's elementary functions; of the other remedies, only the near field's
     loop has been tried (on KernelAbstractions 0.9).

   Scripts and logs are in `bench/method_comparison/` (`pocl_*`; the Mac's `mac_*`).
2. **Stresslets and pressure** fit the black box with one extra scalar Laplace
   expansion each, about +25% on the far field per expansion
   (`docs/notes/method_comparison.md`).
3. **High orders on clustered points:** from `p = 10` to 12 the black box's GEMM time
   quadruples (12 → 50 ms, H100, Float64) for a rank 1.5 times larger. The likely cause
   is projecting `p³` coefficients per box onto the bases. It was not investigated.
4. **Build time at high orders:** 42 s at `p = 14`. Further gains would come from
   using the symmetry classes in the deflated Gram, which needs a deflating basis
   exactly invariant under the group.
5. **Float64 on workstation GPUs** (A6000, RTX Blackwell) runs at 1/32 of Float32:
   26–37 times slower than an H100. High accuracy means data-center GPUs or the CPU.
6. **No planner for the particle FMM:** the user chooses `p` and points per leaf.
   A tolerance-driven choice, like the box code's, is missing.
7. **Backend gaps:**
   - Metal has no complex GEMM, so no Helmholtz there. The failure kills the process:
     FlexibleFMM's Metal `_batched_mul!` hands every element type to MPS, whose matrix
     product fails an assertion on ComplexF32 (`MPSMatrixMultiplication.mm`: "Input data
     type must be one of MPSDataTypeFloat32, …"; the 3D Helmholtz black box, bench.jl
     `device=metal`, the Mac at fbd432e). A method for real types only would leave
     complex matrices to the generic loop of `mul!`, or an error could be raised first.
   - The 2D Bessel functions call C libraries: Yukawa 2D's `besselk` (openspecfun),
     Helmholtz 2D's `besselj0`, `bessely0` and so on (libm). No GPU or POCL kernel can
     call C, so with the CPU through KernelAbstractions alone these two kernels have no
     CPU path until they are evaluated in Julia (Bessels.jl, for example).
   - AMD and Intel GPUs have never been run.

## Milestones

0. **Freeze FlexibleFMM:** the Metal check (the Mac agent), the merge of
   `boxcode-cuda` to `main`, and a tagged release for GhostFMM's tests.
1. **Measure the CPU through KernelAbstractions** against FlexibleFMM's host black
   box (open problem 1). This decides whether GhostFMM needs a host path. Done:
   POCL costs 1.1–1.9 times the host's time on Linux and 0.9–1.3 times on the Mac in
   3D, so no host path.
2. **The particle FMM core** on KernelAbstractions:
   - the ghost-cell tree, the black box operators and their compression, the passes
     with their transposed mode, the near field;
   - charges, dipoles and the Stokes densities without stresslets; potential and
     gradient, at targets and at sources; batched right-hand sides;
   - built-in and user kernels, 2D and 3D, on CUDA, Metal (Float32) and the CPU;
   - tested against FlexibleFMM and direct sums, and benchmarked against
     `docs/notes/method_comparison.md`.
3. **Differentiation:** the `frule`/`rrule` and `EnzymeRules` for densities,
   positions and kernel parameters; dual inputs split at the API; dot-product tests.
4. **The box code:** the 3D black box box code on devices, its tables and planner.
5. **Stokes complete:** stresslets and pressure, and the stresslet's adjoint output.
6. **High accuracy:** the GEMMs at `p ≥ 12`, the build, and a planner for the particle
   FMM.
