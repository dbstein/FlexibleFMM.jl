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
| Chebyshev tools, kernels, density types | `src/chebyshev.jl`, `src/kernels.jl`, `src/sources.jl` | Yukawa 2D's `besselk` does not compile for GPUs |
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

1. **The CPU through KernelAbstractions** runs at 0.7–1.4 times the threaded host's
   time on many-core Linux nodes (KernelAbstractions 0.10, whose CPU backend is POCL),
   after the fixes below in both paths. The Mac, which Metal.jl holds on
   KernelAbstractions 0.9 without local-memory tiles, is not yet measured. Setup:
   FlexibleFMM's black box, Float64, 10⁶ points, all cores, memory interleaved over
   the two sockets, `OPENBLAS_THREAD_TIMEOUT=4`; the best of 24 and 96 BLAS threads on
   the Genoa node (2× EPYC 9474F, 96 cores), 16 on the Icelake node (2× Xeon Platinum
   8362, 64 cores). Errors match to 1e-14 of `max|u|`.

   | case (points per leaf) | Genoa: host / KA | ratio | Icelake: host / KA | ratio |
   |---|---|---|---|---|
   | 3D Laplace p6, uniform (800) | 93 / 123 ms | 1.32 | 202 / 266 ms | 1.32 |
   | 3D Laplace p6, clustered (400) | 219 / 223 ms | 1.02 | 375 / 422 ms | 1.12 |
   | 3D Stokes p6, uniform (400) | 325 / 332 ms | 1.02 | 489 / 547 ms | 1.12 |
   | 3D Stokes p8, clustered (800) | 1728 / 1241 ms | 0.72 | | |
   | box code, `paper` to `many`, fixed plans | 0.049–1.85 / 0.052–2.19 s | 1.06–1.36 | 0.053–1.82 / 0.048–2.08 s | 0.84–1.24 |

   On 16 threads of ccblin013 (2× Xeon Gold 6244), before the fixes, KA took 1.1–1.9
   times the host's time (`logs/pocl_grid_ccblin013.log`), and on the Genoa node, before
   them, 0.85–1.32 times on the cases above (host 149, 496, 353, 2085 ms; KA 170, 420,
   466, 2396 ms; `logs/ka_cpu_parts_genoa_base.log`), the host's box code there 8 to 30
   times slower than at 48 threads.
   - **The batched GEMMs of the lists by offset** were the largest part of KA's gap: a
     loop of small GEMMs on BLAS's threads (316 slices of `107 × 107 × 96` at p = 6:
     24 ms on the Genoa node, 29 GFlop/s). On the CPU they now go over Julia threads
     with BLAS on one, where that keeps more cores busy (`_batched_mul!`): 1.3 ms.
   - **The lists' sums** scanned all targets with pairs in every batch, skipping the
     others' pairs; at Stokes p8 without sibling groups (542 batches) that was 113 of a
     138 s matvec. A batch's sums now launch over the targets with pairs in it only
     (`_bb_entries!`). FlexibleFMM's CPU backend also reports the machine's memory to the
     groups' budget, which kept that case's groups (138 → 7.8 s). On the A6000 neither
     change moved the black box by more than 3%.
   - **Free Julia tasks on many cores:** a threaded loop with free tasks (`:dynamic`)
     cost 12–18 ms at 95–96 threads of the Genoa node against 0.3–0.7 ms pinned
     (`:static`), but on the Icelake node 0.16 ms against 0.35–0.4 pinned
     (`logs/threads_overhead_*.log`). FlexibleFMM's loops now take the session's faster
     (`@_threads`, `docs/framework.md`): the host box code at 96 threads on the Genoa
     node 1.5 → 0.050 s (`paper` at tol 1e-4), the host's Laplace matvec above 141 → 93
     ms, and KA's batched GEMMs, which run on Julia threads, at Stokes p8 219 → 60 ms.
     POCL runs its kernels on threads of its own and never paid this.
   - **OpenBLAS's spinning threads:** after each call its threads spin for about 0.1 s
     and compete with the kernels and loops that follow; `OPENBLAS_THREAD_TIMEOUT=4`
     removes that (`docs/kifmm.md`). On the Genoa node it took KA's Laplace matvec
     149 → 128 ms at 24 BLAS threads, and made 96 BLAS threads, which the sibling
     groups' large GEMMs want (Stokes p8: 749 → 509 ms), no slower elsewhere.
   - **What remains:** the near field. POCL's leaf evaluation takes 1.2 times the host's
     time for Laplace and 1.7–1.9 times for Stokes (Genoa: 70 against 58 ms, 193–200
     against 105–111 ms). Its workgroup size and targets per work-item move it by 3–6%
     at best (`ka_cpu_leaf.jl`), and a work-item per target without local memory is
     slower. The likely cause is how POCL compiles the kernel's per-work-item state
     across its barriers, which was not investigated. Second, the large GEMMs of the
     sibling groups run on BLAS's threads, where the host spreads its translations over
     all cores: 24 BLAS threads leave cores idle.
   - **An earlier misreading:** single passes of the staged timer (`pocl_stages.jl`)
     put the S2M at 53 ms and the tensor M2M and L2L at 30–45 ms on the Genoa node; best
     of three passes they are 2, 0.1 and 0.6–0.9 ms. The single passes paid first-call
     costs, and those parts were never the gap.
   - **For GhostFMM:** small batched GEMMs over Julia threads and large ones to BLAS,
     each batch's sums over its touched targets, the groups' budget from the CPU's
     memory, the thread schedule measured per machine, `OPENBLAS_THREAD_TIMEOUT=4` on
     many-core nodes, and a look at the near-field kernel's code under POCL.
   - **Conclusion:** no separate host path. On many cores KernelAbstractions on the CPU
     is within 0.7–1.4 times the host, and the host needed fixes of its own to get
     there. The Mac's KernelAbstractions 0.9 numbers could still change this.

   Scripts and logs are in `bench/method_comparison/` (`pocl_*`, `ka_cpu_*`,
   `threads_*`).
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
   - Metal has no complex GEMM, so no Helmholtz there.
   - Yukawa 2D's `besselk` does not compile in GPU kernels.
   - AMD and Intel GPUs have never been run.

## Milestones

0. **FlexibleFMM as the reference:** the Metal check (the Mac agent), the merge of
   `boxcode-cuda` to `main`, and a tagged release for GhostFMM's tests. On hold
   (2026-12-12): FlexibleFMM is not frozen, and its work goes on on branches.
1. **Measure the CPU through KernelAbstractions** against FlexibleFMM's host black
   box (open problem 1). This decides whether GhostFMM needs a host path. Done on
   Linux (POCL: 0.7–1.4 times the host's time on 64 and 96 cores after fixes to both
   paths, 1.1–1.9 on 16 cores before them, so no host path); the Mac's
   KernelAbstractions 0.9 is pending.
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
