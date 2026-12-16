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

### BLAS's thread count passed down, not looked up

On the CPU the passes ask BLAS's thread count in two places. A product splits over Julia
threads only when BLAS has one thread. A threaded loop whose body calls BLAS holds BLAS
at one thread for the loop. libblastrampoline looks the libraries' threading functions up
by name at every `BLAS.get_num_threads` and `set_num_threads`: 32 µs a call on an M3 Max
with OpenBLAS, 131 µs with Accelerate, about 7 µs a hold and release on Linux. FlexibleFMM
asked at every product and held BLAS around every loop. An application of its host box
code then made 48 to 84 gets and 84 to 144 sets, and ran 1.1 to 5.3 times slower under
Accelerate. Its fix holds only in loops marked `@_threads blas` and asks once an
operation. The count lives in a scoped value, `@_blas_scope` in `src/util.jl`, because
the places that read it sit under interfaces already fixed (`apply!`, `m2m_apply!`,
`column_blocks`). A scoped value is state the signatures do not show. A lookup costs
about 30 ns. Each operation allocates a scope. Julia 1.10 has none, and there every call
asks.

GhostFMM should pass the count down from the start:
- **One context argument.** The execute calls take a CPU context: BLAS's thread count,
  asked once by the entry point or given by the caller. Every pass, product helper and
  threaded loop that decides by the count takes the context as an argument. Device
  backends carry no count: Metal and CUDA never ask.
- **A hold makes a new context.** BLAS is set to one thread and restored in one place,
  and the context passed below says 1, so a hold nested inside it costs nothing.
- **Hold at the coarsest valid scope.** Each hold still costs two calls. Hold once an
  application where the products run on Julia threads, not once a loop.
- **Two operations at once still race.** Operations on different tasks share BLAS's
  global count, and the context does not change that.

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
translations and a planner. Its black box box code runs in 2D and 3D, on the host and
on devices (`DeviceBoxCode` with the black box's compressed translations, by pairs of
parents on trees large enough, and tensor passes), and the planner chooses between it and the cube (its `p` and
cutoff too; calibrated on the A6000 in Float32 only).

**On a device the black box ties the cube** (`docs/boxcode.md`, "The black box in 3D").
A box code now compresses the black box's translations no finer than 0.3·`tol` (the
larger of that and the method's own cutoff, a hundredth of its interpolation error).
On an RTX A6000 in Float32, on the trees of the planner's plans, each at its fastest
`p` within the tolerance, the black box takes 0.87–1.14 times the cube's time over
seven cases (Laplace and the Stokeslet, 1e-3 to 1e-5); at the method's own cutoff it
took 1.05–1.26. The difference is in the translations: the near field is the same and
the leaf steps are small with either.

**At scale and at high accuracy it keeps up or pulls ahead:** 0.81–1.16 times the cube's
time on an RTX PRO 6000 Blackwell in Float32 (3–27 M values, 1e-3 and 1e-4), and
0.72–1.13 on an H100 in Float64 (1e-7 and 1e-9), where the cube's dense parent pairs
grow with its surface and the black box's compressed ranks follow the tolerance. With
the planner choosing each method's own plan on the H100 (2026-12-15, 1e-6 and 1e-8), the
black box took 0.54 of the cube's time for the Stokeslet at 1e-6, 0.86–0.90 on the
largest Laplace problem, and 1.05–1.3 on the small ones; it was refused below its
measured orders (`p = 12` for Laplace, floors of 1–3e-9 of `S`), where the cube reached
1e-10 (`docs/boxcode.md`, "At tight tolerances"). The Stokeslet measured to `p = 12`
(2026-12-15) took 0.58–0.74 of the cube's time at 1e-6 and 1e-7 (`p` 10 to 12, 3.6 to
118 M values), and is refused below 1.5e-8 of `S`, where the cube reaches 1e-8: the
black box's Stokeslet needs about two more `p` than the cube's for the same far field,
and past `p = 12` its operators (3.4 GB of upward and downward ones and 2.8 GB of
translations at `p = 12` in Float64) and its build (3.5 minutes on 8 cores, 2.4 times
the cube's) grow fast. For GhostFMM a Stokeslet past 1e-8 needs `p` of 13–14, so leaner
builds (the translations' SVDs on the device) and less memory per `p`.

**On the host it is slower:** 1.2–2.4 times the cube's time with the floor, because
the host's cube translates by FFTs on its surface lattice. The black box needs `p`
about one higher than the cube for the same error. **Through KernelAbstractions' CPU
backend** (POCL, Genoa and Icelake) the black box's device box code takes 0.85–1.27
times the host cube's time on the three largest of the seven cases and ties or beats
the cube's device box code there; on the smaller ones 1.3–2.5 times, where launches
and the threads' wake-ups weigh most. So a KernelAbstractions-only black box box code
is within reach of the host on a CPU for large problems. For GhostFMM:
- the black box's parent pairs on its compressed bases (done in FlexibleFMM,
  2026-12-14): a pair of colleague parents with children translates all their children
  at once, by its slot's block of the sibling groups' operator, so only the slots with
  children are multiplied. An application took 0.85–0.99 times the groups' time on the
  A6000 and the Blackwell in Float32 and 0.89–1.00 on the H100 in Float64, the
  translations 0.43–1.02 (`docs/boxcode.md`, "Parent pairs for the black box"). They
  need about 16 pairs per slot; smaller trees keep the groups and lists;
- equispaced interpolation nodes in place of Chebyshev ones, which make the
  translations convolutions that FFTs can apply (ScalFMM's uniform-interpolation kernel
  does this): for a CPU path, at the lower orders, where equispaced interpolation is
  well enough conditioned. They need one point more per dimension than Chebyshev nodes
  down to about 1e-6, two to about 1e-8, and stall below. On a GPU an FFT prototype tied
  the compressed translations, its products bound by L1 at 5–7 TFLOP/s on an A6000
  (`docs/boxcode.md`, "FFT translations on a device");
- the planner's black box (done in FlexibleFMM, 2026-12-14): its error as the
  interpolation's at `p` plus the compression's (about 2 times the cutoff), the
  cutoff a share of `tol`, its costs per `p` and cutoff. On the A6000 in Float32 it
  chose the black box in 8 of 13 bench cases, 1.1–2.1 times faster than the cube on
  the Stokes flows, and within 7% of the faster method throughout
  (`docs/boxcode.md`, "The black box in 3D").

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
  files) takes the black box in FlexibleFMM: its error tables
  (`bench/volume/error_model`) and its calibration (`calibrate_boxcode(method=:bb)`)
  carry over. A user kernel would need its far field and compression measured, or a
  rule from the black box's own error estimate.
- **Parent pairs in compressed coordinates:** the black box's translations go by
  parent pairs on its compressed bases in FlexibleFMM's device box code: per batch a
  gather, one strided-batched GEMM over the 26 slots and a per-target sum in a fixed
  order (`BBPairs`, `src/device_bbfmm.jl`). GhostFMM's particle FMM could use them
  too where its trees are dense enough; FlexibleFMM's particle plans still use the
  sibling groups.

## Open problems

From FlexibleFMM's measurements, in rough order of importance:

1. **The CPU through KernelAbstractions** (KernelAbstractions 0.10, whose CPU backend is
   POCL) runs at 0.7–1.4 times the threaded host's time on many-core Linux nodes, after
   the fixes below in both paths, and at 0.9–1.3 times on the Mac in 3D. Linux setup:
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
   | box code, `paper` to `many`, fixed plans (before the host's box code changes, below) | 0.049–1.85 / 0.052–2.19 s | 1.06–1.36 | 0.053–1.82 / 0.048–2.08 s | 0.84–1.24 |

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
     across its barriers, which was not investigated. **A CPU method closes it** (2026-12-15,
     `bench/method_comparison/ka_cpu_leaf_threads.jl`, `logs/ka_cpu_leaf_threads_*.log`):
     the kernel's own items (a leaf's targets 128 at a time, by cost) on Julia threads,
     each thread taking one item at a time from a shared counter and running the host's
     loops on the device's arrays (four targets at a time, sources in order under
     `@simd`, the sums reassociated; `_direct_range4`), at the black box's `p = 6`, 10⁶
     points, Float64:

     | | Genoa, 96 cores | Icelake, 64 cores |
     |---|---|---|
     | Laplace: POCL / threads / host | 70–98 / 45–66 / 57–91 ms | 174–252 / 115–175 / 166–275 ms |
     | Stokes: POCL / threads / host | 200–281 / 83–117 / 105–156 ms | 326–455 / 206–315 / 278–415 ms |

     That is 0.41–0.48 of POCL's time for Stokes on the Genoa node and 0.62–0.80
     elsewhere, and 0.62–0.92 of the host's own `evaluate_at_sources`, with the same
     results to 6e-15. Handing out contiguous chunks instead (`@threads :dynamic`) was
     2–3 times slower on clustered points, the items coming costliest first. The same items
     and data, so what POCL loses is in how it compiles the source loops (not checked:
     likely not vectorized across sources); GhostFMM's near field wants this CPU
     method, about 50 lines on the same data, as its box code does (below).

     **It is now FlexibleFMM's default on the CPU backend** (`_evaluate_leaves_threads!`,
     `src/device.jl`; `_CPU_LEAVES[] = false` restores the kernel), and on
     KernelAbstractions 0.9 it replaces the evaluation by targets. The whole matvec, 10⁶
     points, `p = 6`, `fast=true`, 400 and 800 points a leaf, uniform and clustered
     (`ka_cpu_leaves_matvec.sh`, `ka_cpu_leaves_ab.jl`, `logs/ka_cpu_leaves_*.log`), ms,
     host / KA with the CPU method / KA through POCL (on the Genoa node the black box's
     uniform Laplace cases from two reruns, below):

     | | Genoa, 96 threads | Icelake, 64 threads |
     |---|---|---|
     | Laplace, black box | 107–201 / 83–149 / 100–179 | 213–420 / 200–318 / 231–392 |
     | Laplace, cube | 91–220 / 134–248 / 177–283 | 238–494 / 261–409 / 327–510 |
     | Stokes, black box | 306–674 / 215–557 / 311–704 | 451–1009 / 364–678 / 478–871 |
     | Stokes, cube | 203–584 / 449–1150 / 631–1370 | 452–1284 / 639–1462 / 867–1730 |

     The CPU method takes 0.69–0.93 of POCL's matvec in 30 of the 32 cases and 0.72–0.89
     in the reruns of the other two, and alternating the two in one session (10 rounds,
     the best of each) gave 0.64–0.89 on the Genoa node and 0.79–0.85 on the Icelake one.
     The black box through KernelAbstractions now takes 0.63–0.95 of the host black box's
     time. Each at its best leaf size, it beats the host's fastest method everywhere but
     uniform Stokes on the Genoa node, where the host cube, with its FFT translations, is
     6% faster (203 against 215 ms). CPU timings on the Genoa node vary by up to 1.7 times
     between runs: the first run gave the KA black box 146 and 185 ms on the uniform
     Laplace cases, POCL 110 and 136, and two reruns 83–90 and 100–116.

     Second, the large GEMMs of the
     sibling groups run on BLAS's threads, where the host spreads its translations over
     all cores: 24 BLAS threads leave cores idle.
   - **An earlier misreading:** single passes of the staged timer (`pocl_stages.jl`)
     put the S2M at 53 ms and the tensor M2M and L2L at 30–45 ms on the Genoa node; best
     of three passes they are 2, 0.1 and 0.6–0.9 ms. The single passes paid first-call
     costs, and those parts were never the gap.
   - **POCL wants larger leaves:** its best was at 400–800 points per leaf, against
     200–400 on the host.

   **The box code fell behind, then caught up part of the way.** The host box code's
   products moved to Julia threads and its FFT translations to three thread regions a
   level (`docs/boxcode.md`, "On many-core x86 nodes"), which left the device box code
   on POCL at 1.5–5 times the host's time. Its own changes since (`docs/boxcode.md`, "On
   the CPU backend"): the near field's slots in one GEMM, products of `Matrix`es split
   over Julia threads with BLAS on one, parent-pair operators up to an eighth of the
   memory in Float64, and threaded zeroing. The rule's plans (`ka_boxcode.sh`; logs
   `logs/ka_boxcode_*.log` before, `logs/ka_boxcode_now_*.log` after), all cores, the
   device box code's time over the host's:

   | case | Genoa, 96 cores | Icelake, 64 cores | ccblin013, 16 cores |
   |---|---|---|---|
   | paper 1e-4 | 1.5 → 1.15 | 2.2 → 2.3 | 3.7 → 2.2 |
   | paper 1e-6 | 2.5 → 1.9 | 2.1 → 2.2 | 2.9 → 1.5 |
   | two 1e-4 | 2.1 → 1.3 | 2.1 → 1.7 | 3.3 → 1.6 |
   | two 1e-6 | 3.3 → 2.2 | 2.3 → 1.8 | 2.5 → 0.97 |
   | many 1e-4 | 3.8 → 1.6 | 2.3 → 1.4 | 2.6 → 1.5 |
   | many 1e-6 | 5.0 → 2.1 | 2.8 → 1.5 | 2.2 → 1.14 |

   The stages of the planned cases (`ka_boxcode_stages.jl` against
   `boxcode_stages.jl`), host / KA, in ms; KA's passes include its S2M and L2T:

   | stage | Genoa, many 1e-5 | Genoa, flow 1e-5 | Icelake, many 1e-5 | Icelake, flow 1e-5 |
   |---|---|---|---|---|
   | an application | 137 / 216 (602 before) | 131 / 216 (460) | 192 / 269 (500) | 168 / 207 (382) |
   | the up and down passes | 69 / 85 | 54 / 98 | 97 / 112 | 83 / 126 |
   | the near field | 58 / 102 | 61 / 87 | 79 / 138 | 62 / 87 |

   What is left (Genoa, `many 1e-5`, `logs/ka_boxcode_parts_now_genoa.log`):
   - **Translations:** the device box code translates between colleague parents by dense
     GEMMs (116 GFlop, 59 ms), the host's cube method by FFTs (its whole downward pass
     58 ms). GhostFMM's black box has no FFT translations, so its box code would compare
     differently.
   - **Products in an application run at half to two thirds of their rate alone**
     (`ka_cpu_gemm_context.jl`): caches left cold by the gathers and scatters cost
     10–40% (`ka_cpu_gemm_cold.jl`), and the threads' placement some. Pinning Julia's
     threads (`JULIA_EXCLUSIVE=1`) took 10% off both paths on the Genoa node and added
     10–25% to KA on the Icelake node (`logs/ka_cpu_pinning_*.log`).
   - **Launches with work** cost about 0.1 ms on the Genoa node and 0.2–0.4 ms on the
     Icelake node, where they are most of a small application (`paper 1e-3`: 16.6 ms
     against the host's 6.1).
   - **The near field's gathers and scatters:** 24 ms, against 58 for the host's whole
     near field.
   - **For GhostFMM:** a box code through KernelAbstractions alone is now within
     1.0–2.3 of a tuned host code on CPUs (1.2–2.0 on the planned cases other than the
     smallest). To close
     the rest it needs fewer launches (stages fused across classes and levels), a way
     to keep a product's operands in cache across the gather, product and scatter, and
     translations whose cost on a CPU competes with FFTs.
   - **A CPU method for the near field closes most of it** (2026-12-15;
     `DeviceBoxCode(…; host_near=true)`, `docs/boxcode.md`, "On the CPU backend"). The
     host box code's near field, run on the device box code's densities, takes 1.3 to
     17 times less than the device's through POCL: each Julia thread owns its target
     leaves and goes class by class with the symmetry classes' tables, in blocks of 32
     to 256 columns that stay in cache, BLAS on one thread. With it and the rest through
     KernelAbstractions an application took 0.92–1.24 times the host's on the Genoa node
     and 1.0–1.5 on the Icelake node, but for the smallest case on the Icelake node
     (1.5–2.1, its launches) and the Stokeslet at `p = 8` (up to 1.65, its translations).
     So GhostFMM's box code wants a CPU method of its near field: the host's arrangement
     on the same tables, plain Julia threads and BLAS, about 200 lines, with the
     symmetry classes' tables in place of a table per slot and child (22 tables against
     75 in 3D). The rest can stay KernelAbstractions.
   - **The same on the device's own lists and tables** (2026-12-15; `NearByThreads`,
     the CPU backend's default, `docs/boxcode.md`, "On the CPU backend"): tasks over the
     Julia threads, each a block of 128 to 256 items of one list (a colleague slot with
     only its colleagues that are leaves, so nothing padded; a class of pairs), gathered
     into the thread's buffer in cache and multiplied in one BLAS call, then a loop
     summing each target leaf's products into its column, the GPU kernels' tables,
     permutations and sums. In fresh runs an application took 0.84–0.92 times the host
     box code's on the Genoa node (94 threads pinned) and 0.92–1.07 on the Icelake node
     (62 pinned), and its near field 0.73–1.47 and 1.03–1.44 times the host's. So
     GhostFMM's box code needs no host arrangement and no symmetry-class tables of its own
     on the CPU: about 250 lines over the arrays its GPU kernels read.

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
       The Linux 2D measurements (`logs/pocl_grid_ccblin013.log`) predate both. The
       near field's kernel calls four other builtins: `fma` (`_sqnorm`, `_dot`),
       `sqrt` (the radial kernels), `fabs` and the integer `abs`. `fma` and `sqrt` run at the host's speed and match it bit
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
   - **For GhostFMM:** on the CPU, small batched GEMMs over Julia threads and large
     ones to BLAS, the host's inner loop for the near field, workgroups sized to the
     leaves, work dealt round-robin where a backend chunks statically, Julia's `log`,
     `exp` and `sincos` in place of OpenCL's builtins, each batch's list sum over just
     the targets it touches, the groups' budget from the CPU's memory, the thread
     schedule measured per machine, and `OPENBLAS_THREAD_TIMEOUT=4` on many-core nodes.
     On GPUs, with groups,
     the list sum is at most 3.5% of a matvec (A6000, Float32, 10⁶ clustered points).
     It matters wherever the groups don't fit: Float64 at high orders (the A6000 at
     Stokes p10), and Metal, which also reports no memory.
   - **Conclusion:** no separate host path for the particle FMM. KernelAbstractions on
     the CPU costs 0.7–1.4 times the host on many-core Linux nodes after fixes to both
     paths (1.1–1.9 on 16 cores before them), and 0.9–1.3 times on the Mac in 3D. The box
     code through KernelAbstractions costs 1.5–5 times the host's on Linux (above). Each gap measured on the
     Mac has a cause GhostFMM's kernels can avoid. FlexibleFMM now uses Julia's
     elementary functions; of the other remedies, only the near field's loop has been
     tried (on KernelAbstractions 0.9).

   Scripts and logs are in `bench/method_comparison/` (`pocl_*`, `ka_cpu_*`,
   `threads_*`; the Mac's `mac_*`).
2. **Stresslets and pressure** are in FlexibleFMM's black box (2026-12-14), as an
   extended kernel rather than extra Laplace expansions. The Stokeslet gets the
   point source's column and the pressure's row, `[G w·k; w·kᵀ 0]`. Both together
   cost up to 1.1 times a plain matvec on a GPU and 1.3–1.5 times on a CPU
   (`docs/bbfmm.md`). For GhostFMM the lesson is general: a density outside a kernel's
   source derivatives, or an output outside its target derivatives, is one more
   kernel column or row. Such a kernel is rectangular, its blocks scaled to scale
   alike, its symmetry classes and parity sectors taking the new components as
   scalars.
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
   box (open problem 1). This decides whether GhostFMM needs a host path. Done for the
   particle FMM: POCL costs 0.7–1.4 times the host's time on 64 and 96 cores after fixes
   to both paths (1.1–1.9 on 16 cores before them) and 0.9–1.3 times on the Mac in 3D,
   so no host path; with a CPU method for its near field (Julia threads on the same
   items) the black box takes 0.63–0.95 of the host black box's time on 64 and 96
   cores (0.50–0.90 since its passes hold BLAS and split their products). The box code
   through KernelAbstractions costs 1.0–2.3 times the host's on Linux (1.5–5 before its
   CPU changes), 0.9–1.7 with a CPU method for its near field but for the smallest case
   on the Icelake node, and 0.84–1.07 with its near field by threads on its own lists
   (`NearByThreads`; a core or two free, the threads pinned); what is left is in open
   problem 1.
2. **The particle FMM core** on KernelAbstractions:
   - the ghost-cell tree, the black box operators and their compression, the passes
     with their transposed mode, the near field;
   - charges, dipoles and the Stokes densities with stresslets (the extended
     kernel, open problem 2); potential, gradient and pressure, at targets and at
     sources; batched right-hand sides;
   - built-in and user kernels, 2D and 3D, on CUDA, Metal (Float32) and the CPU;
   - tested against FlexibleFMM and direct sums, and benchmarked against
     `docs/notes/method_comparison.md`.
3. **Differentiation:** the `frule`/`rrule` and `EnzymeRules` for densities,
   positions and kernel parameters; dual inputs split at the API; dot-product tests.
4. **The box code:** the black box box code on devices (in FlexibleFMM since
   2026-12-13, untuned), its tables for user kernels and a planner.
5. **Stokes complete:** the stresslet's adjoint output (stresslets and pressure come
   with milestone 2).
6. **High accuracy:** the GEMMs at `p ≥ 12`, the build, and a planner for the particle
   FMM.
