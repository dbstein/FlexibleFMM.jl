# The device box code on CUDA: how it was made faster, and what carries to Metal

For an agent working on the Metal path on the M3 Max. The work is on branch
`boxcode-cuda` (commit `e8ab492`, *Device box code on CUDA: cuBLAS, graphs,
translations by parent pairs*, plus a calibration change in `src/volume/calibrate.jl`
described in section 3). `docs/boxcode.md` ("Translations by parent pairs", "On CUDA")
has the reference account. This note covers the method, the evidence, and a
step-by-step plan for Metal. Nothing in it was run on Metal: every Metal statement
below is either read from Metal.jl's source or a hypothesis to measure.

## 1. What was wrong on CUDA

The device box code was written on Metal and ran unchanged on CUDA. An RTX PRO 6000
Blackwell was only 0.9 to 1.5 times as fast as an RTX A6000, a much weaker card. That
pointed to fixed costs, and the profile confirmed it. The application that was
profiled is the 60 Gaussians at `tol = 1e-5`: 1.2·10⁷ values, order 9, degree 11,
`p = 6`, 9 levels. On the A6000 it took 50 ms of wall time, and the device was busy
for 45.6 ms of it. The host spent the same 50 ms issuing calls. Three things stood out:

| finding | cost | cause |
|---|---|---|
| 1155 GEMMs per application, one per slice of the near field's batches | 18.5 ms of device time at 5.5 TFLOP/s | the generic `_batched_mul!` loops over slices on non-Metal backends |
| 2664 pool allocations and 2664 pageable host→device copies | 15 ms of host time, 1.3 ms of device time | CUDA.jl's `mul!` allocates and uploads α and β for every cuBLAS call |
| the M2L stage: class gathers and scatters around small GEMMs | 17.0 ms (8.2 ms of it gathers and scatters) | each child pair moves one multipole of `n = 152` values; the GEMMs have inner dimension `n` |

After those, the remaining cost was mostly launches: a few hundred to a few thousand
per application, each paid on the host.

## 2. How the work was done

The method transfers to Metal unchanged.

1. **Fix the plans.** The planner chooses order, degree, `p` and refinement from
   wisdom, so a code change can also change the plan. Record each case's
   `(q, n, p, refine_tol)` once and build every box code from them, with the
   bench's settings `min_level=3, max_level=20, threaded=true` (section 6 does this).
   Time with the bench's rule: best of at least 3 runs and 0.5 s, best of 3 rounds.
2. **Save references from the original code.** Serialize `u` for every case before
   changing anything, and compare every later version against it (`max|Δ|/max|u|`).
   In Float32 the differences stayed between 2.4e-7 and 1.1e-6.
3. **Profile one large case and one small case.** On CUDA, `CUDA.@profile` gives
   device busy time against wall time, launch counts, per-kernel time and the host
   API calls (allocations, copies). Large cases show where the arithmetic goes;
   small ones show the fixed costs.
4. **Time the stages one at a time**: io (the coefficient GEMMs, densities and far
   field), near, and passes, with M2L timed alone as well.
   `FlexibleFMM._device_stage_times(d, fv, 0.5; passes=true)` does this for any
   backend.
5. **Make one change, then re-measure** all five cases, compare with the references,
   and run the device tests on the CPU backend (`test_device_boxcode.jl`,
   `test_device_passes.jl`, `test_plan.jl`).
6. **Separate arithmetic error from method error.** Compare the Float32 device
   result with Float64 from the same plan, either on the device (CUDA) or on the
   host (Metal has no Float64).
7. **Re-plan.** The planner's device cost model (`src/volume/plan.jl`) prices the
   old stages until it is recalibrated, and it now counts the near field's GEMMs with
   the backend's chunk size.

Progress on the A6000, Float32, fixed plans, one application:

| case | before | round 1: cuBLAS calls, batched GEMM, graphs, no fills | round 2: M2L by parent pairs | round 3: larger near chunks |
|---|---|---|---|---|
| paper `1e-3` (q 13, n 16, p 6) | 1.20 ms | 0.62 | 0.50 | 0.50 |
| two `1e-3` (7, 8, 4) | 2.36 | 0.80 | 0.60 | 0.59 |
| two `1e-5` (10, 13, 8) | 5.19 | 3.81 | 2.85 | 2.73 |
| many `1e-3` (6, 8, 4) | 13.05 | 8.57 | 5.35 | 5.16 |
| many `1e-5` (9, 11, 6) | 50.3 | 33.0 | 22.9 | 21.1 |

On the Blackwell the final numbers are 0.26, 0.40, 1.40, 2.55 and 9.05 ms, 1.5 to
2.3 times the A6000. Of the 21 ms of many `1e-5` on the A6000, the near field now
takes 14 ms and the passes 7.7 ms (6.6 ms of that M2L).

## 3. The changes, and whether each applies to Metal

The hooks are in `src/device_passes.jl` (section "backend hooks") and
`src/volume/device_boxcode.jl`. The CUDA implementations are in
`ext/FlexibleFMMCUDAExt.jl`, which serves as the worked example. Metal overrides
belong in `ext/FlexibleFMMMetalExt.jl`.

| change | where | on Metal now | what to do on Metal |
|---|---|---|---|
| **M2L by parent pairs** (`BlockM2L`) | `src/volume/device_m2l.jl`, on by default on every backend | **active, never measured** | Measure speed and accuracy first (section 4, step 1). |
| **No waiting in mid-application**: `_device_passes!(…; sync=false)` in the box code path | `device_passes.jl`, `device_boxcode.jl` (`_volume_stages!`) | **active, never measured** | Check correctness: launches go to one task-local queue, so ordering should hold (step 1). |
| `_gemm!(C, A, B)`: one GEMM | default is `mul!`; CUDA calls `CUBLAS.gemm!` with α and β kept on the device | default `mul!` | Analogue: per-call object creation in Metal.jl's `mul!` (step 3). |
| `_batched_mul!`: the near field's batched slices | CUDA: `gemm_strided_batched!` | already one MPS call | Nothing to do. |
| `_gemm_reads_output(A)`: whether outputs must be zeroed before a GEMM | default `true`; CUDA `false` | `true` (Metal's GEMM reads C at β = 0) | Keep, unless a `_gemm!` override proves C is not read (step 3). |
| `_run_application!(stages, backend, runs, args)`: run one application's launches | default: run them; CUDA: capture a graph on the second call with the same arrays, then replay | runs directly | Analogue: one command buffer per application (step 4). |
| `_near_values(to)`: values gathered per near-field chunk | default `1 << 22`; CUDA `1 << 24` | default | Sweep it (step 5). |
| calibration times each stage through `_run_application!` | `src/volume/calibrate.jl`, `_device_stage_times` | direct | Nothing to do, unless step 4 adds a Metal `_run_application!`. |

### M2L by parent pairs, in brief

A box's far pairs are the children of its parent's colleagues that are not its
neighbours. So for each pair (P, Q) of colleague parents that both have children,
there is one update, `Pl[children of P] += B_O · M[children of Q]`. Here `B_O` is the
`8n × 8n` block matrix of child-to-child translations, with zero blocks where two
children are neighbours. By the cube's symmetries there is one operator per class of
offset (face, edge, corner). Each class is applied as gather (signed permutation),
one GEMM, then a target-owned scatter. This moves one seventh of the data of
per-child pairs and gives GEMMs with inner dimension `8n`:

| `p` | `n` | `8n` |
|---|---|---|
| 4 | 56 | 448 |
| 6 | 152 | 1216 |
| 8 | 296 | 2368 |

On CUDA, M2L went from 17.0 to 6.6 ms on many `1e-5`. On the CPU (POCL) backend, an
application of 3·10⁵ values went from 0.110 to 0.072 s.

The Metal-specific risk is accuracy. `docs/boxcode.md` records that Metal's GEMM sums
its inner dimension one term after another in Float32. On positive data the error at
K = 2304 was `3.4e-6` of `|A|·|B|`, against `6e-7` for short sums. Signed data hid
the effect. Multipoles are signed, so this may be harmless, but it must be measured.
On CUDA (blocked sums), Float32 against Float64 on many `1e-5` went from `1.45e-6` to
`1.99e-6` of `max|u|`. If Metal is clearly worse, there are two ways out:

- add a hook such as `_block_m2l_default(to)` that keeps the per-class path on Metal;
- split each block GEMM by source child into 8 slices of inner dimension `n`, as one
  MPS batched call, and add the 8 partial products in the scatter. This is how the
  near field already avoids long sums on Metal.

## 4. A plan for Metal, in order

**Step 0: set up.** Check out `boxcode-cuda`. Run
`julia --project=. -e 'using Pkg; Pkg.resolve()'`, and do the same in `bench/gpu`.
`Project.toml` gained `CUDA` as a weak dependency, and Manifests are gitignored. Then
run `julia --project=bench/gpu -t auto bench/gpu/metal_boxcode.jl`. It checks against
the host, recovery after a non-finite density, and memory; it is the existing Metal
correctness check, and both changes active on Metal must pass it.

**Step 1: measure the branch against `37dc94f` (main before it) with fixed plans.**
Run the script in section 6 on both commits. It falls back gracefully on the old
commit. It reports time and `|u32 − u64|/max|u|` against the host's Float64, with the
block M2L on and off. Then:

- The table below has the M3 Max's numbers from the planner's own plans (bench
  `plan=estimate`).
- Decide the block M2L default on Metal from speed and accuracy.
- Confirm that the mid-application syncs are not needed: results should be identical
  to the old commit's, up to the block M2L's rounding (compare with `blocks=off`).

| problem | `tol` | q | n | p | refine_tol | `N` | run, `37dc94f` |
|---|---|---|---|---|---|---|---|
| paper | `1e-3` | 8 | 10 | 6 | 6.2e-2 | 61,440 | 2.7 ms |
| two | `1e-3` | 10 | 13 | 4 | 5.5e-3 | 281,000 | 4.2 ms |
| two | `1e-5` | 13 | 16 | 8 | 3.6e-5 | 1,171,001 | 12.3 ms |
| many | `1e-3` | 8 | 10 | 4 | 4.7e-3 | 5,096,960 | 36.3 ms |
| many | `1e-5` | 10 | 13 | 6 | 5.6e-5 | 13,329,000 | 132.8 ms |

The refine_tol values are rounded from the bench output, so the trees may differ
slightly from the bench's. Use the same script on both commits.

The small cases are suspicious. Paper takes 2.7 ms for 6·10⁴ values (44 ns a value),
while many `1e-5` takes 10 ns a value. That points to fixed costs, as it did on CUDA.

**Step 2: find out whether an application is bound by the host.**
- The script prints the host's time to issue an application (`_volume_stages!`
  without waiting) next to the run time. It also prints the host cost per launch and
  per GEMM from tiny calls.
- On Metal, "issue ≈ run" is ambiguous. `newCommandQueue` allows only 64 uncompleted
  command buffers, and Metal.jl makes one per launch. The host therefore blocks once
  it is 64 launches ahead, whatever the cause.
- The definitive view is a trace: `Metal.@profile volume_potential!(u, d, fv)`
  (xctrace, opened in Instruments, Metal System Trace). Look at the command-buffer
  count per application and at GPU idle gaps between them.
- Multiply the per-launch cost by the launch count. If that is a large part of the
  run, steps 3 and 4 are worth doing.

**Step 3: make each GEMM cheaper on the host.** Read the installed Metal.jl's
`LinearAlgebra.generic_matmatmul!`. The comment at `src/device_passes.jl:549` says the
Mac's Metal.jl goes through MPSGraph.

In Metal.jl 1.2 (`lib/mps/matrix.jl`, `matmul!`), every call does the following, all
inside an autorelease pool:
- builds three `MPSMatrix` wrappers (with descriptors);
- builds a new `MPSMatrixMultiplication` (alloc + init + finalizer);
- makes a new command buffer;
- encodes and commits.

The box code's GEMMs have fixed operands and shapes per `DeviceBoxCode`. So a
`FlexibleFMM._gemm!(C::MtlMatrix, A::MtlMatrix, B::MtlMatrix)` override in
`ext/FlexibleFMMMetalExt.jl` can cache the kernel object by shape and the matrix
wrappers by buffer, offset and shape, then just encode and commit. This mirrors the
CUDA fix, which kept α and β on the device instead of re-uploading them per call.

If that path is `MPSMatrixMultiplication` with β = 0, check whether it reads C. The
non-finite-density case of `bench/gpu/metal_boxcode.jl` is the test. If C is not
read, `FlexibleFMM._gemm_reads_output(::MtlArray) = false` removes the fills
(7 μs each). Otherwise keep them.

**Step 4: one command buffer per application, the Metal analogue of a CUDA graph.**
Metal.jl's launch (`src/compiler/execution.jl`, `(kernel::HostKernel)(args...)`)
does this for every kernel:
- creates a command buffer and a compute encoder;
- allocates argument buffers;
- registers a completion handler (a Julia callback) that frees them;
- commits.

KernelAbstractions' Metal backend goes through that path. A `_run_application!`
override for `MetalBackend` could instead record an application into one command
buffer: an encoder per kernel, or one serial encoder; MPS encodes straight into the
command buffer between encoders. It would keep the argument buffers until completion
and commit once.

This means owning the kernel-launch path for the box code's kernels, so it is the
largest change here. Do it only if step 2 shows launches dominate.

Things to keep from the CUDA version:
- the replay key (array type, address, size, strides);
- the first-seen / second-seen logic;
- a direct fallback.

Metal also has indirect command buffers, which are recordable and replayable. MPS
cannot be encoded into them, so they fit less well.

**Step 5: tune the near-field chunk.** Try `DeviceBoxCode(…; near_chunk=k)` for `k`
from the default up to 4 to 8 times it, on many `1e-3` and `1e-5`. On CUDA, 4 times
the default gained 3 to 8%. If it helps on Metal, add
`FlexibleFMM._near_values(::Type{<:MtlArray}) = …` to the Metal extension. The
planner's counts follow automatically (`_device_counts(…, to)`).

**Step 6 (optional): merge the per-level leaf steps.** What remains per level is M2M,
L2L and the leaf GEMMs, and `docs/boxcode.md` names these as the floor of small trees
on Metal. For `Laplace3D` with the cube method these identities hold exactly (checked
on CUDA):
- folded `S2M[l] = (w_l/w_3)^3 · S2M[3]`;
- folded `L2T[l] = L2T[3]`;
- `s2m_nodes[l] == leaf_nodes[l]` at every level.

So the S2M and L2T steps of all levels could each be one GEMM, with a per-column
scale. M2M and L2L are recursions and stay per level. Check the identities for other
homogeneous kernels before relying on them.

**Step 7: recalibrate the shipped Metal wisdom.** `src/volume/boxcode_wisdom.toml` holds
the M3 Max's host and `MetalBackend` entries from 2026-12-08. Every change above makes
the Metal entry stale. On CUDA the stale wisdom predicted 2 to 6 times the real run
time.

1. Run `julia --project=. -t auto -O3 bench/volume/bench.jl device=metal calibrate=true wisdom=metal_f32_wisdom.toml problem=paper,two,many tol=1e-3,1e-5 plan=estimate`.
   This takes about 15 minutes, then benches the problems with the new wisdom.
2. Replace the `MetalBackend` entry of the shipped file with the new one, and update
   the file's header comment.

**Step 8: write it up.** Add the Metal results to `docs/boxcode.md` ("On a device"
has the Metal tables; "Translations by parent pairs" has a placeholder: "On Metal …
they are not measured yet"). The user asks to confirm before anything is staged or
committed.

## 5. Things learned the hard way

- **What a captured graph needs** (CUDA; the same would apply to a recorded Metal
  command buffer):
  - no `synchronize` inside the application;
  - no allocations or host↔device copies whose host memory may go away;
  - every buffer at a fixed address across calls;
  - no per-call scalars: kernel arguments are frozen at capture.

  The box code satisfies these through `_volume_stages!`. The persistent α/β constants
  were needed partly for this.
- **POCL compile times.** KernelAbstractions' CPU backend is POCL in KA 0.10, and each
  new kernel and element type compiles in seconds. `test_device_boxcode.jl` takes
  about 3.5 minutes alone and about 1 minute after the host tests have warmed up.
  That difference is compilation, not a regression.
- **Test failures that predate this work:**
  - `test_device_passes.jl`, "Yukawa 2D, circles": `besselk` will not compile on POCL.
  - `test_plan.jl`, two failures: KA 0.10 names its CPU backend "POCLBackend" where
    the tests expect "CPU".
- **`test_plan.jl` counts translations through `built_m2l`.** With parent pairs, the
  count is the operators' nonzero blocks times the pairs. It must equal the planner's
  child-pair count, which also checks that parent pairs cover exactly the child pairs.
- **Metal.jl's queue is task-local** (`global_queue` uses `task_local_storage`).
  Launches from different tasks are not ordered with respect to each other. Keep an
  application's launches on one task.
- **Metal has run at two speeds for seconds at a time.** That is why the bench takes
  the best of 3 rounds with a GC and a pause between them.

## 6. Script: fixed plans, block M2L on and off, accuracy, stages, issue time

Save it anywhere outside the repo. Run it with whichever environment loads Metal (the
user's bench runs used `--project=.`). On `37dc94f` it skips what that commit lacks.

```julia
# julia --project=. -t auto -O3 metal_diag.jl [cases=1,2,3,4,5] [blocks=both|on|off] [stages=true]
using FlexibleFMM, Metal, StaticArrays, Random, LinearAlgebra, Printf
import KernelAbstractions as KA

# the bench's 3D problems (bench/volume/bench.jl): f = -Δu of Gaussians u
struct Gaussians{V}; g::V; end
function (m::Gaussians)(x::Vararg{Real,D}) where {D}
    s = 0.0
    for (c, σ, a) in m.g
        r2 = sum(abs2, SVector(x) .- c)
        r2 < 40σ^2 && (s += a * (2D / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return s
end
function many3(n, seed)
    rng = MersenneTwister(seed)
    return Gaussians([(SVector{3}(0.3 .+ 0.4 .* rand(rng, 3)), 0.005 * 8^rand(rng), randn(rng)) for _ in 1:n])
end
function problem3(name)
    name == "paper" && return Gaussians([(SVector(0.5, 0.5, 0.5), 1 / sqrt(160), 1.0)])
    name == "two" && return Gaussians([(SVector(0.40, 0.45, 0.52), 0.06, 1.0), (SVector(0.62, 0.57, 0.44), 0.03, 0.7)])
    name == "many" && return many3(60, 1)
    error(name)
end

# the M3 Max's plans (bench plan=estimate with the shipped wisdom): problem, tol, order, degree, p, refine_tol
const PLANS = [("paper", 1e-3, 8, 10, 6, 6.2e-2), ("two", 1e-3, 10, 13, 4, 5.5e-3), ("two", 1e-5, 13, 16, 8, 3.6e-5),
               ("many", 1e-3, 8, 10, 4, 4.7e-3), ("many", 1e-5, 10, 13, 6, 5.6e-5)]

function steady(g; mintime=0.5, rounds=3)          # the bench's rule
    t = Inf
    for r in 1:rounds
        r > 1 && (GC.gc(); sleep(1))
        k, t0 = 0, time()
        while k < 3 || time() - t0 < mintime
            t = min(t, @elapsed g()); k += 1
        end
    end
    return t
end
# the host's time to make an application's launches, not waiting for the device
function issue_time(u, d, fv, be)
    t = Inf
    for _ in 1:10
        KA.synchronize(be)
        t0 = time_ns()
        FlexibleFMM._volume_stages!(u, d, fv, be)
        t = min(t, (time_ns() - t0) / 1e9)
        KA.synchronize(be)
    end
    return t
end

kv = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
cases = haskey(kv, "cases") ? parse.(Int, split(kv["cases"], ",")) : collect(eachindex(PLANS))
branch = hasfield(FlexibleFMM.DeviceBoxCode, :blocks)          # boxcode-cuda or later
blocks = !branch ? [nothing] : get(kv, "blocks", "both") == "both" ? [true, false] : [kv["blocks"] == "on"]

# the host's cost of a launch and of a small GEMM
x = Metal.zeros(Float32, 16); fill!(x, 1f0); Metal.synchronize()
tl = @elapsed (for _ in 1:2000; fill!(x, 1f0); end; Metal.synchronize())
A = Metal.rand(Float32, 64, 64); B = Metal.rand(Float32, 64, 64); C = similar(A)
mul!(C, A, B); Metal.synchronize()
tg = @elapsed (for _ in 1:2000; mul!(C, A, B); end; Metal.synchronize())
@printf("per launch (fill! of 16 values) %.1f μs, per GEMM (64×64) %.1f μs\n", 1e6tl / 2000, 1e6tg / 2000)

box = (zero(SVector{3,Float64}), 1.0)
for c in cases
    pname, tol, q, n, p, rt = PLANS[c]
    bc = BoxCode(CubeKernelIndependent{3}(Laplace3D(); p=p), problem3(pname); bbox=box, tol=tol, order=q, degree=n,
                 refine_tol=rt, min_level=3, max_level=20, threaded=true)
    u64 = volume_potential(bc)                                  # the host's, in Float64
    fv = MtlArray(Float32.(bc.density))
    be = KA.get_backend(fv)
    for b in blocks
        d = b === nothing ? DeviceBoxCode(bc, MtlArray; eltype=Float32) :
                            DeviceBoxCode(bc, MtlArray; eltype=Float32, block_m2l=b)
        u = similar(fv)
        volume_potential!(u, d, fv)
        t = steady(() -> volume_potential!(u, d, fv))
        err = maximum(abs.(Array(u) .- u64)) / maximum(abs.(u64))
        @printf("%-5s %.0e q %2d n %2d p %d | N %9d | blocks %-5s | run %8.3f ms | %7.1f M/s | |u32-u64|/max|u| %.2e\n",
                pname, tol, q, n, p, length(u64), something(b, "-"), 1e3t, length(u64) / t / 1e6, err)
        if branch && get(kv, "stages", "true") == "true"
            st = FlexibleFMM._device_stage_times(d, fv, 0.5; passes=true)
            ti = issue_time(u, d, fv, be)
            @printf("      stages: io %.3f near %.3f passes %.3f, sum %.3f ms (all %.3f) | issue %.3f ms\n",
                    1e3st["io"], 1e3st["near"], 1e3st["passes"], 1e3(st["io"] + st["near"] + st["passes"]),
                    1e3st["all"], 1e3ti)
        end
        d = nothing; GC.gc()
    end
end
```

Reading the output:
- **Block M2L on against off** gives the speed and accuracy decision for Metal.
  `|u32−u64|/max|u|` was between 0.6e-6 and 2e-6 on CUDA.
- **The stage sum against `all`** shows how much the application loses between
  stages. On CUDA, timed directly, the sum was 0.97 to 1.15 times `all`, highest on
  the small trees.
- **The issue time against the run**, together with the per-launch cost and a trace,
  shows how much is host-bound (step 2).

## 7. The particle FMM (`DevicePlan`) on CUDA, and Metal

A second round made the particle matvec 2.7–3.1× faster on CUDA (`bench/bench.jl
dim=3 N=1000000 ppl=800 kernel=laplace device=cuda precision=float32 tree=device
fast=true`; on the Blackwell 17.7 / 18.1 / 34.1 ms → 6.2 / 5.9 / 12.4 ms for
uniform / circle / clustered). `docs/framework.md` (the GPU item of "Where extensions
plug in") lists the changes and their measurements. All of them are
KernelAbstractions code that Metal runs too, except two that live in the CUDA
extension: the hardware `rsqrt.approx` for the fast-math kernels and chunks of 16384
pairs (`_m2l_chunk`; Metal keeps 4096). None was run on Metal.

What to check on the M3 Max, against the commit before this round:
- **The bench above with `device=metal`**: the matvec, and `vs direct` (CUDA:
  4.9e-6 / 2.3e-6 / 6.8e-6).
- **Parent pairs** (`BlockM2L` in a particle plan, on for the cube method with a
  homogeneous kernel; `DevicePlan(…; block_m2l=false)` turns them off): their GEMMs
  have an inner dimension of 2368 at `p = 8`, so the accuracy concern of section 3
  applies here too. Compare `vs direct` with them on and off.
- **The leaf evaluation** (`_evaluate_leaves!`, `src/device.jl`): workgroups of
  `_LEAF_WG = 32` work-items with `_LEAF_TPT = 4` targets each, staging tuples in
  `@localmem` between `@synchronize`s. These sizes were tuned on NVIDIA GPUs; sweep
  both on Metal. The old kernel,
  `evaluate_at_sources!`, is still there for comparison.
- **The fast inverse square root**: the Metal extension has no override of
  `_rinv(::FastMath, ::Float32)`, so the kernel computes `@fastmath 1 / sqrt(r2)`.
  Check whether the compiled loop uses `rsqrt`. If not, an override in
  `ext/FlexibleFMMMetalExt.jl` (as in the CUDA extension) may help.
- **Behaviour change**: `device_matvec!` now skips the translations to leaves
  without points and leaves a NaN in their locals. For `evaluate!` at other targets
  afterwards, pass `empty_leaves=true` (or call `device_build_expansions!`).

## 8. The planner for `Stokeslet3D`, and what Metal needs

`plan_boxcode` (and the bench's `plan=estimate`) now plans `Stokeslet3D` as well as
`Laplace3D`. Before, it refused the Stokeslet, and a Stokes box code took the
default rule. `docs/boxcode.md` ("The planner") has the model and the A6000's
results. On the bench's flows the planner was 1.1–1.8× faster than the rule and
within `tol`, where the rule went over it in four of six cases. In short:

- **Error tables** (`_PLAN_KAPPA_STOKES`, `_PLAN_FAR_STOKES`, `_PLAN_RHO32_STOKES` in
  `src/volume/plan.jl`; scripts, logs and a README in `bench/volume/error_model/`):
  - κ and far were measured on the host and hold for any device.
  - ρ, the Float32 rounding, was measured on CUDA only, and it grows with `p`: 2e-6
    to 7.5e-6 of `max|u|` at `p ≤ 6`, 3.65e-5 at `p = 8`.
- **Wisdom** is now per kernel (a `kernel` key in the TOML; files without one are
  read as Laplace's). Metal has no Stokeslet wisdom, so the planner takes the
  shipped Metal Laplace wisdom scaled to three components, with a warning. On CUDA
  that scaling predicted 0.65–1.36 of the measured times (median 1.12), against
  0.86–1.09 with the Stokeslet's own.
- **Values ↔ coefficients** with a total-degree basis now go per component: the box
  code's `A` and `V` are `I_C ⊗ A₁`, so the device keeps `A₁` and multiplies the
  columns reshaped (`_to_coefficients!`, `_to_values!` in
  `src/volume/device_boxcode.jl`). Laplace is unchanged, and the Stokeslet does a
  third of the work. These reshapes are of whole `MtlArray`s; check that Metal's
  `_gemm!` takes them without a copy.
- **The parent-pair cap stays 512 MB.** The Stokeslet's parent-pair operators at
  `p = 8` take 607 MB in Float32, so they are off. With the cap raised they ran
  1.4× faster on CUDA but tripled the far field's rounding. Metal sums GEMMs
  differently (section 3), so don't raise the cap there without measuring.

What to do on the M3 Max:
1. **Measure ρ on Metal**:
   ```
   julia --project=bench/gpu -t auto bench/volume/error_model/rho32.jl device=metal log=bench/volume/error_model/logs/rho32_stokes_metal.log
   ```
   It took about an hour on the A6000. If Metal's ρ is larger at any `(q, p)`, the
   table should take the larger of the two, since it serves every device.
2. **Calibrate the Stokeslet on Metal**:
   `calibrate_boxcode(kernel=Stokeslet3D(), device=MtlArray, eltype=Float32)`
   (41 minutes on the A6000). Then consider shipping it in
   `src/volume/boxcode_wisdom.toml` beside the Laplace entries (with a
   `kernel = "Stokeslet3D"` line).
3. **Bench** `problem=flow,flowmany tol=1e-3,1e-4 plan=rule,estimate` before and
   after step 2. Check that the predicted run times match the measured ones.

## 9. The black box on a device (`BlackBox`, 2D and 3D), and what Metal needs

The particle FMM's black box now runs on devices (`src/device_bbfmm.jl`; the
method, its numbers and its timings are in `docs/bbfmm.md`). It was written and
measured on CUDA (an A6000 and a Blackwell) and on KernelAbstractions' CPU backend;
nothing ran on Metal. What is new on a device, and what to check on the M3 Max:

- **The compressed translations (`BBCompressedM2L`).** The multipoles compressed
  and the sums expanded by one GEMM each; the dense sibling groups by one GEMM per
  chunk of groups (`2^D·ru × (3^D − 1)·2^D·rv`, 76 MB in Float32 at `p = 6`, 230 MB
  at `p = 8`); the other pairs by offset in **one strided-batched GEMM per batch**
  (`_batched_mul!`, the 316 offsets' operators as one `ru × rv × k` array). On
  Metal, `_batched_mul!` is a loop of GEMMs, one per slice: 316 GEMMs per batch,
  which is the launch storm this design removed on CUDA (12 of 17 ms on a sphere).
  Check whether Metal.jl's MPS batched matmul (`MPSMatrixMultiplication` with a
  batch) or an MPSGraph batched matmul can take `_batched_mul!` there; the box code
  keeps its slices on Metal for accuracy (section 3), which matters less here
  (inner dimensions of 50–190).
- **Metal reads GEMM outputs** (`_gemm_reads_output`): `_zero_gemm_outputs!`
  zeroes `Mt`, `Lt`, `Yg` and `Y` each application there, about 200 MB at `p = 8`
  on a clustered million points. Only the padding columns of `Y` and the unused
  columns of `Yg` need it; consider zeroing those alone.
- **The batch shapes**: a batch is `lb` columns per offset (`_pad_cols` of the
  most pairs of an offset, at most `2^25` entries over the batch) and a prefix of
  the offsets, so the GEMM shapes vary with the tree. MPSGraph keeps a graph per
  shape (section 5); watch the memory over many trees.
- **The tensor-product passes** (`_bb_m2m_kernel!`, `_bb_l2l_kernel!`) use
  `@localmem` (`6p³` entries in 3D) and `@synchronize`; with KernelAbstractions
  0.9's CPU backend (`_local_tiles` false) the dense GEMMs run instead, as they
  will on Metal if its local memory refuses. The 48 KiB guard is CUDA's; Metal's
  threadgroup memory is 32 KiB, so `p = 8` in Float32 (12 KiB) fits, `p = 8` in
  Float64 does not matter (Metal has no Float64).
- **Complex** (Helmholtz): no complex GEMM on Metal, as for the other methods.
- **The groups' operators** take up to 2 GiB (`_BB_GROUP_BYTES`): the Stokeslet at
  `p = 8` needs 1.5 GB of them, and without them ran 1.5–1.8 times slower on CUDA.
  On unified memory that is the machine's RAM; lower it if a smaller Mac runs out.
  Which parents go as groups depends on the points (`_BB_GROUP_FILL`, 0.4): on a
  sphere none do.
- **The host's operator build**: the compression takes its bases from the Gram
  matrices for cutoffs of `1e-8` and above (3D Laplace `p = 8` 0.5 s, the
  Stokeslet `p = 8` 3.9 s), from a blocked QR below (20–30 times slower). The M3
  Max's Accelerate may differ.

What to run: `bench/bench.jl dim=3 N=1000000 ppl=800 kernel=laplace device=metal
precision=float32 tree=device fast=true` with `method=bb:4,bb:6,bb:8` against
`method=cube:8`, the same with `kernel=stokes`, and `kernel=odd method=bb:4,bb:6,bb:8`
(a smooth user kernel no other method covers; drop `fast=true`), and the device black
box tests of `test/test_device_passes.jl`. The CUDA numbers to compare with are in
`docs/bbfmm.md`.

## 10. GhostFMM, and the CPU through KernelAbstractions on the Mac

FlexibleFMM stops growing here. New work goes into a new package, GhostFMM.jl: the
black box only, written for KernelAbstractions, devices first, the CPU through
KernelAbstractions' CPU backend. The design, what carries over and the milestones are
in `docs/notes/ghostfmm_design.md`.

Before the pull request of `boxcode-cuda` into `main`, which freezes FlexibleFMM:
- the Metal checks of sections 7–9: the particle FMM's parent pairs, the Stokes
  planner, and the black box on Metal;
- the test suite on the Mac.

**The measurement that decides whether GhostFMM needs a host path.** GhostFMM would
reach the CPU only through KernelAbstractions. Nobody has measured that path against
FlexibleFMM's threaded host black box. On the Mac the CPU backend is
KernelAbstractions 0.9's, pinned there by Metal.jl. It runs on Julia threads and
cannot build the kernels that use local memory (`_local_tiles` is false), so it runs
the older kernels.

The same comparison under KernelAbstractions 0.10, whose CPU backend is POCL, is
being run on ccblin013. Its results will go into `docs/notes/ghostfmm_design.md`,
open problem 1.

Run both paths with the same thread count, the performance cores, and the same
points, `p` and `ppl`, in Float64. Pass the same `-t` and `cores=` to both runs. Take
each path's best `ppl`, since their optima differ:

```
for ppl in 100 200 400 800; do
  julia --project=. -t 12 bench/bench.jl dim=3 N=1000000 ppl=$ppl kernel=laplace,stokes \
      method=bb:6,bb:8 dist=uniform,clustered cores=12                     # the threaded host
  julia --project=. -t 12 bench/bench.jl dim=3 N=1000000 ppl=$ppl kernel=laplace,stokes \
      method=bb:6,bb:8 dist=uniform,clustered cores=12 device=ka_cpu      # KernelAbstractions' CPU backend
done
julia --project=. -t 12 bench/bench.jl dim=2 N=1000000 ppl=200 kernel=laplace method=bb:12 \
    dist=uniform,clustered cores=12 [device=ka_cpu]                       # 2D, both ways
```

For the box code, a fixed plan, both ways (cube method):

```
julia --project=. -t 12 bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=cpu
julia --project=. -t 12 bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=ka_cpu
```

**What to report:**
- the matvec times of the two paths, each at its best `ppl`;
- the KernelAbstractions rows' error against direct sums (the host rows print none,
  so the error is to match at the same `p`);
- the plan or tree times;
- the same black box on Metal in Float32 as a reference
  (`device=metal precision=float32 tree=device`).

**Why the host and KA rows are not like for like:** FlexibleFMM's host black box still
does its M2M and L2L as dense GEMMs, while the device path uses tensor products. The
host numbers are what exists today, not the best a host path could do.

## 11. The host box code on many-core x86 (`ka-cpu-perf`), and what the Mac sees

On the cluster's Genoa (96 cores) and Icelake (64 cores) nodes the host box code ran
at a tenth of the M3 Max's rate per core. Three changes made it 1.5 to 4.8 times
faster there (`docs/boxcode.md`, "On many-core x86 nodes"):

- **Products by threads** (`src/volume/boxcode.jl`): each leaf stage's GEMMs run
  single-threaded on Julia threads, each over its own columns, with BLAS at one
  thread for the whole application. **Off under Accelerate** (`_blas_accelerate()`),
  so the Mac's box code keeps its products as they were. With OpenBLAS on the Mac
  (no `use_accelerate()`) the new path is on.
- **The spectral M2L in three thread regions a level** (`src/operators/spectral_m2l.jl`):
  it used to be seven. **This one applies on the Mac too.** It gives the same results
  to the printed digits.
- **M2M, L2L and the pseudo-inverse transforms split over Julia threads**
  (`_mul_blocks!`, `src/operators/interface.jl` and `ki_common.jl`): only when BLAS
  has one thread, and never under Accelerate.

The benches' per-core rates now divide by the machine's cores (`physical_cores()` in
`bench/common.jl`): all of `Sys.CPU_THREADS` on Apple silicon, so the Mac's printed
per-core rates halve from what they were. The rates per second are unchanged.

**What to check on the Mac:**
- the box code bench, with Accelerate as before, against the numbers the user had:
  `julia --project=. -t auto -O3 bench/volume/bench.jl problem=paper,two,many,flow tol=1e-3,1e-5 fast=true plan=estimate`.
  Only the M2L changed under Accelerate, so a change of more than a few percent is
  the M2L's: say which way, with `bench/method_comparison/boxcode_stages.jl`'s
  "down" column if it moved;
- the same with OpenBLAS (`FLEXIBLEFMM_PRODUCTS=threads` and `=blas`), to see whether
  products by threads help or hurt on 12 cores;
- `test/test_boxcode.jl`, which checks the two paths against each other.

## 12. The device box code on the CPU backend (`ka-cpu-perf`), and what reaches Metal

On the Linux nodes the device box code through KernelAbstractions' CPU backend (POCL)
went from 1.5–5 to 1.0–2.3 times the host's time on the rule's plans
(`docs/boxcode.md`, "On the CPU backend"). What changed, and where it applies:

- **The near field's slots in one GEMM** (`_near_concatenated`,
  `src/volume/device_boxcode.jl`): a column's colleague (or child) slots gathered one
  after another and one GEMM over them, in place of a batch of one GEMM per slot. On
  for `CPU` (both KernelAbstractions 0.9's backend on the Mac and 0.10's POCL) and
  for CUDA (`ext/FlexibleFMMCUDAExt.jl`: 0–15% faster on an RTX A6000, the same
  errors). **Off on Metal**, for the reason in section 3: Metal's GEMM sums the
  inner dimension a term at a time in Float32, and the stack's is `3^D·nq`.
- **The CPU's near chunks are 2^25 gathered values** (`_near_values(::typeof(identity))`),
  8 times the default. Metal keeps 2^22.
- **Products of `Matrix`es split over Julia threads** with BLAS on one (`_gemm!`,
  `_split_gemm!` in `src/device_passes.jl`). **Off under Accelerate** (the host's
  switch, `_host_by_threads`), and only for `Matrix`, so neither Metal nor the Mac's
  CPU backend with Accelerate sees it.
- **The parent-pair cap** is an eighth of the memory on the CPU in Float64
  (`_block_m2l_cap`, `src/volume/device_m2l.jl`); 512 MB elsewhere, Metal included.
- **Threaded zeroing** of the CPU's buffers (`_zero!`); a `fill!` on other arrays.

**What to check on the Mac:**
- the device box code on the CPU backend (KernelAbstractions 0.9) against the host,
  with Accelerate: `julia --project=. -t auto bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=ka_cpu`
  and the same with `device=cpu`. The concatenated layout and the longer chunks
  apply there; report the times next to the `ka_boxcode_now_*.log` ratios;
- `test/test_device_boxcode.jl` on the CPU backend (it covers the concatenated
  gathers, with chunks cut short);
- Metal's box code bench is unchanged by this section; a run that moves more than the
  usual noise points at something here, so say which stage.

## 13. The black box in the device box code (`ka-cpu-perf`)

`DeviceBoxCode` now takes a box code of `BlackBox(K; p)`, in 2D and 3D
(`src/volume/device_boxcode.jl`): the plan's compressed black box translations and
tensor M2M/L2L, with the box code's own leaf steps. Its device data take the device's
lower precision (`_device_far` with a `real` type, `src/device_bbfmm.jl`), so a
Float64 box code runs in Float32 on Metal. `DeviceBoxCode(…; cut)` sets the compressed
translations' cutoff for the cube's `compress=true`; the black box's is its own `tol`
(`BlackBox(K; p, tol=0.3e-5)` for a box code at 1e-5).

On an RTX A6000 in Float32 it ties the cube: 0.91–1.13 times its time at the same error
with the cutoff from `tol`, 1.05–1.26 at the default (`docs/boxcode.md`, "The black box
in 3D"). Nothing in it is CUDA-specific; Metal has never run it.

**What to check on the Mac:**
- `test/test_device_boxcode.jl`, whose new test set checks the black box against the
  host on the CPU backend (2D, 3D, a degree, the Stokeslet, Float32 on the device);
- on Metal, `bench/method_comparison/boxcode_bb_cut.jl` needs CUDA; its loop with
  `MtlArray` in place of `CUDA.cu` gives the same comparison. Metal's batched near field
  and its 64-buffer queue (section 3) are the same for both methods, so the
  translations decide: the black box's sibling groups are fewer and larger GEMMs than
  the cube's parent pairs, which may favour it on Metal.

## 14. The black box's stresslets and pressure (`ka-cpu-perf`)

`BlackBox(K; p, stresslets=true, pressure=true)` takes stresslet densities and gives the
pressure, for `Stokeslet2D` and `Stokeslet3D`, on the host and on a device
(`docs/bbfmm.md`, "Stresslets and pressure"). Its far field interpolates an extended
Stokeslet with one more column (a point source, for the stresslets' flux) or one more row
(the pressure), so a multipole has D+1 components with `stresslets` and a local D+1 with
`pressure`. `StokesFMMPlan(…; method=:bb)` turns both on by default.

**What changed in the device code** (`src/device_bbfmm.jl`):
- `DeviceChebyshev{P,nc,X}` carries the extension in `X` (bit 1 the column, bit 2 the
  row); `_cheb_nin`/`_cheb_nout` give the multipole and local component counts.
- The S2M kernel writes `nc + (X & 1)` components; the near field and the leaf
  evaluations are unchanged.
- The tensor M2M and L2L kernels take `Val(nk)`, the kernel's own component count: the
  extra component is halved per level (its scale is the box width), so they fold
  `α/2` into it where the others take `α`.
- On a device the extensions need the compressed translations (`tol ≠ 0`, the default)
  and the class lists; otherwise `device_passes` throws an `ArgumentError`.

On the A6000 in Float32 the extensions cost 1–11% of a matvec at p = 4–6 (the
translations' ranks grow by about 18% at both); stresslets cost more in the near field
(31.6 against 23.0 ms at p = 6, 10⁶ uniform points). CUDA in Float64 matches the host to
1e-13 in 3D. Nothing in it is CUDA-specific; Metal has never run it.

**What to check on the Mac:**
- `test/test_device_passes.jl`'s three new black box rows (3D with both, 3D with
  stresslets only, 2D with both) and the pressure block after them, on the CPU backend
  and on Metal;
- `bench/method_comparison/bb_stokes_ext.jl` with `MtlArray` in place of `cu`/`CuArray`
  (its `mover`), for Metal's cost of the extensions.

## 15. A planner for the black box, and Float32's near field (`ka-cpu-perf`)

**The planner chooses between the cube and the black box** (`plan_boxcode(…;
methods)`, `docs/boxcode.md`, "The black box in 3D"). The black box's error model (its far field
by `p`, its compression, its Float32 rounding) is in `src/volume/plan.jl`
(`_PLAN_FAR_BB`, …), measured by `bench/volume/error_model/far_bb.jl` and `rho32.jl
method=bb` (their README). Its costs per `p` and compression cutoff are added to a
session's wisdom by `calibrate_boxcode(method=:bb)`, after the cube's (its basis costs,
the near field and the densities, are the cube's). Without them the planner plans the
cube alone, as before; the shipped wisdom has none. On the A6000 in Float32, with both,
it took the black box in 8 of 13 bench cases, within 7% of the faster method
throughout, and 1.1–2.1 times faster than the cube on the Stokes flows; every plan
was within `tol`.

**Float32's near field keeps its slots on every backend.** On CUDA and the CPU the
near field had summed its 3^D slots in one GEMM (`_near_concatenated`) in any
precision. In Float32 that rounded the near field 10 to 15 times more in the tensor
basis (cuBLAS: 1.0e-5 of max|u| at order 8, against 7e-7 per slot), above the
planner's ρ. `_near_concatenated(backend, T)` now concatenates in Float64 only. Metal
never concatenated, so its numbers are unchanged; the Mac's CPU backend in Float32
now runs per slot.

**What to check on the Mac:**
- `test/test_plan.jl` (its black box testsets: the costs, the wisdom on disk, the
  calibration on the CPU, the planner on the host);
- Metal's black box costs: `calibrate_boxcode(device=MtlArray, eltype=Float32,
  method=:bb)` after importing or calibrating the cube's (on the A6000: 13.5 minutes for
  Laplace, 37.5 for the Stokeslet);
- Metal's black box rounding: `bench/volume/error_model/rho32.jl device=metal
  kernel=laplace method=bb btol=1e-6 orders=6:12 ps=4,6,8` (and `kernel=stokes
  orders=6,8,10,12`), against the A6000's tables in `plan.jl`; the planner takes the
  larger where they differ;
- then `bench/volume/bench.jl device=metal … plan=estimate:cube,estimate:bb,estimate`.

## 16. The black box's translations by parent pairs (`ka-cpu-perf`)

**On a device the black box's box code translates by pairs of parents** (`BBPairs`
in `src/device_bbfmm.jl`; `docs/boxcode.md`, "Parent pairs for the black box"). A
pair is a parent P and a colleague Q, both with children; Q's 8 children's compressed
multipoles go to P's 8 children's compressed locals in one product, by the operator of
Q's slot around P: the slot's block of the sibling groups' wide operator, so no new
operators. Per batch: a gather of the source blocks (`_bb_pair_gather!`), one
`_batched_mul!` over the 26 slots (MPS's batched GEMM on Metal), and a per-target sum
of its slots in a fixed order (`_bb_pair_sum!`, no atomics). It's the default of
`DeviceBoxCode` (`pairs=true`) where every level part has about 16 pairs per slot
(`_BB_PAIR_MIN`); smaller trees, and `pairs=false`, keep the sibling groups and lists.
The cube's compressed translations (`compress=true`) take the same path. The particle
FMM's plans don't use it.

On CUDA an application took 0.85–0.99 times the groups' time (A6000 and Blackwell,
Float32) and 0.89–1.00 on an H100 in Float64; on the CPU backend the tests agree with
the host to 1e-12.

**What to check on the Mac:**
- `test/test_device_boxcode.jl` on the CPU backend (its new testsets force the pairs
  both ways with `_BB_PAIR_MIN`, and a small batch width with `_BB_PAIR_LB`);
- on Metal, the black box device box code against the host, with the pairs forced
  (`FlexibleFMM._BB_PAIR_MIN[] = 0`) and off (`pairs=false`): Float32 within 1e-5 of
  `max|u|`;
- `bench/method_comparison/bb_pairs_vs_groups.jl` with `device=metal` (it's written
  for CUDA: swap `CUDA.cu`/`CuArray` for Metal's and the CUDA graph timing for plain
  synchronized runs). Metal's batched GEMM is the open question: if it is slow at
  these shapes (`8ru × 8rv` by `8rv × lb`, 26 in a batch, `lb` up to 128 or a multiple
  of it), set `pairs=false` as Metal's default.

## 17. The host's near field in the device box code on the CPU backend (`ka-cpu-perf`)

`DeviceBoxCode(bc; host_near=true)` runs the host box code's near field (`_near!`) on
the device box code's densities in place of the device's, on the CPU backend in
Float64 only (`docs/boxcode.md`, "On the CPU backend"). It's off by default: it's the
measurement for GhostFMM's question of what a CPU method of the near field gains,
and most of the device box code's tests run on the CPU backend, where they test the
device's near field. On 96 Genoa cores and 64 Icelake cores the near field took 1.3 to
17 times less than the device's through POCL, and an application 0.9–2.1 times the
host box code's time (1.2–8 with the device's).

**What to check on the Mac:** `bench/method_comparison/ka_near_host.jl` on the Mac's
CPU backend (POCL under KernelAbstractions 0.10, with Metal.jl 1.12.1 or later), with
OpenBLAS and with Accelerate, where the host's near field takes its per-piece path
(BLAS's threads on the matrix units) instead of its threads.

## 18. The particle FMM's self evaluation on Julia threads on the CPU backend (`ka-cpu-perf`)

On the CPU backend the device particle FMM's self evaluation (near field and far field
at the sources) no longer goes through the kernel by tiles: `_evaluate_leaves!` runs the
same work items (`_eval_items`: a leaf's targets 128 at a time, costliest first) on Julia
threads, each thread taking one item at a time from a shared counter and running the
host's loops (`_evaluate_leaves_threads!`, `src/device.jl`; four targets at a time by
`_direct_range4`, the far field by `_leaf_far`, the cube's large surface as a near
field). `FlexibleFMM._CPU_LEAVES[] = false` restores the kernel. On 96 Genoa cores and 64
Icelake cores the whole matvec took 0.69–0.93 of its time through POCL, and the black
box through KernelAbstractions 0.63–0.95 of the host black box's
(`docs/notes/ghostfmm_design.md`, open problem 1). GPUs are unchanged.

**What reaches the Mac:** on KernelAbstractions 0.9 the CPU backend took the evaluation
by targets (`evaluate_at_sources!`, no local memory there); it now takes the threaded
items too, under both 0.9 and 0.10.

**What to check on the Mac:** the CPU backend's device tests (`test_device_passes.jl`,
`test_device_harmonics.jl`, `test_stokes.jl`; they compare the device with the host to
1e-12 and so cover the new path), and `bench/method_comparison/ka_cpu_leaves_ab.jl`
(the matvec and the self evaluation alone, both ways, alternating) at `-t auto`, for
Laplace and the Stokeslet, black box and cube. Under 0.9 its "POCL kernel" rows are the
evaluation by targets.

## 19. The black box's Stokeslet to `p = 12`, and its compression factor (`ka-cpu-perf`)

**What changed:** the planner's error model for the black box's Stokeslet now goes to
`p = 12` (its far field 5.74e-8 and 1.54e-8 of `max|u|` at `p = 11` and 12), and the
compression's error factor is 2.3, not 1.5: measured at `p = 12` it reached 2.26 times
the cutoff at 3e-8 (`bench/volume/error_model/README.md`). So every Stokeslet plan's
cutoff is 0.65 times what it was. On the A6000 the five Stokes flows took 0.96–1.07
times as long, the black box still chosen in each and every plan within `tol`
(`docs/boxcode.md`, "The planner takes the black box"). `calibrate_boxcode(method=:bb)`
now keeps the wisdom's entries at the `p` it does not measure, so higher `p` can be
added in a later call; `bbps` defaults to 4 to 12 for both kernels in Float64.

**What reaches the Mac:** Metal's Stokeslet plans in Float32 (`p` up to 8) get the
tighter cutoffs. The shipped wisdom is unchanged.

**What to check on the Mac:** `test_plan.jl`, and the volume bench's Stokes flows on
Metal (`problem=flow,flowmany tol=1e-3,1e-4 plan=estimate`): every plan still within
`tol`, its time within a few percent of before.
