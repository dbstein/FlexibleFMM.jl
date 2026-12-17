# Checks on the M3 Max before `threadteams` goes to `main`

For the agent on the user's Mac. Branch `threadteams` holds every development branch
(`boxcode-percolumn-kernels`, `boxcode-cuda`, `ka-cpu-perf`, `tests-restructure`), and
`main` can fast-forward to it. Everything below was run on Linux only: Genoa (96 cores)
and Icelake (64 cores) nodes, and CUDA on an RTX PRO 6000 Blackwell. The Mac has not
run any of it. The job is to confirm on the Mac that the branch is correct and no
slower, and to record the Mac's test times. Delete this note before the pull request to
`main`.

Ground rules:
- Do not change `src/` without asking the user. Report what you find instead.
- Leave every edit uncommitted until the user confirms. Their global instructions say
  so, and apply here too.
- Follow `CLAUDE.md` and the julia-tests skill for the tests. Use the julia-repl skill
  for anything iterative.

## What changed that the Mac can see

- **The package's threaded loops run on ThreadTeams.jl's pool** (`@_threads`,
  `src/util.jl`). This is the pool KernelAbstractions 0.10's CPU backend uses. It
  applies on the Mac whatever the BLAS. After a loop, idle workers spin for 100 µs
  before they sleep. ThreadTeams' docs ("Caveats", hybrid CPUs) warn that on Apple
  silicon spinning cores take power and turbo headroom from the busy ones, and suggest
  `set_spin_time!(0)` with `parallel_phase`.
  `FLEXIBLEFMM_THREADS=measure` restores the earlier `Threads.@threads` schedule, for
  an A/B comparison in fresh processes.
- **The particle FMM's passes hold BLAS at one thread and split their products over
  Julia threads.** This is on with OpenBLAS and off under Accelerate.
  `FLEXIBLEFMM_PRODUCTS=blas` restores the earlier products. `docs/kifmm.md` once
  measured splitting as slower on a 12-core machine, so the Mac with OpenBLAS is the
  case to watch.
- **The device box code's near field runs on Julia threads on the CPU backend**
  (`NearByThreads`, `src/volume/device_boxcode.jl`). It is used where
  `FlexibleFMM._host_by_threads(:auto)` is true: with OpenBLAS yes, under Accelerate no.
  The tests branch on that switch, but the Accelerate branch has never been run.
- **Results across thread counts:** the particle FMM's results now agree only to
  rounding across different thread counts. Reruns at the same count are still bitwise
  equal.
- **KernelAbstractions compat is now `"0.10"` alone**, the only version tested. The Mac
  must resolve to 0.10 (POCL on the CPU), which needs Metal.jl 1.12.1 or later in
  `bench/gpu`. If it can't resolve, report it rather than widening the compat.
- **The test suite was restructured,** with the new tests merged in. The main suite's
  budget is 540 s. `tests-restructure` alone took 500 s on this Mac, and the merged
  tests should add about 25 s more.
- **The shipped wisdom is unchanged.** The fit's column scaling (`_nnls`,
  `src/volume/plan.jl`) only changes new calibrations.

## Steps, in order

1. **Set up.**
   - `git fetch origin && git switch threadteams` (or
     `git switch -c threadteams --track origin/threadteams`).
   - Run `julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'`, and the
     same with `--project=bench/gpu`.
   - Record the versions of KernelAbstractions, ThreadTeams, pocl_jll and Metal.

2. **Run the main suite clean.**
   - `clean_test --worktree --budget 540`: OpenBLAS, all cores.
   - Then the same run with `FLEXIBLEFMM_BLAS=accelerate` set, which takes the
     Accelerate branches.
   - Report the wall and CPU times, any failures, and the five slowest files.
   - Over budget: don't cut tests. Time the files (the julia-tests skill's
     `time_tests.jl`) and propose cuts to the user.
   - Heap corruption at full threads (seen once on this Mac, December 2026): rerun
     with `clean_test -t 1` and report the crash.
   - For comparison, on Genoa at 96 threads, in session: 2032 passed in 1278 s.
     Compiling there is about 3.4× slower than on the Mac.

3. **Time the extended files** that the merge added or changed. Run each in a fresh
   session after
   `using FlexibleFMM, Test, LinearAlgebra, StaticArrays, SpecialFunctions, ForwardDiff, Random`
   and `include("test/testutils.jl"); include("test/operator_checks.jl")`. Run it once
   for the first time and again for the second.

   | file | first run on Genoa (96 threads) |
   |---|---|
   | `device_boxcode.jl` | 404 s |
   | `device_boxcode_blackbox.jl` (new) | 181 s |
   | `device_passes.jl` | 293 s |
   | `boxcode_calibration.jl` | 279 s |
   | `boxcode_planner.jl` | 179 s |
   | `boxcode_sweeps.jl` | 152 s |
   | `3d_bb_stokes_extensions.jl` (new) | 72 s |

   - All passed on Genoa. `device_passes.jl` has one known `@test_broken`.
   - Replace the Genoa figure in each file's first line with the Mac's, in the form
     the other files use: `# Measured: N s first run in a fresh session after
     testutils.jl, M s second (12 threads).`
   - A file over 2 minutes on the Mac: report it, with its slowest test sets, and
     propose a split.

4. **Check speed on the CPU: the new code against the old, in fresh processes.**
   - **For the old code,** set `FLEXIBLEFMM_THREADS=measure`, and for the particle
     FMM also `FLEXIBLEFMM_PRODUCTS=blas`. Run each case under Accelerate and under
     OpenBLAS (`blas=` in the benches).
   - **Host box code:**
     `julia --project=. -t auto -O3 bench/volume/bench.jl problem=paper,two,many,flow tol=1e-3,1e-5 fast=true plan=estimate`
   - **Box code on the CPU backend:** the same command with `device=ka_cpu` and
     `plan=rule`. Also `bench/method_comparison/ka_near_host.jl`, with OpenBLAS.
   - **Particle FMM:**
     `julia --project=. -t auto bench/bench.jl dim=3 N=1000000 ppl=800 kernel=laplace,stokes fast=true method=bb:4,bb:6`
   - **Report** each case's ratio of new time to old. Flag anything over 1.05, and
     rerun it once, since one run is noisy.
   - **If the pool is slower,** try `FlexibleFMM.ThreadTeams.set_spin_time!(0)` and then a short
     spin such as `1e-5`, set before the run, and report what each changed. Don't
     commit a change for it.

5. **Run the Metal smoke checks.** Metal hasn't been run since the CUDA work. Run
   `bench/gpu/metal_checks.jl`, `bench/gpu/metal_boxcode.jl` and
   `bench/gpu/metal_matvec.jl` with `julia --project=bench/gpu -t auto`. Then run the
   volume bench on Metal:
   `problem=two,many,flow tol=1e-3,1e-4 plan=estimate device=metal`.
   - Every result should be within `tol`, at about the user's earlier speed.
   - The fuller Metal work list is in `docs/notes/boxcode_cuda_to_metal.md`. It is
     out of scope here; only check that nothing is broken.

6. **Report to the user.** Include:
   - the results of steps 1–5;
   - the files you edited: the `Measured:` lines, and any logs saved as
     `bench/method_comparison/logs/*_m3max.log`;
   - anything that blocks the merge to `main`.

   Leave the edits uncommitted until the user says to commit and push them to
   `threadteams`.

## Already checked on Linux

- **Main suite:** passes on Genoa (96 threads), 2032 tests. The extended files above
  pass too.
- **CUDA particle FMM** (Blackwell): matches the host to 2e-16 to 2e-14 in Float64.
  - Cases: the cube for Laplace (compressed, by parent pairs, with complex densities)
    and for the Stokeslet; spherical harmonics; the black box for Laplace in 2D and 3D,
    and for Stokes with stresslets and the pressure.
  - Float32 matches the host to 0.8–1.5e-6.
  - Complex densities on a real kernel need `DevicePlan(f; eltype=ComplexF64)`. Without
    it, CUDA fails with a kernel exception rather than a clear error.
- **CUDA box code:** reproduces the December 15 Blackwell log
  (`bench/method_comparison/logs/boxcode_plan_blackwell.log`). The plans and errors
  are the same, and the times within 5%.
  - The flow's black-box cutoff is 0.65 times what it was, from the Stokeslet error
    model in b30acb0. That change is expected.
  - 2D in Float64: 0.03–0.10 `tol·scale` off the nodes.

## Results on the M3 Max (2026-12-16/17)

From the agent on the Mac, for the cluster. **The merge to `main` waits on one finding:
`@_threads` on ThreadTeams' pool doubled the main suite through compilation (below,
"Blocking"), and the fix needs measuring on many cores.** Everything else passed. The
user asked that the fix be measured on the cluster before anything changes in `src/`;
nothing in `src/` was changed here.

Setup: M3 Max, 12 threads (`-t auto`), Julia 1.12.7, KernelAbstractions 0.10.9 (POCL,
`pocl_standalone_jll` 7.2.3+9), ThreadTeams 2.0.1, OpenBLAS 0.3.29; `bench/gpu`: Metal
1.13.0, GPUCompiler 2.29.0, ObjectiveC 7.2.1 (it resolves with `Pkg.develop(path="../..")`).
Another Claude session shared the machine; timed runs were taken in turns, but one core
was busy with a VPN client throughout.

Files added or edited here, committed with the user's approval: this section; the seven
`Measured:` lines of step 3; `graphs()` in `bench/gpu/metal_checks.jl` (step 5);
`bench/method_comparison/threads_compile.jl` and `threads_loop_overhead.jl`; and in
`bench/method_comparison/logs/`,
`threadteams_tests_m3max.log` (steps 2–3), `threadteams_ab_m3max.log` (step 4),
`threadteams_metal_m3max.log` (step 5) and `threads_compile_m3max.log`.

### Blocking: a new threaded loop compiles for 0.44 s on the pool

**The main suite took twice its budget** (`clean_test --worktree --budget 540`):

| run | passed | wall | CPU |
|---|---|---|---|
| OpenBLAS | 2032 | 986 s | 2275 s |
| Accelerate (`FLEXIBLEFMM_BLAS=accelerate`) | 2026 (the 6 `NearByThreads` checks skip) | 939 s | 1328 s |

No failures, no crash. `tests-restructure` alone (ef0d5b8) took 493 s on the same
machine, timed file by file in a fresh process, so the merge added 470 s, not 25. Almost
every file took 2 to 4 times as long (`test_boxcode.jl` 94 → 234 s, `test_3d.jl` 42 →
87, `test_kernels.jl` 8.8 → 27, `test_forwarddiff.jl` 2.8 → 12), including files that
are identical in both commits, and the time is compilation (88%).

**Bisected to b8e7f40** (the host's loops on ThreadTeams' pool): `test_kernels.jl` of
ef0d5b8 against each commit's `src/`, in fresh processes: 12.7 s at 12eafac, 13.2 at
c818a79 and b30acb0, 28.9 at b8e7f40 and 631977b. `FLEXIBLEFMM_THREADS=measure` doesn't
help (29.3 s): every `@_threads` site compiles its pool branch whichever schedule runs.

**The mechanism:** ThreadTeams specializes its machinery on the loop's closure type
(`run_static_ranges` and `run_steal_ranges`, both, since `schedule` is a value;
`dispatch!`; and the job closure of `prepare_job_closure`, whose comment estimates 50 ms
a type). In FlexibleFMM every `@_threads` site, in every type combination of the code
around it, is a new closure type. `bench/method_comparison/threads_compile.jl` (new) times
the first call of 23 loops that differ only in their closure:

| `@_threads` as of | a new loop's first call |
|---|---|
| plain `Threads.@threads :dynamic` (for reference) | 31 ms |
| 7d67b7c (`@_threads`, two `@threads` expansions a site) | 67 ms |
| b30acb0 (with the BLAS hold) | 88 ms |
| threadteams (b8e7f40) | 437–463 ms, any schedule |
| minimal fix (below) | 84–87 ms |
| `_threads_run` fix (below) | 8–10 ms, any schedule |

The rows before threadteams were measured with the same loops before the script was
written; the script itself gives 449–457 ms on threadteams (the pool and
`FLEXIBLEFMM_THREADS=measure`), 84 ms with the minimal fix, and 7.6–8.4 ms with
`_threads_run` (`logs/threads_compile_m3max.log`).

A second call costs the same in all of them (2 µs for 12 iterations, 3.5–4 µs for 1000,
`threads_loop_overhead.jl`, below). Users pay this too: it is the time to a first result.

**Two fixes, prototyped and measured here, not committed:**

1. *Minimal:* the pool sees one type of loop body.
   ```julia
   struct _LoopBody
       f::Any
   end
   (l::_LoopBody)(a::Int, b::Int) = (l.f(a, b); nothing)
   _team_range(f::F, n::Int) where {F} = (ThreadTeams.foreach_range(_LoopBody(f), n; schedule=:steal); nothing)
   ```
   Main suite 627 s (all pass): still 87 s over, because each site still compiles its
   three `Threads.@threads` expansions.
2. *`_threads_run`:* the macro builds the loop's closure once and hands it, untyped, to
   one function that runs every schedule (the pool, `Threads.@threads` `:static` and
   `:dynamic`, the nested case), the `Threads.@threads` paths over `nthreads()`
   contiguous chunks split exactly as `Threads.@threads` splits a range, so results stay
   bitwise as before. The full diff of `src/util.jl` is at the end of this note. Main
   suite **524 s**, all 2032 pass.

**Their cost:** one dynamic call per range a worker takes, which boxes the bounds: the
loop allocates where the pool's loops allocated nothing (on one thread nothing changes;
that path never used the pool). Median of 2000 calls, two alternating rounds each:

| loop | threadteams | minimal | `_threads_run` |
|---|---|---|---|
| 12 iterations | 1.9–2.0 µs, 0 B | 1.8–2.0 µs, 32 B | 2.0–2.1 µs, 32 B |
| 1000 iterations | 3.5–3.9 µs, 0 B | 3.6–4.0 µs, 1.6–1.7 KB | 3.6–3.8 µs, 1.6–1.9 KB |
| 600 loops of 100 nested in a loop | 7.0–7.7 µs, 0 B | 7.6–7.9 µs, 20 KB | 6.9–7.1 µs, 20 KB |

In whole applications (step 4's third arm, `p2`, ratios of the best runs to threadteams'):
Accelerate 0.93–1.06 everywhere; under OpenBLAS the KA box code 0.89–0.98 and the
particle FMM 0.92–1.01, but the host box code 0.98–1.20 (`two` 1e-5 1.20, `many` and
`flow` 1e-3 1.14), where the runs are bimodal (`two` 1e-5 at 45 or 59 ms in every arm;
four runs of each arm, p2 never in the fast mode). Whether the allocations cost there
(more frequent stop-the-world collections, with the pool's workers spinning) is not
settled on the Mac. A call through a function pointer (FunctionWrappers.jl's
`FunctionWrapper{Nothing,Tuple{Int,Int}}`, a new dependency) would remove the boxing; not
tried.

**Asked of the cluster:** on the Genoa node (94 pinned threads) and the Icelake node,
with each fix: `threads_compile.jl` and `threads_loop_overhead.jl` (both new, in
`bench/method_comparison/`); the main suite's time; the box code's and the particle
FMM's applications against threadteams (`bench/volume/bench.jl` and `bench/bench.jl` as
in step 4, alternating, several rounds); and the allocations of an application. Then
choose, with the user, between the two fixes (or a FunctionWrapper variant), and rerun
the Mac's suite.

### The rest of the checks

**Step 1.** Both environments resolve to KernelAbstractions 0.10 without widening any
compat.

**Step 3, the extended files** (fresh session, the preamble, first and second run, 12
threads, OpenBLAS; the `Measured:` lines are updated with threadteams' times, as the
branch is):

| file | tests | threadteams, first / second | with `_threads_run` | Genoa / Mac, first |
|---|---|---|---|---|
| `device_boxcode.jl` | 47 | **241** / 8.4 s | 116 / 6.0 s | 1.68 |
| `device_boxcode_blackbox.jl` | 27 | 109 / 4.9 s | 63 / 5.0 s | 1.66 |
| `device_passes.jl` | 81, 1 broken (the known one) | **172** / 9.7 s | 114 / 9.5 s | 1.70 |
| `boxcode_calibration.jl` | 29 | **158** / 37 s | 103 / 35 s | 1.77 |
| `boxcode_planner.jl` | 20 | 114 / 39 s | 80 / 38 s | 1.58 |
| `boxcode_sweeps.jl` | 30 | 90 / 6.0 s | 32 / 5.0 s | 1.69 |
| `3d_bb_stokes_extensions.jl` | 20 | 41 / 3.2 s | 17 / 3.1 s | 1.78 |

All pass. Three files are over 2 minutes as the branch is, all by compilation (97% of
`device_boxcode.jl`'s first run, 96% of `device_passes.jl`'s, 78% of
`boxcode_calibration.jl`'s, whose second run is 37 s). Their slowest sets:
`device_boxcode.jl` the square method's adaptive Laplace (53 s), Stokes in single
precision (44 s), 3D against the host (39 s), 3D Stokes (34 s); `device_passes.jl` the
operator per offset (32 s), the device self evaluation on Julia threads (29 s), the black
box's compressed Laplace 3D (24 s); `boxcode_calibration.jl` its order-6 set (84 s) and
its order-4 set (73 s). With `_threads_run` every file is under 2 minutes, so no split
is proposed; a split without the fix would compile the pipeline the parts share in each
part. The Genoa/Mac ratio is 1.6–1.8, not the 3.4 the handoff expected; compilation on
the pool may be what slows Genoa.

**Step 4, speed: threadteams against the earlier schedule** (`FLEXIBLEFMM_THREADS=measure`,
for the particle FMM also `FLEXIBLEFMM_PRODUCTS=blas`), fresh processes, two rounds in
opposite orders (the host box code under OpenBLAS four rounds of new, two of old); ratio
of the best new run to the best old run, per case (`logs/threadteams_ab_m3max.log` has
every run):

| path | Accelerate | OpenBLAS |
|---|---|---|
| host box code, planned (`paper`, `two`, `many`, `flow` at 1e-3 and 1e-5) | 0.81–1.03; `many` 1e-3 **1.12** | 0.79–1.02 |
| box code on the CPU backend (`ka_cpu`, `plan=rule`) | 0.96–1.06 (`two` 1e-3 13.7 vs 12.9 ms) | 0.99–1.08 (`many` 1e-5 **1.08**, `flow` 1e-3 1.05) |
| particle black box (10⁶ points, ppl 800, p 4 and 6) | 0.98–1.06 (Stokes 1.04–1.06) | 0.87–1.01 |

`many` at 1e-3 on the host under Accelerate is the one case slower in both rounds (new
127.4 and 126.5 ms, old 112.9 and 121.2); it did not recur in the spin runs below.
Under OpenBLAS the host box code's runs vary by up to 30% from run to run (bimodal), so
its ratios are loose. The particle FMM under OpenBLAS (its passes now holding BLAS) is
0.87–1.01: the products over Julia threads are no slower on 12 cores, the case
`docs/kifmm.md` worried about.

**The pool's spin time** (`ThreadTeams.set_spin_time!`, before the bench; fresh
processes, the one case each):

| case | default (100 µs) | 0 | 10 µs | old |
|---|---|---|---|---|
| host, `many` 1e-3, Accelerate, two rounds | 114.1, 124.9 ms | 108.9, 127.2 | 110.1, 123.2 | 122.1, 126.2 |
| `ka_cpu`, `many` 1e-5, OpenBLAS, one round | 1.62 s | 1.48 | — | 1.67 |

No setting differs beyond the spread between runs of one arm (the `ka_cpu` case ran
1.32–1.75 s across step 4's arms and rounds), and the host case's 1.12 did not recur:
new is now at or below old. No spin change is proposed.

`ka_near_host.jl` (OpenBLAS, one run each: KA's own near field by threads, and KA with
the host's near field, each over the host box code's time in the same run):

| case | KA / host, new | old | KA + host near / host, new | old |
|---|---|---|---|---|
| `paper` 1e-3 | 1.01 | 1.17 | 0.98 | 1.14 |
| `two` 1e-5 | 1.13 | 1.31 | 1.37 | 1.26 |
| `many` 1e-5 | 1.14 | 1.28 | 1.07 | 1.15 |
| `flow` 1e-5 | 1.50 | 1.53 | 1.44 | 1.45 |

**Step 5, Metal** (Metal 1.13.0; `logs/threadteams_metal_m3max.log`): nothing is broken,
and Metal runs exactly as fast as at c818a79.

- `metal_checks.jl`: checks 1 and 2 pass, then the script stops at check 3, which reads
  `Metal.MPSGraphs._matmul_graph_cache`. Metal 1.11 had it; 1.13 keeps one
  `graph_cache` of all its graphs, keyed by `(device, key)`. With this line in place of
  `graphs()` (now in the script) all four checks pass: 3 GEMM graphs added over 19
  rebuilds against 6 new padded shapes, and a rebuild adds no device operators.
  ```julia
  graphs() = isdefined(Metal.MPSGraphs, :_matmul_graph_cache) ? length(Metal.MPSGraphs._matmul_graph_cache) :
      count(k -> k[2] isa Metal.MPSGraphs.MatmulGraphKey, keys(Metal.MPSGraphs.graph_cache))
  ```
  Metal 1.13's matrix multiply no longer reads C at β = 0 (`lib/mpsgraphs/matmul.jl`:
  "like BLAS, β = 0 means C is not read"), so the comments in `metal_checks.jl` and
  `metal_boxcode.jl` describe 1.11, and the plan's clearing of its GEMM outputs may be
  unneeded on 1.13 (not checked; it is harmless).
- `metal_boxcode.jl`: every case within its tolerance (0.03–0.37 tol·scale; the first
  line, the compilation run on an unresolved 5-level tree, has the host's error too),
  Metal against the host 1e-8 to 3e-6, a clean application after a non-finite density
  bitwise equal to a clean one, and the device's memory given back. Against the same
  script at c818a79: Metal's times 0.99–1.02 on 28 of 29 lines (1.08 on a 23,000-point
  Stokes case at 1.2 ms), errors identical. (The host's column is not compared: the
  other session's one-thread job was running during the c818a79 run.)
- `metal_matvec.jl` (10⁵ points, ppl 200): Laplace 3D 5.5× and Stokes 3D 11× the
  CPU, against the CPU 7.9e-7 and 6.8e-7, against direct sums as the CPU (9.2e-6,
  4.3e-6).
- The volume bench on Metal: every case within tol (0.19–0.33 tol·scale), run times the
  same as c818a79's (`two` 2.2 and 3.4 ms, `many` 20.0 and 40.1, `flow` 13.4 and 18.4),
  and half what the shipped Metal wisdom (2026-12-08) predicts.
- The black box by parent pairs on Metal (section 16 of `boxcode_cuda_to_metal.md`, a
  scratch script): forced (`_BB_PAIR_MIN[] = 0`), off and as chosen, every list in
  chunks, Laplace 2D and 3D (with a degree too) and Stokes 3D: Metal against the host
  ≤ 1.3e-6 (the bound 1e-5), against the CPU backend in Float32 ≤ 8.9e-7.

### Review of the source since c818a79 (reading, no wrong results found)

- **The CPU backend's calibration times "io" and "passes" without the hold that
  applications take.** `_device_stage_times` (`src/volume/calibrate.jl:69-90`) runs
  those stages through `_run_application!` directly, outside `@_blas_scope` and the
  hold that `volume_potential!` takes on the CPU backend under OpenBLAS
  (`src/volume/device_boxcode.jl:1036`, e20728c). Their products split at `nt·_SPLIT_FLOPS`
  on BLAS's threads in the timing and at `_SPLIT_HELD` on one in an application, so
  `c["pass"]` and `c["io"]` are fitted to a configuration applications don't run. The
  shipped Mac wisdom (Accelerate, no hold) is unaffected.
- **`FLEXIBLEFMM_PRODUCTS=threads` under Accelerate holds the particle passes at one
  BLAS thread** (`_passes_held`) while `_mul_blocks!` never splits under Accelerate
  (`src/operators/interface.jl:150`), so those products run on one core. Opt-in only;
  under Accelerate `set_num_threads(1)` did not change GEMM speed in earlier Mac
  measurements, so probably harmless here.
- **Dead code:** `_KA_POCL` (`src/device.jl:379`) is always true with compat `"0.10"`;
  the KernelAbstractions 0.9 comments around it (`:375`, `:415`) are stale.
- Checked and found correct: the ThreadTeams port of `@_threads` (exceptions, the hold's
  release, nesting, the scoped BLAS cell in the pool's workers, determinism, the 40 call
  sites' iterables); `NearByThreads` (buffers, rounds, writes, agreement with the
  kernels, no race with the far field); `BBPairs` (each interaction once, slot order,
  indexing, Float32 and complex densities); `_nnls`'s column scaling.

### The test suite: coverage the merge and the restructure dropped

Checked against 0fd13b1 (the old suite) and 631977b (threadteams before the merge).
For the cluster to restore within the budget, once the budget is met:

- **The merge dropped the 2D black box's stresslets and pressure from the main suite.**
  Before, `test_device_passes.jl` ran `BlackBox(Stokeslet2D(); stresslets=true,
  pressure=true)` against the host and a direct sum, and `test_stokes.jl`'s test P ran
  `:bb` with its extensions on. Now test P turns them off (`test_stokes.jl:203`) and its
  record names R6, which is 3D. Unrun at commit: `_bb_local(::Val{2}, …, ::Pressure)`
  and the 2D stresslet's rows.
- **No test, main or extended, runs a complex kernel on the device.** The old
  `test_device_passes.jl:15,68` ran Helmholtz3D on the cube and the black box; now no
  file sends Helmholtz3D through a `DevicePlan`, so the `_ksincos` overlay is never
  compiled in a kernel. POCL can compile it (only the 2D Bessel kernels cannot).
- **Three of the branch's device box code checks are extended-only:** the black box's
  Float64 plan in Float32, the parent pairs in several batches (`_BB_PAIR_LB`), and the
  "Laplace 2D" case (631977b `test_device_boxcode.jl:245-311`).
  `extended/device_boxcode_blackbox.jl:6-9` names no main-suite cover for them.
- **Device paths now extended-only without a main-suite cover:** the Stokes harmonics on
  the device (the four coupled expansions; old `test_device_harmonics.jl:47-93`, now
  only `extended/device_harmonics.jl`, whose record names Laplace's cover alone).
- **Records that may name the wrong cover** (from a read-only audit, not all checked
  here): `extended/2d_float32.jl:6-8` and `test_float32.jl:4-7` (the black box in
  Float32), `extended/device_groups.jl:5-7` (mixed density types, a targets-only group),
  `extended/3d_cube_dual_float32.jl:7`, `extended/2d_stokes_api.jl:6-7` (dual positions
  through the front end), `test_fmm_complex.jl:9`, `test_3d.jl:16`, `test_sources.jl:3-4`.
- **Weak checks:** `test_kernels.jl:145` passes on NaN (`NaN > tol` is false);
  no test builds a BoxCode with its default 3D `refine_tol` (10·tol) and checks its tree
  (`test_boxcode.jl:288-292` passes `refine_tol` explicitly); `test_harmonics.jl:284-289` passes if
  the callback never runs.

### The `_threads_run` fix: the diff of `src/util.jl` (applied on the cluster, see the next section)

Against 4213943. It was measured as written here, without the comments (the suite, the
extended files, step 4's `p2` arm, `threads_compile.jl` and `threads_loop_overhead.jl`).

```diff
--- a/src/util.jl
+++ b/src/util.jl
@@ -49,51 +49,86 @@
     x, itr = loop.args[1].args
     body = loop.args[2]
     hold = length(args) == 2
-    err = gensym("err")                     # the loop's body may use a variable of any name
-    nb, v, a, b = gensym("nblas"), gensym("itr"), gensym("a"), gensym("b")
+    v, a, b = gensym("itr"), gensym("a"), gensym("b")     # the loop's body may use a variable of any name
     M = @__MODULE__
     return esc(quote
-        if ccall(:jl_in_threaded_region, Cint, ()) != 0
-            Threads.@threads :dynamic $loop
-        elseif $M._thread_schedule() === :teams
-            # (nested in a loop of the pool it runs serially, and holds nothing)
-            local $nb = $(hold ? :($M._in_team_loop() ? 1 : $M._blas_hold()) : 1)
-            try
-                local $v = $itr
-                $M._team_range(length($v)) do $a, $b
+        let $v = $itr
+            $M._threads_run($M._LoopBody(function ($a::Int, $b::Int)
                     for $x in view($v, ($a:$b) .+ (firstindex($v) - 1))
                         $body
                     end
-                end
-            finally
-                $M._blas_release($nb)
-            end
-        else
-            local $nb = $(hold ? :($M._blas_hold()) : 1)
-            try
-                if $M._thread_schedule() === :static
-                    try
-                        Threads.@threads :static $loop
-                    catch $err
-                        $err isa ErrorException && occursin("cannot be used concurrently", $err.msg) || rethrow()
-                        Threads.@threads :dynamic $loop
-                    end
-                else
-                    Threads.@threads :dynamic $loop
-                end
-            finally
-                $M._blas_release($nb)
-            end
+                    return nothing
+                end), length($v), $hold)
         end
     end)
 end
-# `f(first, last)` over contiguous ranges covering `1:n` on the pool, each worker starting on its own share as
+# A loop's body, `f(first, last)` over a range of its iterations, untyped, so that the schedules (`_threads_run`: the
+# pool's machinery, `Threads.@threads`) compile once a session, not once a loop. Specialized on each loop's closure,
+# the first call of a new loop (a call site, or a type combination of the code around it) compiled for 440–460 ms on
+# an M3 Max on the pool and 88 ms as `Threads.@threads` (each schedule's expansion of the loop), and the main suite
+# took 986 s against 524; untyped 9 ms, at a dynamic call a range
+struct _LoopBody
+    f::Any
+end
+(l::_LoopBody)(a::Int, b::Int) = (l.f(a, b); nothing)
+# `body` over `1:n` by the session's schedule (`_thread_schedule`)
+function _threads_run(body::_LoopBody, n::Int, hold::Bool)
+    if ccall(:jl_in_threaded_region, Cint, ()) != 0
+        _chunks_dynamic(body, n)
+    elseif _thread_schedule() === :teams
+        # (nested in a loop of the pool it runs serially, and holds nothing)
+        nb = hold && !_in_team_loop() ? _blas_hold() : 1
+        try
+            _team_range(body, n)
+        finally
+            _blas_release(nb)
+        end
+    else
+        nb = hold ? _blas_hold() : 1
+        try
+            if _thread_schedule() === :static
+                try
+                    _chunks_static(body, n)
+                catch err
+                    err isa ErrorException && occursin("cannot be used concurrently", err.msg) || rethrow()
+                    _chunks_dynamic(body, n)
+                end
+            else
+                _chunks_dynamic(body, n)
+            end
+        finally
+            _blas_release(nb)
+        end
+    end
+    return nothing
+end
+# `body(first, last)` over contiguous ranges covering `1:n` on the pool, each worker starting on its own share as
 # `Threads.@threads :static` places them, and taking what is left of the others' once done with it (`:steal`, in
 # ranges of an eighth of a share). With one share a worker (`:static`), a share the caller took over ran late: at
 # `-t 64` on the 64 cores of an Icelake node (65 threads with Julia 1.12's interactive one) the caller, not a worker
 # of the pool, runs a share whose worker has not started within 2 µs, on a core a worker runs on too, and the
 # particle FMM's self evaluation took 1.3–1.5 times as long as under `Threads.@threads`; with stealing 0.7–0.9
-_team_range(f::F, n::Int) where {F} = (ThreadTeams.foreach_range(f, n; schedule=:steal); nothing)
+_team_range(body::_LoopBody, n::Int) = (ThreadTeams.foreach_range(body, n; schedule=:steal); nothing)
+# `Threads.@threads` over `1:n`: a task a thread, the k-th on the k-th contiguous chunk, as it splits a range
+@inline function _chunk(k::Int, nt::Int, n::Int)
+    q, r = divrem(n, nt)
+    lo = (k - 1) * q + min(k - 1, r) + 1
+    return lo, lo + q - (k > r)
+end
+function _chunks_static(body::_LoopBody, n::Int)
+    nt = Threads.nthreads()
+    Threads.@threads :static for k in 1:nt
+        lo, hi = _chunk(k, nt, n)
+        lo <= hi && body(lo, hi)
+    end
+end
+function _chunks_dynamic(body::_LoopBody, n::Int)
+    nt = Threads.nthreads()
+    Threads.@threads :dynamic for k in 1:nt
+        lo, hi = _chunk(k, nt, n)
+        lo <= hi && body(lo, hi)
+    end
+end
 # Inside a loop of the pool (or, on one thread, anywhere), where a loop of the pool runs serially; and inside any
 # threaded loop, the pool's or `Threads.@threads`' (`jl_in_threaded_region` does not see the pool's loops): a
 # product there is not split over the threads
```

## The cluster's measurements of the two fixes (2026-12-17)

From the agent on the cluster, for the Mac. **`_threads_run` is no slower on 62 and 94
threads, and roughly halves the suite there too.** The diff above was applied to 4c27f6e
in a worktree, unchanged, and compared with `threadteams` as pushed (4c27f6e). The minimal
fix was included in the first three measurements.

- **Genoa:** 94 pinned threads of its 96 cores (`JULIA_EXCLUSIVE=1`,
  `numactl --interleave=all`).
- **Icelake:** 62 pinned threads of its 64 cores.
- **Software:** Julia 1.12.6, OpenBLAS.
- **Logs:** `bench/method_comparison/logs/threads_fix_genoa.log` and
  `threads_fix_icelake.log`.

**A new loop's first call** (`threads_compile.jl`, median of 23 loops):

| `@_threads` | Genoa | Icelake | M3 Max, above |
|---|---|---|---|
| as pushed | 884 ms | 1061 ms | 437–463 ms |
| minimal fix | 146 ms | 171 ms | 84–87 ms |
| `_threads_run` | 15 ms | 18 ms | 8–10 ms |

`FLEXIBLEFMM_THREADS=measure` gives the same times to within 2% in all three.

**A compiled loop** (`threads_loop_overhead.jl`, the medians of two rounds):

| loop | Genoa: as pushed / minimal / `_threads_run` | Icelake: the same three |
|---|---|---|
| 12 iterations | 2.7–2.9 / 3.5–4.4 / 3.1–4.2 µs | 1.8–4.5 / 1.8–4.0 / 2.2–2.3 µs |
| 1000 iterations | 27–30 / 28–29 / 27–29 µs | 18–20 / 19–21 / 17–20 µs |
| 600 nested loops of 100 | 41–42 / 38–39 / 36–38 µs | 39–46 / 40–41 / 40 µs |

- **Allocations:** both fixes allocate 32 B for 12 iterations, 8–9 KB for 1000 (1.6 KB on
  the Mac: more threads take more ranges) and 20–22 KB for the nested loops. As pushed,
  nothing.

**An application's allocations and collections** (`bench/method_comparison/app_allocations.jl`,
new). Each case ran 20 times in one process: the box code's plans of
`logs/boxcode_stages_plans.txt`, host and KA. The particle FMM (10⁶ uniform points,
ppl 800, up + down + self) ran 10 times.

| application | as pushed | either fix |
|---|---|---|
| host box code, Genoa | 67–285 KB | 70–305 KB |
| host box code, Icelake | 56–199 KB | 59–219 KB |
| KA box code, Genoa | 2–8 KB | 5–44 KB |
| KA box code, Icelake | 2–8 KB | 5–30 KB |
| particle FMM, Laplace bb:6 / Stokes bb:4 | 7.8 / 23.5 MB | 2–10 KB more |

- **No collection** in any box code's 20 applications, in any variant.
- **The particle FMM** collects once in 10 applications in all three (5–10 ms).
- **No FunctionWrapper is needed.**

**Applications, `_threads_run` ÷ as pushed.** Fresh processes, three rounds alternating
(as pushed first, then `_threads_run` first, then as pushed first). The commands are step
4's, under OpenBLAS.

| path | Genoa, best of 3 / median | Icelake, best of 3 / median |
|---|---|---|
| host box code (8 cases) | 0.89–1.02 / 0.89–1.03 | 0.98–1.10 / 0.98–1.05 |
| KA box code, `plan=rule` (8 cases) | 0.97–1.03 / 0.97–1.02 | 0.96–1.01 / 1.00–1.06 |
| particle FMM (12 cases) | 0.99–1.02 / 0.99–1.01 | 1.00–1.01 / 1.00–1.01 |

- **Icelake's 1.10** is the host's `two` at 1e-3: 6.9 ms against 6.3, where the
  as-pushed version also ran 7.0 in one round.
- **Genoa's host box code moved by up to 24% between rounds of one version.** The
  as-pushed version ran `many` 1e-5 at 127–145 ms and `two` 1e-5 at 19–24, so one round
  alone can show either version 20% slower.

**The main suite** (`clean_test --worktree --budget 540`, `-t auto`, unpinned; all 2032
pass in every run):

| `@_threads` | Genoa (96 threads) | Icelake (64) | M3 Max, above |
|---|---|---|---|
| as pushed | 1735 s | 2063 s | 986 s |
| `_threads_run` | 982 s | 1142 s | 524 s |

On the cluster the suite stays over the Mac's 540 s budget even with the fix. Compiling
is about twice as slow on these nodes as on the Mac: a new loop takes 1.9 times as long
on Genoa and 2.3 times on Icelake.

**Applied.** The user chose `_threads_run`. The diff above is now in `src/util.jl` on
`threadteams`, exactly as written: the file is byte-identical to the one measured here.
`docs/framework.md` (the ThreadTeams section) describes it. What is left for the Mac:

1. `git pull`, then `clean_test --budget 540` (the staged files, now including the fix),
   once on OpenBLAS and once with `FLEXIBLEFMM_BLAS=accelerate`. The prototype took 524 s.
2. If it meets the budget, restore the coverage listed under "The test suite: coverage
   the merge and the restructure dropped", with the user, within the budget.
3. Report back; then this note is deleted and `threadteams` goes to `main`.

## The Mac's last steps (2026-12-17): done

1. **The suite with the fix (b0e3716).** `clean_test --budget 540`, the staged files, all
   cores: OpenBLAS 535 s, 2032 passed; `FLEXIBLEFMM_BLAS=accelerate` 502 s, 2026 passed
   (the 6 `NearByThreads` checks skip). The prototype had taken 524 s on the same
   `src/util.jl`: runs of one tree differ by about 11 s.
2. **The coverage restored, with the user.** Each addition was timed in the suite's
   conditions (a fresh process, check-bounds, 12 threads), as its own wall time:
   - the 2D black box with its extensions, the front end's default, in test P
     (`test_stokes.jl`): stresslets in and the 2D pressure out, at p = 8 with its own
     operators; 3.2 s;
   - the Stokes harmonics on the device (`test_device_harmonics.jl`): the default plan,
     the coupling of the four expansions, the pressure at targets; 6.5 s;
   - `_ksincos` compiled by POCL in a kernel (`test_device.jl`): Base's bit for bit
     below 2²⁰·π/2, where POCL's builtin `sincos` differs at 17% of the arguments, so
     an overlay gone inert fails; above, `_sincos_medium`'s documented builtins, within
     1 ulp; 0.35 s;
   - the black box's pairs in several batches (`_BB_PAIR_LB`), in `test_boxcode.jl`'s
     2D Stokes device run; 0.1 s;
   - the weak checks: NaN in `test_kernels.jl`, `_fold_chain`'s callbacks counted in
     `test_harmonics.jl`, a `BoxCode` with the default 3D `refine_tol` against the
     ladder's rung at 10·tol (0.3 s);
   - the records: `extended/3d_cube_dual_float32.jl` and `test_fmm_complex.jl` named
     the wrong cover, `test_boxcode.jl` the wrong extended file; the extended files now
     name the covers restored.
3. **Not restored, on purpose** (each recorded in its extended file): the black box's
   Float64 plan in Float32 on the device (9.3 s; its device kernels are generic in the
   element type, and the device box code runs in Float32 on the cube in the main
   suite); Helmholtz 3D through a `DevicePlan` (8.5 s, all of it device compilation;
   the complex element type runs with Laplace's complex densities, the overlay in the
   check above); Laplace 2D (generic in the components).
4. **The budget, raised by the user to 560 s** (`test/runtests.jl`, `CLAUDE.md`). With
   the additions: OpenBLAS 547 s, 2044 passed; Accelerate 520 s, 2038 passed.

Still open from the review above, not part of this merge: the CPU backend's calibration
times its stages without the hold applications take, `_passes_held` under Accelerate,
and the dead `_KA_POCL`. This note can now be deleted and `threadteams` merged.
