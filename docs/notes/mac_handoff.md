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
