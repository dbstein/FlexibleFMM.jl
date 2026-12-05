# The box code after 3D and Stokes: choices, deferrals, open questions

As of 2026-12-03, after the commits that added `Laplace3D` and then the two
Stokeslets to the box code, on the host and on a device; the table counts and
sizes as of 2026-12-04, when the coarse tables replaced the ghosts. `docs/boxcode.md` says
what the code does and gives the measurements in full; this note says which
decisions of those two stages were judgement calls and what would reverse them,
what was put off, and what is not understood. Everything measured is on an M3 Max
with 12 threads, Metal in Float32.

## Choices

Each was made without a discussion beforehand and can be reversed on its own.

1. **Near tables by symmetry class in 3D, in full on the 2D host.** The 443
   positions of the cube are 22 classes and the 73 of the square are 13; a class's
   table serves its positions through a permuted gather and add. In 3D there is
   no alternative: 443 tables are 0.9 GB at order 8 and 10.6 GB at order 12. In 2D
   the classes were tried on the host and undone: the permuted loops are indexed,
   do not vectorise, and are a third to a half of a 2D near field, which came out
   up to 40% slower for `Laplace2D` and 50 to 100% slower for `Stokeslet2D`.
   The 73 tables in full cost 38 MB at order 16 (153 MB for the Stokeslet) and
   leave the 2D host at the speed it had. *Reverse if* that memory matters, or if
   the permuted loops are made to vectorise.

2. **On a device, the pairs of refined colleagues by class of slot, in 2D as
   well.** A 2D class version had been deferred. The 3D design (one stacked
   matrix per class of slot, the pair's permutation in the gather) covers 2D with
   no code of its own, and the adaptive Metal rows went from 7.0, 4.8, 4.3 ms to
   6.3, 4.3, 4.0 ms. The one stacked GEMM over all eight slots stays decided
   against (`docs/boxcode.md`, Decided against).

3. **The 3D self table from a cube about the target**, cut into 24 pyramids,
   with the rest of the source box taken as boxes that do not hold the target.
   The 2D construction (the box cut at the target) gives thin pyramids for a
   target next to a face and would need graded panels in two variables. With the
   cube the radial integrand is a polynomial and Gauss–Legendre is exact: no
   special rule and no panels.

4. **The scale of the tolerance in 3D is `ĝ·max_B ∫_B|f|/w_B`**, not `ĝ·∫_Ω|f|`.
   The kernel decays, so what a mass adds to `u` depends on how concentrated it
   is. For a kernel of homogeneity `a` the quantity is `max_B w_B^a ∫_B|f|`,
   which at `a = 0` is the 2D scale: the 2D trees and scales are unchanged.

5. **The order from the tolerance in 3D is `clamp(s, 6, 12)`**, `s =
   2·⌈(2/3)·log₁₀(1/tol)⌉` (the 2D rule until 2D took `s + 4`), one rule for both
   kernels. The floor is there because the cube method's
   translations cost per leaf many times what `4³` nodes do; the cap because the
   22 tables of order 16 are 3.0 GB for the same near-field work as order 12.
   "Two orders more than `s`" was rejected when builds were long. The
   builds are short now (choice 6) and the case is weaker: `Laplace3D` gains 5 to
   15% per application at two orders more; `Stokeslet3D` applies a third faster
   at order 8 than at 6 for `1e-3` and a fifth faster for `1e-4`, for a build of
   4.7 s against 2.0 and 2.4 s and 245 MB of tables against 44 MB (with the
   ghosts; 415 and 74 MB with the coarse tables), and gains nothing at `1e-6`. *Reverse if* an application is repeated often enough for
   the build and the memory not to count: a floor of 8 for `Stokeslet3D` is the
   candidate. `order = 8` asks for it today.

6. **Two build shortcuts, by dispatch beside the general path.** The L2T matrix
   of a kernel-independent method is the kernel from its equivalent surface to
   the nodes (`_volume_l2t(::AbstractKernelIndependent, …)`), and the volume S2M
   of a homogeneous kernel with such a method is computed for one width and
   scaled as `w^(D+a)` (`_s2m_degree`). A build at order 8 went from 4.3 s to
   0.96 s for `Laplace3D` and from 32 s to 6.9 s for `Stokeslet3D`; the L2T
   matrices had been three quarters of it. The general path remains for the
   black-box method and for the 2D kernels' S2M, and the tests compare the two
   (the S2M to `1e-13`, the L2T entry for entry against the method's `l2t` of
   each unit vector).

7. **Vector fields are component major**: a leaf's column is `ncomp·q^D` values,
   row `(a - 1)·q^D + i` component `a` at node `i`, and `evaluate` returns an
   `SVector` per target. A symmetry acts on the components with a sign per
   component, so the permuted loops go a component at a time with the sign
   outside; the scalar code is the same code with one component.

8. **`log_scaling(::Stokeslet2D) = -K.c`**, added to `src/kernels.jl`. The
   logarithm of the 2D Stokeslet multiplies the identity, so the scalar constant
   is all the tables ask. A matrix-valued law was not needed and is not there.

9. **The Stokeslets have their own rows in the tolerance map**, calibrated on one
   tree and density each (as the 3D Laplace row). For the circles with
   `Stokeslet2D` the map gives 20 points where the fit says 16 (tolerances from
   `1e-3` to `5e-3`): 16 points are wrong for that kernel (Open, 2).

10. **For a vector density the refinement takes the largest `δ` of the
    components and the Euclidean norm of `f`** in the mass.

11. **In the suite `Stokeslet3D` is checked at `1e-2`, and at `1e-3` with order
    4.** The tighter rows of the tables in `docs/boxcode.md` were measured by
    hand: a build and an application at `1e-6` are 15 s and 7.7 M values.

## Deferred

- **Gradients of `u`, and the pressure and stress of a Stokes flow.** They need
  tables of the kernel's gradient (one power of `w` less, no log term);
  differentiating the leaf interpolant loses a factor `q²/w`.
- **One translation list for all levels with `Stokeslet2D` on a device.** The
  merged list's log law is the scalar one. The translations stay lists per
  level, 7 operators a level with either method since the circles have classes
  on the device: 3.9 ms on a tree the host does in 1.6 ms with circles (11 ms
  when the circles had an operator per offset). It needs the log term per
  component in the gather.
- **Leaves in a basis of Euclidean degree in 3D**
  (`docs/notes/volume_codes_report.md`, §1): half the unknowns of a leaf for 5 to
  20% in width, measured on the density and on the potential, not built.
- **The unit tables on disk** (the same note, §3). The question was left to the
  3D build time, which is now in: the 13 tables took 0.23 s at order 8 and 1.8 s
  at order 12 for `Laplace3D`, and 3.1 s of a 6.9 s build at order 8 for
  `Stokeslet3D`. Worth it for 3D Stokes, not otherwise. With the coarse tables
  (22) they take 0.58, 3.6 and 6.7 s: worth it for every 3D build. Building a
  coarse table as the sum of same-width tables after the prolongation (as the
  tests check it), most of them of separated boxes and cheap, is the other way to
  take that back; not tried.
- **A W list in 3D.** 152 of the 208 tables of a refined colleague's children
  are of separated children, which the earlier note called worth one
  measurement in 3D. It was not made; the tables are summed as in 2D. The same
  holds for the coarse tables that replaced the ghosts (an X list): 152 of 208.
- **A table build that checks its own convergence**, as a guard for a kernel
  added later. The rules are fixed and tested against closed forms.
- **Kernels outside the two scaling laws.** The tables are built for a 2D kernel
  with `log_scaling` and a 3D kernel homogeneous of degree -1, scalar or `D × D`;
  anything else is refused with an `ArgumentError`. A kernel with a length scale
  needs tables per level or the split of the earlier note (§4).
- **The black-box method on a device.** `DeviceBoxCode` is written for the
  kernel-independent methods and refuses the others.

## Open

1. **An intermittent crash of the test process, older than this work.** The
   process dies in macOS's allocator, "BUG IN CLIENT OF LIBMALLOC: memory
   corruption of free block" (signals 4, 5 or 11; the reports are
   `~/Library/Logs/DiagnosticReports/julia-*.ips`). Seen three times: on
   2026-12-02 at 19:13 under `Pkg.test()` at `test/test_3d.jl:130`, on the 2D
   box code as then committed and in tests that do not touch the box code; and
   on 2026-12-03 at 01:59 and 02:16 in the volume tests, once inside the
   threaded build of the 2D tables and once in Julia's dispatch. Those two were
   among some fifty runs of the volume tests that night, and none of the last
   forty crashed.

   Ruled out:
   - an index out of bounds: the first crash was with bounds checks forced, and
     the volume tests pass with `--check-bounds=yes`;
   - a deterministic overrun or use after free: the volume tests are clean under
     Apple's guard malloc (`DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib`), and
     so were `test_cubeki.jl` and `test_3d.jl` as far as they ran (8 of their
     test sets stopped on helpers defined in other test files);
   - a missing GC root in the volume code: clean with a task forcing a
     collection every few milliseconds, about 6000 of them;
   - FFTW's threads: `FFTW.get_num_threads() == 1`;
   - the one `unsafe_wrap` of the package (`src/operators/spectral_m2l.jl`), on
     reading: the sizes fit and the owners stay rooted;
   - the build shortcuts and the tests' first form with `invoke`: 13 of 13 runs
     clean with either form of the tests, and 8 of 8 without the shortcuts.

   What is left is a race, in the package or below it (BLAS called from several
   Julia threads, or the runtime). That is an inference from the exclusions and
   not a finding. Not yet tried, some thirty runs each: `OPENBLAS_NUM_THREADS=1`,
   `-t 1`, another Julia version. A test run that dies with a signal should be
   read against this before the last edit is blamed, and with its output in a
   file: a pipe through `tail` loses the trace.

2. **`KernelIndependent(Stokeslet2D(); nequiv=16)` is wrong in the point FMM**,
   a relative error of `4e5` where 12, 14, 18 and 20 points behave. The box code
   avoids it (choice 9). Cause not found.

3. **Metal differed from the host by `1e-5` of `scale` at orders 8 and 12 in
   3D.** Resolved: Metal's GEMM sums its inner dimension in Float32 one term after
   the other, and the stacked near-field GEMM's is `27·q³`. The earlier check
   used signed random matrices, where the growth hides; on positive ones it is
   plain (`docs/boxcode.md`, the device's near field). The products are now
   batched by slot, and Metal agrees with the host to its rounding.

4. **The 3D rows of the tolerance map rest on one tree and one density each.**
   The delivered errors of the tables are 0.024 to 0.48 of `tol·scale`, so there
   is margin, but the envelope has not been tested on a second problem.

5. **The cube method's `downward_pass!` allocates**, as it did before. It is 40
   to 60% of a 3D application and the one stage of it that allocates.

6. **Two timings not resolved.** The application of `Stokeslet3D` at `1e-6`
   measured 7.61 s and, later the same night on the same code, 8.3 to 8.6 s. And
   the 2D near field at order 16 is within ±10% of the earlier code from run to
   run, with no difference resolved in either direction.

7. **The scripts behind the host tables of `docs/boxcode.md` are not in the
   repository** (`bench/gpu/metal_boxcode.jl`, for the device tables, is).
