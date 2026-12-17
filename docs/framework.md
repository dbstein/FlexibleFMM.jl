# The operator framework

One driver (`src/fmm.jl`, `src/evaluate.jl`) runs any expansion scheme that provides
five operations per box width:

| operation | signature | meaning |
|---|---|---|
| `s2m!` | `(col, m, ops, xs, τs, c)` | sources of a childless node → its *partial* multipole |
| `M2M` | `Nm × 2^D·Nm` matrix | stacked children multipoles → parent multipole |
| `M2L[f]` | `Nexp × Nexp` matrix per far offset | source multipole at offset `f` → target partial local |
| `L2L` | `2^D·pll × pll` matrix | parent partial local → stacked children partial locals |
| `l2t` | `(m, ops, L, xrel)` | local column → potential at a point |

plus two per-level transforms, `partial_to_multipole!` and `partial_to_local!`,
that turn the accumulated partial expansions of a whole level into actual
expansions. The driver applies `M2M` and `L2L` through `m2m_apply!` and
`l2l_apply!`, matrix products by default; a method whose operators have block
structure overrides them (`StokesHarmonics` folds its coupling into the inputs
and runs four `N × N` GEMMs per child instead of a dense `4N × 32N` product). For the kernel-independent method the partials are check potentials and
the transforms are pseudo-inverses; for the black-box method they are the identity.
The downward transform runs on the real leaves of a level only, gathered from the
stored partial locals: the evaluation reads a local column for the leaf holding a
point and nothing else, and the level-to-level propagation uses the partials, so
the other columns of `locals` stay zero. On a surface or a fibre most nodes are
ghosts or interior (a 10⁵-point sphere at 200 per leaf: 19 689 nodes, 5 475 leaves;
the helix: 111 009 and 35 015), which made that transform a large share of the
downward pass: restricting it took the cube method's downward stage from 0.21 to
0.18 s (Laplace) and 1.36 to 1.07 s (Stokes) on the sphere and from 1.14 to 0.89 s
and 10.5 to 8.7 s on the helix, 15–20% of the matvec on those geometries and 5% on
uniform points; on Metal the Stokes cube's stage on the helix went 81 → 38 ms.
A method also states its `expansion_length`, its `operator_eltype`, and the kernel
to use in the near field. An M2L operator is dense (`M2LOperator`) or a truncated
SVD (`LowRankM2L`, the harmonic methods' `tol`); both are applied through `apply!`,
and the driver hands the low-rank form a workspace from the state (`workspace_rows`),
so operators stay immutable and shared.

Because the tree makes every translation a same-width one, `level_operators(m, w)`
builds everything for width `w` once and an `OperatorCache` keyed by the integer
exponent `e` (width `ldexp(W0, e)`) shares it between levels and between FMM
instances; root boxes are snapped to such widths (`fit_box!`). A method states its
`dimension(m)`; the tree, lists, driver and evaluation are generic in it.

For a kernel that is homogeneous, `K(λs, λt) = λᵃ K(s, t)` (declared by
`homogeneity(K) = a`; `Laplace3D` and `Stokeslet3D` have `a = −1`, no built-in 2D
kernel qualifies), the
operators of all widths are scalar multiples of one reference set: the cache builds
the reference width only and `rescale` makes the other widths from it, sharing the
matrices and carrying per-width factors (`m2m_scale`, `l2l_scale`, `m2l_scale`, and
the inverse factor on the pseudo-inverses) that the driver applies through the α
argument of `mul!`. For this to hold with the Stokes augmentations, the pinned
pressure row and the point-source column are nondimensionalised with the box width,
which also makes the pin's least-squares weight the same on every level.

## The passes

Expansions are stored one column per node, `Matrix{S}(Nexp, nnodes)`, so the
sibling-group reshape of a level block to `(4·Nexp, ngroups)` is free and BLAS
applies `M2M`/`L2L` to a whole level in one GEMM.

Upward, levels `L..3`: zero the partial block of the level; `s2m!` for every
childless node with sources (threaded over contiguous chunks of those nodes); the
method's transform of that block into the childless nodes' multipoles; then one
GEMM `M2M · reshape(children block)` assigned to the group parents' multipoles.
Downward, levels `3..L`: one GEMM `L2L · (parents' partial locals gathered by
group)` assigned to the level block; then, for each far offset with pairs, gather
the source columns, one GEMM with `M2L[f]`, scatter-add into the targets (a target
appears at most once per offset, so this is conflict-free); the block is kept as
the level's partial locals (what the next level's `L2L` consumes) and transformed
into the densities the evaluation reads.
Levels 1 and 2 carry nothing. The pair lists are stored in CSR form per level and
offset (`InteractionList`), so each GEMM touches only the multipoles actually used
(the Python applied each operator to every multipole of the level and gathered
afterwards).

The M2L step of the downward pass goes through a level-wise hook, `m2l_level!(pL,
m, ops, Mp, il, off, state)`, whose default is the gather/GEMM/scatter above; the
square/cube kernel-independent method overrides it with the FFT scheme described
in `docs/kifmm.md`, which is the shape a GPU wants (one transform per box, one
Hadamard product per pair). Method-specific workspaces live in `state.scratch`.

Evaluation: targets are located (`locate`), counting-sorted by leaf so that
consecutive targets reuse the same local expansion and source ranges, and processed
in contiguous chunks of that order; each target gets `l2t` of its leaf's local plus
the direct sum over its leaf's colleagues' source ranges. `evaluate_at_sources` uses
the tree's own `point_node` map and excludes the source itself by index.

Why batched GEMMs with gather/scatter are still the right structure in Julia: at
`Nexp ≈ 50` a level's M2L is thousands of `50 × 50` products, which as one GEMM per
offset runs at BLAS-3 speed; and the same layout (flat arrays, index lists,
per-item bodies for `s2m!`/`l2t`/near field) is what a GPU port needs.

## Element types and differentiability

Operators are built in `Float64` or `ComplexF64` from the kernel. Expansions use
`promote_type(operator eltype, kernel output on the position eltype, density eltype)`,
so complex densities with a real kernel, or `ForwardDiff.Dual` positions, propagate
through `mul!` (generic fallback for `Complex{Dual}`), the factored pseudo-inverse
and the per-point bodies. The tree holds only indices and box geometry; positions
and densities are passed to `build_expansions!` and `evaluate`, which for a fixed
tree makes the FMM a pure generic function of `(sources, τ, targets)`. One dual
partial gives a directional derivative, e.g. a shape derivative of a layer
potential in a given velocity field, at about twice the cost; see
`test/test_forwarddiff.jl`. This is valid for infinitesimal perturbations (a source
that leaves its box also leaves its equivalent surface).

## Precision

Everything follows the precision of the kernel: the built-in kernels store their
constants in a type parameter (`Laplace2D(Float32)`, `Helmholtz2D(10f0)`), `floattype(K)`
reports it (Float64 for a user kernel unless it defines the trait), and the operator
builders make surfaces, nodes and matrices in that precision. Points of the same
precision then give a Float32 tree, Float32 expansions and Float32 output, including
with `Dual{Float32}` positions, which is the combination a Metal GPU runs. A Float64
constant anywhere would silently promote a `Dual{Float32}` to `Dual{Float64}`, so
kernels must not write bare `π`-containing literals. Two of the special functions
(`hankelh1`, `besselk`) compute in Float64 regardless; Helmholtz is written through
`besselj0`/`bessely0`, Yukawa converts the result back.

In single precision the kernel-independent check maps can only resolve modes down to
about `50·eps ≈ 6e-6`, so the default `pinv_rtol` truncates there; the error floor
of about 1e-5 is reached by `nequiv ≈ 24–32` and more points add nothing
(`test/test_float32.jl`).

## Threading

`@_threads` (`src/util.jl`: a loop on ThreadTeams.jl's pool, or `Threads.@threads`, below)
over contiguous chunks of leaves (`s2m!`) and of leaf-sorted targets (`evaluate`),
with the threaded body in its own function:
a variable that is assigned both inside a `@threads` body and in the enclosing
function is one shared boxed variable, and tasks race on it. Every output element is
written by exactly one task in a fixed order, so the loops' results are bitwise
independent of the Julia thread count. The products split over the threads
(`_mul_blocks!`, below) are not: their blocks follow the thread count, and OpenBLAS's
sums at some shapes follow the blocks (the black box's compressed `Vt·M` for the
Stokeslet at `p = 6`, 282 × 648 by 4096 columns, in 7 to 94 blocks of columns: up to
2.7e-16 relative). A run on another number of threads agrees to rounding, and a
rerun on the same number is bitwise equal.

The number of thread regions per matvec matters as much as the work in them on
many-core nodes. A region spawns one task per thread. Left free to run on any
thread (`:dynamic`), its tasks cost 12–18 ms a region with little work at 95–96
threads of a 96-core Genoa node (21 µs on a 12-core M3 Max; `bench/threads.jl`,
`bench/method_comparison/threads_overhead.jl`), and a matvec made of 340 regions
took 14 s there against 0.3 s of work. Pinned to the threads (`:static`, which
splits the iterations alike) the same region costs 0.3–0.7 ms there, but on a
64-core Icelake node pinning is the slower: 0.35–0.4 ms against 0.16. So
`@_threads` pins its tasks where the session's first threaded loop measures
pinning at least twice as fast (`_thread_schedule`; `FLEXIBLEFMM_THREADS=static`
or `dynamic` overrides it): the Genoa node pins at 48 and 96 threads, the Icelake
node at none, and nested loops, where `:static` may not run, never. Pinned, the
host box code at 96 threads on the Genoa node went from 1.5 to 0.050 s (`paper`
at tol 1e-4) and from 15 to 1.8 s (`many` at 1e-6), and the black box's Laplace
matvec at `p = 6` from 141 to 93 ms (10⁶ uniform points, 800 per leaf); on the
Icelake node pinning made the box code 15–37% slower on its small problems. The
KernelAbstractions CPU backend ran its kernels on POCL's own threads before
KernelAbstractions 0.10, which is why it scaled past the host on the Genoa node
before the host's loops were pinned.

From KernelAbstractions 0.10 the CPU backend runs POCL's kernels on Julia's threads,
through ThreadTeams.jl: one persistent worker task a thread of the `:default` pool,
which spins for 100 µs after a loop and then sleeps. `@_threads` runs on the same
pool (`_thread_schedule()` is `:teams`; `FLEXIBLEFMM_THREADS=static`, `dynamic` or
`measure` restores `Threads.@threads` and the measurement above), so the package's
loops and the kernels share one set of workers instead of handing the cores between
two. A loop with little work costs 4–9 µs on the pool at 94 pinned threads of the
Genoa node, against 0.19–0.55 ms as `Threads.@threads :static`. Two properties of
the pool shape how the loops use it:

- **The caller can run a worker's share.** Julia 1.12 adds an interactive thread to
  `julia -t N`, and a script's or the REPL's main task runs there, outside the pool.
  It runs a share itself when its worker has not started it within 2 µs, and at
  `-t 64` on the 64 cores of the Icelake node (65 busy threads) such a share ran on a
  core that a worker also used. With one share a worker (`schedule = :static`), the
  particle FMM's self evaluation took 1.3–1.5 times as long as under
  `Threads.@threads`. Workers therefore take their share in ranges of an eighth and,
  once done, take what is left of the others' (`:steal`, `_team_range`): the self
  evaluation then took 0.7–0.9 times `Threads.@threads`' time there.
- **A worker that ran a share spins until the loop ends** (yielding every 5 µs),
  where a task of `Threads.@threads` ends. The M2L's loops, whose tasks take blocks
  of targets from a counter, start no more tasks than there are blocks: the black
  box's compressed M2L at the deepest level has 32 blocks of 128 targets, and with a
  task for every one of 64 workers the 32 without work spun through it and made it
  1.2–1.3 times as long on the Icelake node (Stokes at `p = 6`, 10⁶ uniform points:
  150 → 186–200 ms).
- **The pool compiles its machinery for each type of loop body.** Every `@_threads`
  site, in every type combination of the code around it, is a new closure. Passed as
  it is, a new loop's first call compiled for 0.44 s on an M3 Max and 0.88 s on the
  Genoa node, and the main suite took twice as long. `@_threads` therefore hands its
  body to every schedule untyped (`_LoopBody`, run by `_threads_run`). A new loop
  then compiles in 8 ms on the M3 Max and 15–18 ms on the Genoa and Icelake nodes. The
  cost is a dynamic call for each range a worker takes, with its bounds boxed: 8–9 KB
  for a loop of 1000 iterations at 62–94 threads, and 3–40 KB for a box code's
  application. No box code's application caused a collection in 20 runs. Applications
  took 0.89–1.10 times as long (`bench/method_comparison/logs/threads_fix_genoa.log`
  and `threads_fix_icelake.log`), and the main suite 0.53–0.57 times.

Against the earlier schedules (`:static` on the Genoa node at 94 pinned threads,
`:dynamic` on the Icelake node at 64), medians in one session: the box code's
applications took 0.59–1.03 times as long on the Genoa node (the host, KA with the
host's near field, KA; most where the stalls of the slower runs went, `flow` on KA
210 → 148 ms) and 0.61–1.04 on the Icelake node; the particle black box's matvec,
its passes holding BLAS (below), 0.89–0.98 on the Genoa node (Laplace and Stokes,
`p = 4` and 6, four point sets) and 0.71–0.92 on the Icelake node (all twelve). In
fresh processes, one run each (`bench/bench.jl` and
`bench/method_comparison/ka_near_host.jl`; `FLEXIBLEFMM_THREADS=measure` for the
earlier schedule, with `FLEXIBLEFMM_PRODUCTS=blas` for the particle FMM's earlier
products), on the Genoa node: the particle matvec 0.78–0.97 at 96 unpinned threads
and 0.74–1.00 at 94 pinned (`JULIA_EXCLUSIVE=1`), all twelve cases; the box code
0.59–0.90 on the host, 0.80–1.00 on KA and 0.73–1.06 on KA with the host's near
field at 94 pinned, and 0.63–1.10 at 96 unpinned, where `flow` on the host and
`many` and `flow` on KA with the host's near field were 1.07–1.10 times slower.
On the Icelake node: the particle matvec 0.68–0.92 at 64 unpinned threads and
0.79–1.02 at 62 pinned; the box code 0.85–1.01 at 62 pinned, but at 64 unpinned
`flow` took 1.11–1.27 times as long on KA and 1.09–1.17 on KA with the host's near
field, in three runs each (old 219–227 and 188–199 ms, new 252–279 and 216–230).
Runs vary by 10–20%. Both slower settings have one thread more than the cores (the
interactive one), where a caller's share of a loop can run on a core a worker also
uses (above); that this is the cause in the box code was not examined. Pinned with
cores to spare, the box code took 0.68–0.97 of its time at `-t 96` unpinned with
`JULIA_EXCLUSIVE=1 julia -t 94` on the Genoa node, and 0.63–0.96 of its time at
`-t 64` with `-t 62` on the Icelake node; the particle matvec 0.94–1.08 and
0.95–1.12.

The passes are organised as few regions: one per level for S2M, one per
level for the class-wise M2L of the harmonic methods (tasks take blocks of 32
consecutive targets from a counter and do their own gather, product and scatter
with per-task workspaces; the block size is fixed so that the chunking of the
products, and hence the results, do not depend on the thread count), one for the
evaluation. Every top-level `@_threads` region runs with one BLAS thread: it sets
the count to one and restores it afterwards (`_blas_hold`, `_blas_release`; about
7 µs a region under OpenBLAS), each task having its own share of the work. Many
tasks calling OpenBLAS on its own threads serialise on its queue; MKL and AOCL go
further and start an OpenMP team for every thread that calls them, so 96 tasks ran
96 × 96 threads (below, "Other BLAS libraries"). The large products between
regions (M2M, L2L, the compressed M2L's `Vt·M` and `U·Lt`, the pseudo-inverse
transforms) went to BLAS with its own threads, which was faster than splitting them
over Julia threads on the M3 Max (`docs/kifmm.md`) and, with Julia's threads kept
spinning (`JULIA_THREAD_SLEEP_THRESHOLD=infinite`, `OPENBLAS_NUM_THREADS=1`), 1.5
times slower on the Icelake node (10⁶ sphere points, Stokes p = 6). A particle FMM's
passes (`upward_pass!`, `downward_pass!`, and the device plan's on the CPU backend)
now hold BLAS at one thread throughout and split those products over the Julia
threads (`_passes_held`, `_mul_blocks!`, `column_blocks`; the device plan's by
`_gemm!`, on host matrices and views of them: while it took matrices alone, the
black box's compressed M2L, which multiplies views, ran on one thread under the hold,
and the device plan's passes on 10⁶ uniform points, Stokeslet at `p = 6`, took 2470
ms against 65 on the Genoa node and 1600 against 157 on the Icelake node), as the box code's
application does (below), except under Accelerate or with
`FLEXIBLEFMM_PRODUCTS=blas` (`_host_by_threads`). BLAS's own threads start after a
loop of the Julia threads with those still on the cores: under AOCL on 94 pinned
threads of the Genoa node an L2L of the black box's Laplace at `p = 6` (1728 × 216
by 2964 columns), 1.1 ms alone, took up to 250 ms after an M2L loop, and the
downward pass on 10⁶ clustered points 250–400 ms against 82–87 held. Held, the
library's thread count no longer matters (below, "Other BLAS libraries"). Neither
the M3 Max nor the workstation has been measured since. The transforms of the cube
method's spectral translation are planned per box, single-threaded and
unaligned, and run box by box in one region per transform (planned over the
whole level with FFTW's threading, each execution spawned its tasks several
times: the cube method's down pass took 48 s on the Genoa node). The per-offset M2L of the circle and non-covariant methods still takes a region
per offset. With all of this, and the near-field loop vectorised (its accumulation
reassociated, `kernels.jl`), the Genoa node runs the Stokes harmonic matvec at 10⁶
sphere points, `p = 6`, 600 per leaf, in 0.20 s with spinning threads and one BLAS
thread (up 50, down 36, self 116 ms) and 0.50 s in the default configuration,
where the sleeping threads' wake-ups (one region per level) and OpenBLAS's
per-call wake-ups are the difference; it started at 14 s.

The box code goes further on OpenBLAS (`docs/boxcode.md`, "On many-core x86 nodes"):
with at least four leaves a thread, an application sets BLAS to one thread throughout
and runs every stage's products as single-threaded GEMMs on Julia threads, each over
its own columns, M2M, L2L and the pseudo-inverse transforms included (`_mul_blocks!`,
split by rows and columns). On the Genoa node that is 3.3–5 TFlop/s against 1–1.4 for
OpenBLAS's own threads, and the box code's planned runs became 1.9 to 4.8 times faster
there (1.5 to 2.8 on the Icelake node). It is skipped under Accelerate (`_blas_accelerate()`), and
`FLEXIBLEFMM_PRODUCTS=blas` restores the BLAS path for a session. A particle FMM's
passes now hold BLAS too (above).

On Apple silicon, `use_accelerate()` forwards BLAS and LAPACK to Accelerate for the
session; the package never switches by itself. Its DGEMM runs on the matrix units of
the performance clusters, not the cores. On an M3 Max one call gets 600 to 700
GFlop/s, and twelve Julia threads calling it together about 800 in total, at the
shapes of the box code's products (`q³ × q³` by 64 to 100 columns). OpenBLAS gets
about 200 for one threaded call and 390 from twelve threads with one BLAS thread
each. Twelve threads calling OpenBLAS with its own twelve threads get 2 to 7: the
pattern the one-thread region above exists to avoid. Accelerate's rate is the same
whichever way it is called, and `BLAS.set_num_threads` does not reach it: through
`lbt_forward` it sets the threads of the libraries kept as the fallback. So the
threading above needs nothing new under Accelerate.

At 10⁶ points it shortens the 2D black-box matvec 1.5 times and the circles' 1.2; in
3D the cube method's on sphere points 1.35 times, and on uniform points hardly at
all, the downward pass there being FFT translations.

### Other BLAS libraries

Loading MKL.jl or AOCL.jl (AMD's library, Linux only) replaces OpenBLAS for the
whole session, whichever package loads it and whether before or after FlexibleFMM:
every BLAS call goes through libblastrampoline. The package needs no change, but each
library needs the settings below (the README's "Threads and BLAS" lists them for
users). MKL starts one BLAS thread a core, AOCL one a hardware thread (the comparison
set both to the cores). Both thread with OpenMP, which differs from OpenBLAS in two
ways that matter here:

- **A team per caller.** OpenMP starts a team of threads for every OS thread that
  calls the library, where OpenBLAS keeps one pool and queues the calls. A threaded
  loop of BLAS calls at 96 Julia threads then runs 96 × 96 threads. Before
  `@_threads` held BLAS at one thread, the box code's table build (`_table_rows!`,
  products inside a threaded loop) did not finish in 20 minutes under MKL on the
  Genoa node, nor under AOCL on the Icelake node and the 16-core workstation.
- **Spinning.** OpenMP threads keep spinning after a call (200 ms by default under
  MKL), taking the cores Julia's threads need. Set `KMP_BLOCKTIME=0` for MKL and
  `OMP_WAIT_POLICY=PASSIVE` for AOCL. With MKL's default the particle black box's
  matvecs took up to 4.5 times as long on the two nodes (1.4 to 2 times in most
  cases), and the box code with
  its products on MKL's threads 65 to 70 times as long on the Icelake node; AOCL's
  default was up to 5 times slower on its own threads.

With those settings (`bench/blas/compare.sh`, logs in `bench/blas/logs`), all cores,
Float64: run time of the box code's applications with products on Julia threads
(`bench/method_comparison/boxcode_stages.jl`, the planned cases of
`docs/boxcode.md`), OpenBLAS / MKL / AOCL, in ms:

| case | Genoa, 96 cores | Icelake, 64 cores | workstation, 16 cores |
|---|---|---|---|
| paper 1e-3 | 4.7 / 6.9 / 5.3 | 4.1 / 16.0 / 7.1 | 5.8 / 4.6 / 4.8 |
| two 1e-5 | 25.8 / 24.6 / 20.4 | 29.4 / 22.1 / 24.3 | 40.1 / 36.9 / 65.8 |
| many 1e-5 | 142 / 123 / 109 | 215 / 185 / 192 | 475 / 441 / 469 |
| flow 1e-5 | 146 / 164 / 120 | 170 / 168 / 177 | 433 / 454 / 484 |

Run to run these vary by about 10% on the nodes and more on the workstation, which
other users share. "paper" has too few leaves (120) for all its stages to run on 64
or 96 Julia threads: only its near field does, and the rest of its products go to
the library's own threads.

- **The box code.** AOCL is 1.2 to 1.3 times faster than OpenBLAS on the Genoa
  node's three larger cases. Its single-threaded DGEMM is the fastest of the three
  there: 96 concurrent calls reach 3.3 to 6.0 TFlop/s at the box code's shapes,
  against 1.3 to 5.0 for OpenBLAS (`bench/method_comparison/gemm_threads.jl`). MKL
  is 1.0 to 1.3 times faster on the Icelake node's larger cases. On the workstation
  the three are within noise.
- **Products on the library's threads** (`FLEXIBLEFMM_PRODUCTS=blas`) stay 1.4 to
  4.7 times slower than on Julia threads under all three libraries on the nodes. That
  holds even though MKL's and AOCL's own threaded products on 96 threads are about
  three times OpenBLAS's on its default 48 on the Genoa node (median 3.6 TFlop/s
  against 1.1).
- **The particle black box** (10⁶ points, 800 per leaf, Laplace and Stokes at
  `p = 4` and 6, uniform, sphere and clustered points). On the Genoa node AOCL was
  1.06 to 1.3 times faster than OpenBLAS in 7 of the 12 cases, but 1.7 to 3.5 times
  slower in three (Stokes at `p = 6` on the sphere, Laplace at `p = 6` and Stokes at
  `p = 4` on clustered points: 600–850 ms against 230–350). Its downward pass was the
  difference, under either waiting policy: AOCL's threaded products there, started
  right after a loop of the Julia threads, stalled for up to 250 ms. With the passes
  holding BLAS at one thread ("Threading" above) AOCL took 0.82–1.13 times
  OpenBLAS's time there (94 pinned threads, one run each): 1.07–1.22 times faster in
  9 of the 12, those three included, level in two, and 1.13 times slower for Laplace
  at `p = 6` on uniform points. On the Icelake node MKL was 1.0 to 1.16 times faster
  on Stokes and level on Laplace, before the passes held BLAS; on the workstation the
  three were within 5%.

So OpenBLAS stays the default to measure against. AOCL is worth trying on AMD
nodes, and MKL on Intel nodes, with the settings above. The products
on Julia threads are the faster arrangement under each of them.

## Sources and targets

A source is a point with a density whose *type* says what singularity sits there:
a `Number` is a charge, `Dipole(d)` (moment `d`, i.e. strength times direction) a
double-layer source with field `d·∇ₛK`, and a tuple of densities the sum of its
parts, so a combined single-plus-double layer runs as one FMM. The output type
passed to `evaluate` (`Potential()` or `Gradient()`) says what is computed at a
target. Everything the FMM needs is two functions: `source_field(K, s, t, τ)`, the
field of one source at one point, used by `s2m!`, the near field and the reference
sums, and `target_field(K, s, t, τ, out)`, the output operator applied to it, used
by the near field; `l2t` has one method per output type. The translation operators
never see a source or target, so they are untouched by any of this.

Kernel derivatives (`gradient_t`, `gradient_s = -gradient_t`, `hessian_t`) are
hand-written for the built-in kernels (through a radial-kernel helper for Helmholtz
and Yukawa) and taken by ForwardDiff on the kernel for any other, so user kernels get
dipoles and gradients at once; nested differentiation through that fallback works
when the outer derivative uses ForwardDiff's own tags. The black-box method needs,
per density type, its action on the Chebyshev basis (`accumulate_moments!`; values
for charges, basis gradients for dipoles).

Two identities fall out of this and are tested against each other
(`test/test_sources.jl`): the derivative of the potential with respect to the source
positions along a velocity field V is the dipole FMM with moments τⱼVⱼ, and the
derivative with respect to the target positions is the gradient output dotted with
the target velocity. So a Jacobian-vector product of a layer potential with respect
to its geometry can be formed either with dual positions or as one extra FMM.

Adding a singularity type (a Stokes rotlet or stresslet, say) means a struct, a
`source_field` method, an `accumulate_moments!` method for the black-box method,
and `target_field` methods for the outputs it should support.

### Groups of sources

Several groups of points, each with its own density type and its own outputs, run
as one FMM: `Tree(groups::Tuple)` / `FMM(method, groups::Tuple)` build one tree on
the concatenation, `build_expansions!(state, f, groups, τs)` takes one density
vector per group (`nothing` for a group that is targets only), and
`evaluate_at_sources!(out, f, state, g; output)` evaluates group `g` at its own
points with the output it wants; `evaluate` at arbitrary points is unchanged. No
sort key changes: the tree's stable counting sorts leave every node's points
contiguous, so in the sorted order restricted to one group every node's points of
that group are one contiguous range too (the restriction of a contiguous range to
a subsequence is contiguous), and the tree stores per group the range of every
node in the group's own numbering (`gpoints`), the original index within the group
of every group-local sorted point (`gperm`) and its leaf (`gpoint_node`), computed
from `perm` after flattening (childless nodes from their group counts in sorted
order, nodes with children as the union of their children's ranges); with one
group they alias `points`, `perm` and `point_node`. The state holds one typed
vector of points and densities per group, and every loop over a node's points is a
loop over the groups, unrolled by recursion over the tuple of densities, whose body
is the typed, vectorised one-group loop: the S2M accumulates the groups into one
column (`s2m_accumulate!`, `s2m!` without its zeroing), the near field sums the
groups' ranges of each colleague with the self term excluded in the target's own
group only. So a pair costs exactly its density kind, nothing is zero-padded, and
the far field is paid once; with one group the results are bitwise what they were.
Why not the alternatives (`docs/notes/heterogeneous_sources.md`): every source
carrying every kind, zero-padded, costs 2.2× on velocities and 6–10× once every
target also computes the gradient and pressure a few need; separate FMMs per kind
on their own trees cost 4× the ideal near field, because a small kind's tree is
coarse and the other kinds' targets sum whole colleague ranges of it; a tagged
density per element runs scalar at 1.6–1.9×. The device passes take the same
groups: the device tree takes `group_sizes` and builds the per-group tables from
its `perm` (a flag kernel per group, the package scan, a range kernel reading the
scanned flags at each node's bounds), `DevicePlan(method, groups::Tuple; …)` builds
it from device points, the evaluator carries the group tables, and the S2M and
evaluation kernels take the tuple of sources and the tuple of densities as
arguments (`nothing` for a target-only group) and recurse over them, so every
kernel body is again the typed one-group loop. `device_matvec!(outs::Tuple, plan,
(sources=(…), τ=(…)); outputs=(…))` takes one output array per group, `nothing`
for a group whose output is not wanted, and one output type per group.

## Where extensions plug in

- **Another expansion scheme**: a new `AbstractMethod` with the five operations and
  identity transforms; nothing in the driver changes (this is how `BlackBox` was
  added after `KernelIndependent`, and `SphericalHarmonics`, the analytic Laplace
  method of `docs/harmonics.md`, after the 3D work).
- **Vector kernels** (Brinkman, say): as Stokes is done (`docs/stokes.md`), an
  `SMatrix`-valued kernel with `SVector` densities goes through the same
  `source_field`/`target_field` hooks; kernel matrices are assembled block-wise, the
  method owns the expansion length (the Stokes augmentations), and `Pressure()` is an
  output type evaluating the pressure kernel against the equivalent density.
- **3D**: done through `CubeKernelIndependent{3}` with `Laplace3D`, `Helmholtz3D`,
  `Yukawa3D` and `Stokeslet3D`, `SphericalHarmonics` with `Laplace3D` and
  `Yukawa3D`, and `BlackBox{3}` with any smooth kernel (`docs/bbfmm.md`);
  `KernelIndependent` (circles) is 2D.
  What 3D still needs is memory work on the spectral path (`docs/kifmm.md`).
- **GPU** (KernelAbstractions): the evaluation runs on a device (`src/device.jl`):
  `DeviceEvaluator(fmm, to)` moves the tree data once with a user-supplied array
  mover (`identity`, `MtlArray`, `CuArray`), `device_state(state, to)` the locals,
  sources and densities per evaluation, and the device methods of `evaluate!` and
  `evaluate_at_sources!` run one work-item per target (its leaf's local expansion
  plus the colleague sums, the arithmetic of `evaluate_target`); backends are not
  dependencies, the backend is that of the output array, and the CPU backend
  reproduces the threaded evaluation in the test suite. Measured on an M3 Max in
  Float32 (`bench/gpu/metal_eval.jl`, 10⁵ sources at 200 per leaf): 10⁶ targets in
  0.074 s for Laplace and 0.20 s for Stokes against 0.38 s and 1.65 s on 12 CPU
  threads, the self evaluation at the sources in 6 and 14 ms, uploads of 4–11 ms
  per evaluation. The expansion passes run on the device too
  (`src/device_passes.jl`): `DevicePlan(fmm, to)` holds the folded M2M and L2L,
  the pseudo-inverse factors, one dense translation operator per symmetry class
  of the far offsets (`src/operators/symmetry.jl`: 16 classes in 3D for the cube
  lattices, 34 under the subgroup fixing the `z` axis for the harmonic basis, for
  the circles of the 2D method those of the elements that permute their points, 7
  when the points are a multiple of 4: 17.8 to 19.3 ms for the matvec of 10⁶
  points (24 to 50 points a circle) on the M3 Max in Float32, against 19.4 to 22.0
  ms with an operator per offset,
  applied by signed permutations of the expansion entries on the source and the
  target side, verified against every offset in the tests), the pairs of each class grouped by target (the classes rest on the kernel's
  covariance under the signed axis permutations, `covariant(K)`, true for the radial
  kernels and the Stokeslets; a merely translation-invariant kernel takes one dense
  operator per offset) in chunks of at most 4096 pairs (16384 on CUDA, `_m2l_chunk`), each padded to the power of two above its own
  size (padding every chunk to 4096 cost the 34-class harmonic methods 5× and the
  cube method 4× the real gather and GEMM volume), and exact-size work buffers
  per chunk size. Where the levels share their operators (a homogeneous kernel, by
  a scale per level; the 2D Laplace kernel with the kernel-independent methods, by
  `M2L(w) = M2L(w₃) + C·log(w/w₃)·𝟙𝟙ᵀ`, `docs/boxcode.md`) the pairs of all levels
  from the third on are one such list, and the translations, which read the
  multipoles only, go before the L2L sweep: as many GEMMs as the pairs fill chunks,
  whatever the depth of the tree (`merge_levels`, the default; a kernel with a
  length scale keeps a list per level). The lists themselves are built on the device (`src/device_lists.jl`):
  from the tree's flat arrays (cells, parents, first children, the ghost and
  has-source flags, moved once) one work-item per target counts its far pairs, a
  prefix sum places them and a fill writes them; the pairs are counted per
  (target, class), placed class-major (the class lists of `symmetry.jl`, targets in
  node order) and filled; the runs (one per target and class) come from a
  compaction of the counts and the chunks, six integers each, from the per-class
  totals with their run ranges by binary search in the run starts. The host reads
  back three counts and the chunk descriptors per list, nothing else, and the
  gather and scatter kernels read the chunk's pairs and runs through its
  descriptor. (The first version cut the chunks on the host from the by-target
  lists and uploaded four arrays per chunk, 0.97 of the 1.15 s plan build of 10⁷
  points on the M3 Max; the version before it materialised every pair as a tuple
  and sorted it per class, 12.5 s of a 10⁷-point plan on an H100.) The inputs of
  `device_matvec!` are taken in their original order and gathered into the
  tree's by `perm` on the device (the output is written in the original order
  already); `sorted=true` takes them in the tree's order, as `device_state`
  provides them. The prefix sums of the list build are KernelAbstractions kernels
  of the package (block totals, a recursive scan of them, the blocks scanned with
  their offsets): Metal compiles its reduction kernels (`sum(…; dims)`,
  `mapreduce`) anew for every array shape, 0.15–0.6 s each, which the new level
  sizes of every tree would pay in every plan build. (An earlier version of this
  note blamed MPSGraph; Metal's `accumulate!` does go through it, but takes a few
  milliseconds at a new size.) `DevicePlan(…; verbose=true)` reports the build's stages. On the M3 Max (Metal,
  Float32, sphere points, Stokes cube `p = 4`, 800 per leaf) the plan builds in
  0.07 s at 10⁶ points and 0.22 s at 10⁷ (lists 0.02 and 0.05 s), against 1.3 and
  1.8 s with the lists on the host, and the tree in 0.06 and 0.32 s on 12 threads;
  the matvec takes 0.11 and 0.91 s. With the tree built on the device as well
  (`DevicePlan(method, xs; ppl, bbox, cache)` from points on the device,
  `docs/tree.md`), the plan is 0.14 and 0.31 s all in, nothing of the tree on the host; the bench's
  `tree=device` option runs that path. On an RTX Blackwell (CUDA, 18 host threads,
  the same configuration) the device tree takes 5 ms at 10⁶ points, 36 ms at 10⁷
  and 0.74 s at 10⁸ (10 levels, 6 M nodes), the whole plan 77, 120 and 840 ms, and
  the matvec 24, 149 and 1480 ms (67 M points per second from 10⁷ up; 2 × 10⁸ points fit, 10⁹ do not); the host
  tree there was 0.6–1.0 s at 10⁷. Plans built with one operator cache share the
  operators' device copies (kept in the cache): the cube method's class operators
  (and their low-rank factors, per `tol`), the folded M2M and L2L and the
  pseudo-inverse factors are computed and uploaded by the first plan at a width
  only, so a plan rebuilt every time step for moving points pays its tree, lists
  and buffers: 0.05–0.07 s for 3.6·10⁴ to 1.5·10⁵ points with the Stokes cube
  method at `p = 8` on the M3 Max, against 0.14–0.18 s when every build made its
  own, and 1.5–2.6 s with `tol > 0`. Two behaviours of Metal.jl shape the plan's
  buffers. Its default matrix multiply (an MPSGraph forming `α·A·B + β·C`) reads
  the output at `β = 0`, so a non-finite input would poison every later
  application of a plan (`0·NaN = NaN`); the passes zero the GEMM outputs an
  application writes, one fill per buffer (a launch, 7 μs). It also keeps a compiled graph per GEMM shape, about 0.5 MB each,
  never evicted; the per-level buffers have their column counts rounded up to
  `m·2^e` with `m` in 8:15 (at most an eighth more columns), so plans rebuilt for
  moving points revisit a few shapes instead of adding about two per rebuild.
  `bench/gpu/metal_checks.jl` checks both on Metal, with the build at new point
  counts and the sharing of the operators. The bench scripts evaluate their Float64
  reference on the inputs the run sees: the points and densities rounded to the
  run's precision (a round trip through Float32 in Float32 runs). Against the
  unrounded points a Float32 row shows about 1e-3 on sphere points whatever the
  FMM does (1.1e-3 at 2 × 10⁵, 6e-4 at 10⁶, 9e-4 at 10⁷, which an earlier version of
  this note took for a summation floor): among the targets checked there is a pair
  2e-5 apart, the rounding of the coordinates is 3e-8, so that pair's displacement
  is off by 1e-3 relative and so is the velocity there, which dominates the maximum
  (a Float32 direct sum shows the same 1e-3 for the same reason). On the rounded
  points the Float32 cube `p = 8` run at 2 × 10⁵ is at 1.2e-6 and a Float32 direct
  sum at 1.5e-7, so the column shows the FMM's own Float32 error, floored by the
  pseudo-inverse truncation at `50·eps`. `device_build_expansions!` runs
  the S2M kernel and the GEMMs upward, and downward the translations (per chunk a
  gather, a GEMM and a target-owned scatter), the L2L GEMMs and the pseudo-inverse to the
  densities of the level's real leaves (gathered, transformed, scattered);
  `device_matvec!` adds the self evaluation. Real expansions, or
  complex ones through `DevicePlan(f, to; eltype=ComplexF64)`, which promotes the
  operators (no complex GEMM on Metal); dual numbers take the CPU passes and the
  device evaluation. The harmonic
  methods take the same plan with their own far-field data (`DeviceHarmonic`:
  the scale per level and the recurrence tables, adapted to device arrays), an
  S2M kernel and an evaluation kernel that run the CPU folds, the class
  representatives as the translation operators, four columns per pair for the
  Stokes method with the coupling in the scatter, and no pseudo-inverse stages
  (`docs/harmonics.md`). Measured on an
  M3 Max in Float32 at 10⁵ points, p = 8, 200 per leaf (`bench/gpu/metal_matvec.jl`):
  the matvec in 0.028 s for Laplace and 0.095 s for Stokes against 0.15 s and
  0.75 s on 12 CPU threads in Float32, with the CPU's accuracy against direct
  sums. `DevicePlan(f, to; tol=1e-6)` replaces the class operators by low-rank
  factors (`class_factors`: the far offsets see a smooth kernel, so the Stokes
  operators of rank 889 compress to about 40 at `1e-6`), two GEMMs per chunk
  instead of one: Stokes 0.095 → 0.064 s on Metal at the same Float32 accuracy
  (at `1e-8` the factors keep Float32 noise and the path is slower; Laplace gains
  little, its matvec being elsewhere). The plan (`docs/notes/gpu_plan.md`,
  `gpu_plan_delta.md`) has the remaining items: dual numbers through the device
  passes and chunking the operators at 10⁶ points.

  On CUDA the particle matvec was tuned on an RTX A6000 and an RTX PRO 6000
  Blackwell (`bench/bench.jl dim=3 N=1000000 ppl=800 kernel=laplace device=cuda
  precision=float32 tree=device fast=true`, Laplace cube `p = 8`, ms):

  | points | A6000 before | A6000 after | Blackwell before | Blackwell after |
  |---|---|---|---|---|
  | uniform (5 levels) | 36.2 | 13.1 | 17.7 | 6.2 |
  | circle (6 levels) | 36.2 | 12.2 | 18.1 | 5.9 |
  | clustered (9 levels) | 67.1 | 28.3 | 34.1 | 12.4 |

  The errors against direct sums stay where they were (Blackwell: 4.9e-6, 2.3e-6,
  6.8e-6 against 4.7e-6, 2.3e-6, 6.3e-6). What changed, in the order of its gain:
  - *The self evaluation by leaves* (`_evaluate_leaves!`, `src/device.jl`): a
    workgroup of 32 work-items takes 128 targets of one leaf, four to a work-item,
    and stages the far-field points and each colleague's sources with their
    densities in local memory, tile by tile; the work is a list of (leaf, first
    target) passes sorted by the leaf's colleague points, the costliest first
    (`_eval_items`, built once per plan). The fast-math Laplace kernel takes the
    hardware `rsqrt.approx` through the CUDA extension, and its constant is taken
    out of the loop (the densities scaled as they are staged). The inner loop issues
    8.6 instructions per interaction, about the floor of the `rsqrt` unit. One
    work-item per target, reading its colleagues' sources from global memory
    (`evaluate_at_sources!`), takes 2.6–4× as long. On the CPU backend the same
    items run on Julia threads, each thread taking one at a time with the host's
    loops (`_evaluate_leaves_threads!`): the kernel through POCL took 1.25–2.4 times
    as long on 64 and 96 cores (`docs/notes/ghostfmm_design.md`, open problem 1).
  - *The translations by parent pairs* (`BlockM2L`, `src/volume/device_m2l.jl`, as
    the box code's): a pair of colleague parents P, Q whose children have points
    and sources enough (the product of their counts 32 at least of 64,
    `_BLOCK_FILL`; an empty child's multipole is zero) exchanges the translations of
    all their children in one GEMM column of inner dimension `8n`, instead of about
    58 child pairs of inner dimension `n` each; the gathers and scatters move a
    seventh of the data and the GEMMs run at nearly twice the rate. They take all
    the pairs of the uniform points, 93% of the clustered and 48% of the circle's;
    the rest stays in the lists (`_by_parents` leaves the parent pairs' out of them). `block_m2l=false`
    turns them off.
  - *The empty leaves' lists apart* (`elists`): the pairs whose target has no
    points (52% of the pairs of a million points on a circle, 20% clustered) are
    lists of their own, which `device_matvec!` skips, marking those leaves' locals
    with a NaN; `device_matvec!(…; empty_leaves=true)` and `device_build_expansions!`
    translate them too, for an evaluation away from the points (`evaluate!` at
    targets).
  - *The S2M by tiles* (`_s2m_tiles_kernel!`): a node's sources staged in local
    memory, four check points to a work-item, as the evaluation.
  - *Chunks of 16384 pairs on CUDA*: 14–17% on the Blackwell against 4096, neutral
    to 4% better on the A6000.
  The leaf size of the bench is about the best now: at `ppl` 200, 400 or 3200 the
  matvec is as fast or slower on all three, at 1600 as fast (uniform, circle) or 8%
  faster (clustered). What is left is near the hardware: on the Blackwell the
  uniform case is 2.0 ms of evaluation (about 3·10¹² interactions per second) and
  2.4 ms of GEMMs (125 GFLOP, about 50 TFLOP/s in FP32 without tensor cores). Metal takes the same kernels and has not
  been measured with them.
- **Reverse-mode AD**: the FMM is linear in `τ`, so the pullback with respect to `τ`
  is the FMM with sources and targets swapped and the kernel transposed; position
  pullbacks need the gradient kernel in `s2m!`/`l2t`/near field.
- **Local (near-field-only) evaluators**: a different refinement rule in the builder
  and a label filter in the near-field body.
