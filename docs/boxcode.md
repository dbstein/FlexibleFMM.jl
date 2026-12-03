# The box code

`BoxCode` evaluates the volume potential `u(x) = ∫_Ω K(y, x) f(y) dy` of a density
given as a callable, on a square `Ω`, with the package's tree and translation
passes. Two dimensions and `Laplace2D` so far. The code is in `src/volume/`.

```julia
bc = BoxCode(Laplace2D(), f; bbox=(SVector(0.0, 0.0), 1.0), tol=1e-6)   # method=KernelIndependent
x  = box_nodes(bc)                    # order² × nleaves nodes
u  = volume_potential(bc)             # the potential at them
ws = BoxWorkspace(bc)
volume_potential!(u, bc, g, ws)       # another density on the same tree, in place
v  = evaluate(bc, u, targets)         # the leaf interpolant of u anywhere in the box

dbc = DeviceBoxCode(bc, MtlArray)     # the same plan on a device (Metal: a Float32 kernel)
fd  = MtlArray(bc.density); ud = similar(fd)
volume_potential!(ud, dbc, fd)
```

## Structure

A point FMM applied to a quadrature of `f`, with the singular near interactions
subtracted and corrected afterwards, pays the point near field (a kernel evaluation
per pair of nodes) to throw most of it away. Here nothing is ever a point at run
time. A real leaf carries the values of `f` at its `q × q` first-kind Chebyshev
tensor nodes, that is, a polynomial of degree `q - 1` per variable, and every
operation on a leaf is a fixed matrix applied to that column:

| stage | matrix | built from |
|---|---|---|
| S2M | partial multipole length × `q²`, per width | the method's `s2m_accumulate!` on a Gauss–Legendre rule of the box (`q + 24` points per direction), against each basis function |
| L2T | `q²` × local length, per width | the method's `l2t` of each basis vector at the nodes |
| near | `q² × q²`, per relative position | singular quadrature (`tables.jl`) |

M2M, M2L and L2L are the passes of `fmm.jl`; `upward_pass!` takes its leaf step as
an argument (the point S2M by default) and nothing else in the driver changed. The
S2M and L2T matrices come from the method's own point operators, so a method needs
no code for the box code: the kernel-independent methods (circles, squares) and the
black-box method run as they are. This is the one place a quadrature of `f` meets
the point operators, at build time, where the integrand is smooth (a polynomial
times the field on a check surface at least 0.4 widths away) and the rule exact to
rounding.

### What the ghosts do

The tree is the ghost-cell tree (`docs/tree.md`) built by `Tree(refine, origin, W0)`
from a refinement rule instead of a point count, with every box counted as having
sources. A ghost's density is the restriction of its parent's polynomial to the
quadrant, which is again a polynomial of the same degree: exact, one
`4q² × q²` product per leaf with ghosts. After that a ghost is an ordinary box with
a density of its own, and the near field of a real leaf `B` over a colleague `C` is

- `C` a leaf (ghosted or not) or a ghost: the colleague table of its slot, on `C`'s
  own density (9 tables, the box itself included);
- `C` refined: its four children are leaves (2:1 balance on colleagues), each with
  the table of its position relative to `B` (8 slots × 4 children = 32 tables).

So the direction that classical box codes need separate tables for, a coarse source
next to a fine target (12 positions in 2D, 56 in 3D, plus the X list for the
separated part), does not exist: the fine target sees ghosts on its own level, near
ones through the colleague tables and far ones through the ordinary M2L. The other
direction costs more tables than the classical 12 (56): all the children of a
refined colleague are summed directly, including the separated ones a W list would
take from their multipoles. In the point code that was the price of the ghosts (the
whole source range of a refined colleague, directly); here each is one more product
of the same size as any other. In three dimensions it is 27 + 208 tables, 0.5 GB at
order 8 in Float64, which will need the symmetry classes of `symmetry.jl`.

`Laplace2D` is not homogeneous but obeys `K(λs, λt) = K(s, t) + C·log λ`
(`log_scaling`), so the table of width `w` is `w²·(T̂ + C·log(w)·1ωᵀ)` with `T̂` the
table of the unit box and `ω` the integrals of the source box's basis: one set of
tables for every level and a number per column.

## The tables

`T[i, j] = ∫_S K(y, xᵢ) ℓⱼ(y) dy`, computed as Chebyshev moments of the kernel and
converted to the nodal basis.

*Target inside the source box (the self table).* The box is cut into the four
rectangles with the target as a corner, each into two triangles in Duffy
coordinates `y = x + u·d(v)`, Jacobian `u·h₁h₂`. There `K = K(d(v)) + C·log u`, and
along `u` the integrand is `u` times a polynomial of degree `≤ 2q - 2`, times 1 or
`log u`: Gauss–Legendre and the Gauss rule of weight `-log u` (recurrence from the
moments `1/(k+1)²` in exact rational arithmetic) are exact with `q` points. Along
`v` it is analytic except at `±i·h₁/h₂`, close to the real axis for the thin
triangles of a target next to an edge (a node of order 16 is 0.0024 widths from
it); panels graded dyadically towards 0 keep every panel its own length away.

*Target outside (neighbours).* Smooth but nearly singular. The source box is
subdivided until every piece is at least its own side from the target, which puts
the singularity outside the Bernstein ellipse of parameter `2 + √5` per variable,
with a tensor Gauss–Legendre rule on each piece. The corner construction is not
used here: it would evaluate the basis polynomials up to three widths outside their
box, where they are `~1e12` at order 16.

Checked in `test/test_volume_tables.jl` at orders 4, 8, 12, all at rounding level:
a constant density against the closed form on all 41 tables (`2e-15`), polynomial
densities `-Δ(T_a T_b)` against Green's third identity (`1e-15`), a colleague's
table against the sum of its children's after restriction (`8e-17`), and no change
when every rule is enlarged (`1e-16`). All 41 build in 0.3 s at order 16.

## Tolerances

`tol` is the accuracy asked of `u`, and the three things that produce error are set
from it.

**The tables** have none.

**The method.** `method_for_tolerance(M, K, tol)` picks the parameter of a method
given as a type; `method_tolerance(m)` is the inverse for an instance. The maps
are calibrated on the box code (the far field alone: order 16, a tree far finer
than needed, an exact solution), as upper envelopes of the measured error relative
to `max|u|`:

| method | error | parameter at `1e-3`, `1e-6`, `1e-9`, `1e-12` |
|---|---|---|
| `KernelIndependent` | `10^(-0.55 - 0.2025·nequiv)` | 16, 28, 44, 60 |
| `SquareKernelIndependent` | `10^(-0.1 - 0.87·p)` | 4, 8, 12, 14 |
| `BlackBox` | `10^(-0.05 - 0.755·p)` | 4, 8, 12, 16 |

(The circle method's rate here, `0.63^nequiv`, is slower than the `0.547^nequiv` of
its worst-case translation, by a factor that reaches 100 at 56 points; part of it
is the scale, `max|u|` being smaller than the potential of `|f|` when `f = -Δu`.)

**The refinement.** A box of width `w` is split while `δ·w² > tol·∫_Ω|f|`, where
`δ` is the larger of the tail of its Chebyshev coefficients (the last two shells)
and the error of its interpolant at its children's nodes (those samples become the
children's own when the box is split, so the check costs the evaluations of the
would-be children of the accepted leaves). The weight `w²` is the point: an error
`δ` in `f` on a box of width `w` changes `u` by about `δ·w²·ĝ` (`ĝ ≈ 0.17`, the
potential of a unit density on the unit box), so the criterion is the tolerance in
units of `u`, and the result is aimed at `tol·scale`, `scale = ĝ·∫_Ω|f|` (stored;
at least the size of `u` unless `f` cancels). The obvious criterion, `δ` against
`tol·max|f|`, is in the wrong units. Two Gaussians of equal height in `u` and
widths 0.05 and 0.002 (so `f = -Δu` is 625 times larger on one), in the prototype
of this code, both criteria with their scales given in advance, the Gaussians'
centres refined down to their widths and no other forced depth, far field at
`nequiv = 64`, errors relative to `max|u|`:

| `tol`, order | `δ ≤ tol·max|f|`: leaves, error | weighted by the box: leaves, error |
|---|---|---|
| `1e-3`, 4 | 2479, `3.1e-2` | 889, `6.3e-5` |
| `1e-4`, 6 | 697, `3.3e-3` | 688, `2.5e-6` |
| `1e-6`, 8 | 688, `1.8e-6` | 631, `6.6e-8` |

The narrow feature is over-resolved (it is tall in `f`, but its boxes are small)
and the broad one, whose whole height is below `tol·max|f|` at `1e-3`, is accepted
on coarse boxes. A forced depth hides the second half: with `min_level = 6` (boxes
of 0.03) the first criterion is as accurate as this one on that problem and only
costs leaves (3289 against 1504 at `1e-3`). So does the order of the visits: with a
running maximum of `|f|` instead of the given one, the broad Gaussian was judged
before the narrow peak had been sampled, and the first experiment showed nothing
wrong.

`∫_Ω|f|` is not known before the tree is. The rule runs twice over the same
samples: a first pass that judges each level against the boxes accepted so far plus
the level's own boxes, each integrated on its children's nodes, and whose final
value, on accepted boxes only, is the integral; then the tree is built against that
number. One pass with a running maximum over the boxes visited was the first
version and is wrong: a node on a narrow peak overestimates a coarse box's
integral by the ratio of the areas (the estimates of the same integral ranged from
1.2 to 10.8 between orders), and an inflated scale loosens the tolerance for
everything accepted on that level.

**The order** is not an accuracy parameter: any order reaches any tolerance by
refining. It is a cost. For a smooth density the leaf count goes as `tol^(-D/q)`
and the near field as `q^(2D)` per leaf, least near `q = ½·ln(1/tol)`; the far
field costs per leaf whatever the order, which moves the least total work up, to
about where the unknowns are fewest. `default_order` takes
`2·⌈(2/3)·log₁₀(1/tol)⌉` within 4:16. Unknowns (thousands) and time of one
application for Gaussians of widths 0.05 and 0.01, `min_level = 5`:

| `tol` | `q = 4` | 6 | 8 | 10 | 12 | 16 |
|---|---|---|---|---|---|---|
| `1e-3` | **10.7, 1.4 ms** | 14.6, 1.1 ms | 19.5, 1.1 ms | 28.9, 1.5 ms | 37.7, 1.6 ms | 67.1, 3.6 ms |
| `1e-6` | 156.5, 18.7 ms | 47.7, 5.6 ms | **38.5, 3.5 ms** | 41.2, 3.1 ms | 48.5, 3.5 ms | 74.0, 5.9 ms |
| `1e-9` | | 314.0, 29.0 ms | 121.4, 12.4 ms | 81.7, 8.1 ms | **75.3, 6.8 ms** | 85.5, 8.8 ms |
| `1e-12` | | | 524.6, 43.8 ms | 235.0, 21.1 ms | 148.3, 14.7 ms | **128.5, 15.3 ms** |

The default, in bold, has the fewest unknowns in every row and is the fastest or
within 30% of it (`1e-3`, where the times are a millisecond).

A user who fixes a low order with a tight tolerance gets the left of this table,
correctly and expensively. A density of limited smoothness (a kink) gains nothing
from a high order: refinement runs to `max_level` there, and `unresolved` counts
the boxes left above the tolerance.

What a tolerance cannot do:

- **See a feature between the nodes.** A Gaussian of width 0.0025 was missed
  entirely at order 8 with `min_level = 4` (error of order 1) and found at 5. No
  estimate computed from samples can know what the samples do not show;
  `min_level` is the guard, and it is the user's knowledge of the density.
- **Go below the arithmetic.** `tol ≥ 500·eps`: `1.1e-13` in Float64, `6e-5` in
  Float32 (where the kernel-independent check maps truncate at `50·eps`).
- **Give relative accuracy in a cancelling `u`.** The error is relative to `scale`.

## Checks

`test/test_boxcode.jl`: the coverage invariant of `docs/tree.md` on a rule-built
tree; a polynomial density of degree `< q` on a tree forced to be adaptive (65
ghosted leaves), where every leaf and ghost represents it exactly, against the root
box integrated directly at the target, `6e-16` for the circle and square methods
and `8e-15` for the black-box method; Gaussians with `f = -Δu` at `1e-3`, `1e-6`,
`1e-9` for the three methods, all within `tol·scale` (0.01 to 0.3 of it); other
densities on the same tree, complex and dual; the interpolant; Float32.

## Performance

One application of `volume_potential!` on an M3 Max, 12 threads, Float64, circle
method; the plan is built once and `N` is the number of leaf nodes.

Uniform trees (`min_level = max_level`):

| `tol` | order | `nequiv` | `N` | time | points/s | upward | downward | far (L2T) | near |
|---|---|---|---|---|---|---|---|---|---|
| `1e-6` | 8 | 28 | 1.05 M | 0.032 s | 33.2 M | 0.002 | 0.016 | 0.001 | 0.013 |
| `1e-6` | 8 | 28 | 4.19 M | 0.143 s | 29.3 M | 0.008 | 0.069 | 0.002 | 0.062 |
| `1e-9` | 12 | 44 | 2.36 M | 0.084 s | 28.2 M | 0.004 | 0.027 | 0.002 | 0.049 |
| `1e-12` | 16 | 60 | 4.19 M | 0.163 s | 25.8 M | 0.007 | 0.049 | 0.003 | 0.105 |

The leaf steps (S2M inside the upward pass, L2T, near) are matrix products on
`q^D` columns; the downward pass is the point FMM's own, on a tree with `q^D`
times fewer leaves than points.

Adaptive: 400 Gaussians `u`, widths 0.002 to 0.03, centres in `[0.2, 0.8]²`, random
amplitudes, `f = -Δu`, `min_level = 7`, ten levels. The error is against `u`, at
every leaf node:

| `tol` | order | leaves | ghosts | `N` | error | error / (`tol·scale`) | build | time | points/s |
|---|---|---|---|---|---|---|---|---|---|
| `1e-3` | 4 | 7669 | 6368 | 0.12 M | 3.1e-1 | 0.88 | 0.05 s | 0.008 s | 15.3 M |
| `1e-6` | 8 | 12544 | 11616 | 0.80 M | 1.1e-5 | 0.029 | 0.30 s | 0.034 s | 23.3 M |
| `1e-9` | 12 | 13540 | 11892 | 1.95 M | 1.4e-8 | 0.036 | 0.72 s | 0.090 s | 21.6 M |

Two things this case shows. `scale` is 356 to 394 here and `max|u|` is 4.5: each
Gaussian's density integrates to zero, so `∫|f|` overstates the potential by a
factor of 80, and `tol = 1e-3` is an error of 7% of `max|u|`. The tolerance is
relative to `scale`, which is the only size known before the solve; a user who
wants an error of `ε·max|u|` asks for `tol = ε·max|u| / scale` after a first solve.
And the reference must be the potential of the density *on the box*: with the
centres in `[0.1, 0.9]²` one Gaussian is 3.5 widths from the boundary, its density
outside the box is missing from the integral, and the error against the
free-space `u` stays at `1.6e-5` whatever the tolerance.

## On a device

`DeviceBoxCode(bc, to)` moves the plan of a host `BoxCode` to a device (`to` as for
`DevicePlan`; `src/volume/device_boxcode.jl`). The tree is refined and `f` sampled
on the host, where `f` is a callable; an application runs on the device, and every
stage of it is a gather, a GEMM and a scatter:

| stage | on the device |
|---|---|
| densities | the leaves' into their nodes' columns; the ghosts' by one GEMM with the prolongation, the ghosted leaves of all levels together |
| upward | per level, multipoles = S2M · densities of the childless nodes, then the device plan's own M2M, translations and L2L |
| far | per level, L2T · the leaves' partial locals |
| near, same level | the leaves of all levels through one matrix `[T̂₁ … T̂₉; ω … ω]`, `(q² + 1) × 9q²`, in chunks of leaves: the nine colleagues' densities gathered into a column (zero where a colleague is missing or refined), one GEMM, and the result added to the leaf's column times its `w²`, the last row times `C·log w` |
| near, refined colleagues | per colleague slot, the pairs (leaf, refined colleague) through `[T̂ₖ₁ … T̂ₖ₄; ω/4 …]`, the same three steps |

The scaling law is what lets one stacked matrix serve every level: the width enters
as two numbers per leaf in the last kernel. A leaf occurs once in each list, so the
additions of a launch never meet. The host code's 41 lists per level would be as
many GEMMs per level here; the stack is one per 4·10⁶ gathered values.

For this `device_passes.jl` changed in three places. The leaf steps of the passes,
where the data enter and leave, are arguments of `_device_passes!`: the point code's
(`device_build_expansions!`) are the S2M kernel with the upward pseudo-inverse, and
the downward pseudo-inverse to the densities the evaluation reads; the box code's
are one GEMM each, with the pseudo-inverses folded into `S2M` and `L2T` in the
order `docs/kifmm.md` folds them into M2M and L2L (projected on the singular
vectors before the inverse singular values scale). The fold is 2 to 8% of an
application of 10⁶ nodes or more and 7 to 25% of a small one, and changes the
potentials at rounding level in either precision. And `DevicePlan` takes `chunk`,
the most pairs of a translation GEMM: with the 20 coefficients of an expansion at
this tolerance, the plan's 4096 leaves the translations bound by their launches,
and 32768 (the box code's default; 8192 to 65536 measured) is 1.2 to 2.3 times
faster overall.

The third: the translations of all levels are one list. They read the multipoles
only, so they can all go before the L2L sweep, which then adds each level's
finished partial locals to its children's; and the levels share their operators,
by a scale for a homogeneous kernel and for the log kernel by the scaling law
again. Between equivalent densities and check potentials an operator is a kernel
matrix, so `M2L(w) = M2L(w₃) + C·log(w/w₃)·𝟙𝟙ᵀ` (to `1.2e-15` of the operators
built per level, circles and squares): the plan keeps the operators of level 3
with a column of ones, and the gather appends to a pair's multipole its sum times
its level's `C·log(w/w₃)`, computed once per node before the translations. A tree's
translations are then as many GEMMs as its pairs fill chunks, whatever its depth:
for the adaptive tree below 13 instead of 56 with the squares and 40 instead of
320 with the circles. `DevicePlan(…; merge_levels=false)` keeps a list per level,
as kernels with a length scale and low-rank factors of a log kernel do. Two
smaller things were found with the same profile of that tree. A `copyto!` between
device arrays is a blit that waits on Metal, 0.14 ms a call against 0.01 ms for a
kernel launch, and the passes made 19 of them (2.7 of 13.6 ms): the range copies
are kernels now, and L2L adds into the nodes' partial locals without a buffer per
level. And a GEMM output is zeroed only where an application writes it (87 fills
before, 7 μs each).

Metal on an M3 Max, Float32, `tol = 1e-4`, one application
(`bench/gpu/metal_boxcode.jl`; the best of 0.5 s of them, the first ones after the
host's threaded work taking up to twice the steady time); the host is the same box
code on 12 threads, also in Float32:

| tree | method | order | `N` | host | Metal | points/s | error / (`tol·scale`) |
|---|---|---|---|---|---|---|---|
| uniform | circles | 8 | 1.05 M | 0.019 s | 0.0082 s | 128 M | 0.23 |
| uniform | circles | 8 | 4.19 M | 0.090 s | 0.025 s | 166 M | 0.063 |
| uniform | squares | 6 | 9.44 M | 0.48 s | 0.064 s | 147 M | 0.032 |
| uniform | squares | 8 | 1.05 M | 0.043 s | 0.0062 s | 168 M | 0.23 |
| uniform | squares | 8 | 4.19 M | 0.127 s | 0.020 s | 208 M | 0.030 |
| uniform | squares | 8 | 16.8 M | 0.54 s | 0.078 s | 216 M | 0.030 |
| uniform | squares | 12 | 2.36 M | 0.063 s | 0.0085 s | 277 M | 0.050 |
| uniform | squares | 16 | 4.19 M | 0.17 s | 0.0125 s | 337 M | 0.032 |
| adaptive, 400 Gaussians, 10 levels | circles | 6 | 0.31 M | 0.011 s | 0.0070 s | 44 M | 0.19 |
| adaptive, 400 Gaussians, 10 levels | squares | 6 | 0.31 M | 0.050 s | 0.0048 s | 64 M | 0.19 |
| adaptive, 400 Gaussians, 9 levels | squares | 8 | 0.42 M | 0.027 s | 0.0043 s | 96 M | 0.039 |

The potentials agree with the host's to Float32 rounding (`1e-6` to `4e-6` of
`max|u|`), and with the exact solution as the host's do. Of the 0.020 s at order 8
and 4.19 M nodes, the near field takes 0.006 s (700 M nodes/s), the densities
0.001 s, and the plan's passes with the leaf GEMMs the rest. The application of a
small tree is bound by the number of its launches, not by arithmetic, and what
remains of them is per level (M2M, L2L and the leaf steps): 3.6 ms for an adaptive
tree of 9 levels and 2.3·10⁴ nodes, which the host with circles does in 1.3 ms.
With lists per level (the first version) that floor was 11 ms with the squares
and 25 ms with the circles, the levels times the class operators, 7 against 40
(one per offset); the squares remain the faster method on a device in every row
measured, while the circles are the faster on the host.

Metal has no Float64, so `tol ≥ 6e-5` there. The suite runs the device code on
KernelAbstractions' CPU backend in Float64, where it reproduces the host's
potentials to `1e-13` (`test/test_device_boxcode.jl`: adaptive and uniform trees,
every list cut into several chunks, complex and dual densities, a non-finite
density followed by a clean one).

## Decided against

- **The host's lists per table on the device** (41 per level, a GEMM each): the
  launches are what a device application waits for; the stacked tables take all
  levels in one GEMM per chunk of leaves.
- **Refining on the device**: `f` is a host callable, and a build is 0.1 to 0.5 s.
- **A method chosen by the backend** (squares on a device): the method is the
  user's, and the measurements above say which to pass.
- **Tables from an anti-Laplacian and Green's identity** (boundary integrals of
  `log` against polynomials, in closed form): specific to the kernel, where the
  Duffy construction needs its scaling law only. It is what the tests check the
  tables against.
- **The log term of a translation per pair**: as a row of ones in the operator
  with a second read in the scatter, or as a sum over the multipole in the gather,
  the merged list was 10 and 20% slower than the lists per level at 1.7·10⁷ nodes.
  Computed once per node it is never slower.
- **One list for the levels' M2M, L2L and leaf GEMMs**: M2M and L2L are recursions
  over the levels, three launches each a level; the leaf GEMMs of the adaptive tree
  (4 levels with leaves) take 0.2 ms each, arithmetic and not launches.
- **One stacked GEMM for the eight refined-colleague slots** on a device
  (`(q² + 1) × 32q²`, zero blocks for the slots not refined): on Metal 16% faster
  on a tree of 2·10⁴ nodes, 3 to 4% at 3·10⁵, 8% slower at order 16. A leaf at a
  coarse-fine interface has 2.1 refined colleagues of 8 on average, so the stack
  is mostly zeros, and the whole stage is 0.35 to 0.65 ms. The classes of the
  slots under the symmetries of the square (two: edge and corner) would take the
  launches without the zeros; that is left for the 3D tables, which need the
  permutations (Next).
- **A W list** (the separated children of a refined colleague through their
  multipoles): a second mechanism to save products that cost what every other near
  interaction costs.
- **Folding the restriction into coarse-to-fine tables**: 32 more tables to save
  one product per ghosted leaf.
- **A shared `OperatorCache` between box codes**: the cache snaps a root box to its
  widths, which would evaluate `f` outside the box asked for.
- **Legendre nodes**: the first-kind Chebyshev grid is the one `chebyshev.jl` and
  the black-box method already have.

## Next

Three dimensions need the tables (Duffy on pyramids, where `1/r` against the
Jacobian `u²` leaves a polynomial and no special rule), the weighted scale
`max_B w_B^a ∫_B|f|` in place of `∫_Ω|f|` for a kernel of homogeneity `a`, and the
symmetry classes for the 235 tables (13 classes; the same permutations give a
device its refined-colleague pairs by class of slot, 3 in 3D and 2 in 2D, instead
of by slot). `docs/notes/volume_codes_report.md` compares with PVFMM's volume code
and volumential, and measures the truncated leaf bases. Stokes needs matrix-valued tables and a
matrix `log_scaling`. Gradients of `u` need tables of the kernel's gradient (the interpolant's derivative
loses a factor `q²/w`).
