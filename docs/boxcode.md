# The box code

`BoxCode` evaluates the volume potential `u(x) = ∫_Ω K(y, x) f(y) dy` of a density
given as a callable, on a square or a cube `Ω`, with the package's tree and
translation passes: `Laplace2D`, `Laplace3D` and the Stokeslets of both
dimensions. The code is in `src/volume/`.

```julia
bc = BoxCode(Laplace2D(), f; bbox=(SVector(0.0, 0.0), 1.0), tol=1e-6)   # method=KernelIndependent
x  = box_nodes(bc)                    # order^D × nleaves nodes
u  = volume_potential(bc)             # the potential at them
ws = BoxWorkspace(bc)
volume_potential!(u, bc, g, ws)       # another density on the same tree, in place
v  = evaluate(bc, u, targets)         # the leaf interpolant of u anywhere in the box

dbc = DeviceBoxCode(bc, MtlArray; eltype=Float32)   # the same plan on a device, in Float32 (Metal has no Float64)
fd  = MtlArray(Float32.(bc.density)); ud = similar(fd)
volume_potential!(ud, dbc, fd)

b3 = BoxCode(Laplace3D(), f3; bbox=(SVector(0.0, 0.0, 0.0), 1.0), tol=1e-4)   # method=CubeKernelIndependent{3}
bs = BoxCode(Stokeslet3D(), g3; bbox=(SVector(0.0, 0.0, 0.0), 1.0), tol=1e-3)  # g3 returns three components
us = volume_potential(bs)             # 3·order³ × nleaves, component major
vs = evaluate(bs, us, targets)        # an SVector{3} per target
```

## Structure

A point FMM applied to a quadrature of `f`, with the singular near interactions
subtracted and corrected afterwards, pays the point near field (a kernel evaluation
per pair of nodes) to throw most of it away. Here nothing is ever a point at run
time. A real leaf carries the values of `f` at its `q^D` tensor nodes, Gauss–Legendre
by default (see The nodes), that is, a polynomial of degree `q - 1` per variable,
and every operation on a leaf is a fixed matrix applied to that column:

| stage | matrix | built from |
|---|---|---|
| S2M | multipole length × `q^D`, per width | the method's `s2m_accumulate!` on a Gauss–Legendre rule of the box (`q + 24` points per direction), against each basis function (a homogeneous kernel with a kernel-independent method: one width, the others multiples of it); then the level's check-to-multipole map (`partial_to_multipole!`), folded in |
| L2T | `q^D` × local length, per width | the method's `l2t` of each basis vector at the nodes (a kernel-independent method: the kernel from its equivalent surface to the nodes) |
| near | `q^D × q^D`, per relative position up to symmetry | singular quadrature (`tables.jl`) |

M2M, M2L and L2L are the passes of `fmm.jl`; `upward_pass!` takes its leaf step as
an argument (the point S2M by default) and nothing else in the driver changed. The
box code's leaf step writes the multipoles themselves (`writes_multipoles`): for a
kernel-independent method the multipole is shorter than the check data (152 values
against 728 at `p = 6` in 3D), so the fold cuts the leaves' product about five
times and takes the check-to-multipole map off every box of the level; it was 0.08
s of a 1.1 s application on 12k leaves at order 8. The
S2M and L2T matrices come from the method's own point operators, so a method needs
no code for the box code: the kernel-independent methods (circles, squares, cubes)
and the black-box method run as they are. This is the one place a quadrature of
`f` meets the point operators, at build time, where the integrand is smooth (a
polynomial times the field on a check surface at least 0.4 widths away) and the
rule exact to rounding.

Two shortcuts where the method's structure is known, for the build alone, each
checked against the general path (`test/test_boxcode.jl`). A kernel-independent
method's local expansion is a density on its equivalent surface of `N` points, so
its L2T matrix is the kernel from that surface to the nodes, `N·q^D` values; the
`l2t` of each unit vector sums over the whole surface for every one of them,
`N²·q^D`, and was three quarters of a build in 3D at order 8. And for a
homogeneous kernel of degree `a` the same methods' check surface scales with the
box (`rescale`), so the S2M of width `w` is `w^(D+a)` times that of width 1: level
3 is computed and the finer levels are multiples of it. `Laplace3D` and
`Stokeslet3D` qualify. No 2D kernel does (the log), and the black-box method's
moments scale otherwise: those are computed per width.

### The nodes

A leaf's nodes are the Gauss–Legendre points per direction (`nodes = :legendre`, the
default) or the first-kind Chebyshev points (`:chebyshev`, the default until the
measurements below). The choice enters through the 1D points and `VI`, the inverse
of the Chebyshev Vandermonde at them (condition number √2 on Chebyshev points, 2.1
to 2.7 on Gauss–Legendre ones from 4 to 16): the tables, the prolongation, `ω`, the
S2M and L2T, the refinement rule and `evaluate` follow from those two. The
coefficients stay Chebyshev's, so the refinement's tail and `degree` mean the same
thing on either; the work of an application is the same on the same tree.

Gauss–Legendre is the default because the potential is more accurate. The error of
`u` at a target is `∫K·(f - p_f)`, `p_f` the leaves' interpolant; away from a leaf,
where `K` is smooth, it is set by the low moments of `f - p_f` on the leaf, and on
Gauss–Legendre nodes the moments `∫p_f·x^k` are Gauss sums of `f·x^k`, exact for
`f` of degree `2q - 1 - k`, against `q - 1` for Fejér's rule on Chebyshev nodes. The
interpolation error of `f` itself, what the refinement controls, is about the same
on both. On volumential's 2D problem on uniform trees at `q = 4`, Gauss–Legendre
leaves converge by about 64 per halving of the width against 19 for Chebyshev ones,
and reproduce volumential's own errors (whose leaves are Gauss–Legendre) to two
digits; on the 3D benchmarks the error is 1 to 2.3 times lower on the same tree, 15
times on the papers' Gaussian at `1e-3`, and reaching a given error takes 4 to 10%
fewer leaves on the sixty Gaussians (`docs/notes/volume_benchmarks.md`). Only the
mapping from `tol` to the delivered error turns that into time.

### The near field, without ghosts

The tree is the colleague tree of `docs/tree.md`, built by `Tree(refine, origin, W0;
ghosts=false)` from a refinement rule instead of a point count, with every box
counted as having sources, and without the ghosts: 2:1 balance on colleagues holds
as before. The near field of a leaf `B` is

- over a colleague `C` that is a leaf: the colleague table of its slot, on `C`'s
  density (9 tables in 2D and 27 in 3D, the box itself included);
- over a colleague `C` that is refined: its children are leaves (2:1 balance on
  colleagues), each with the table of its position relative to `B` (8 slots × 4
  children = 32 tables; 26 × 8 = 208 in 3D);
- over a leaf `P` among the colleagues of `B`'s parent: the table of a source of
  twice `B`'s width at its position (8 slots × the 4 positions of `B` in its parent =
  32 tables; 208 in 3D).

The third kind is the second reversed: `B` is a child of a refined colleague of
`P`, and by 2:1 balance those pairs are exactly the leaves among the colleagues of
`B`'s parent. A classical box code splits them into coarse-neighbour tables (12
positions in 2D, 56 in 3D) and an X list for the separated ones, the coarse box's
density to the fine target's local expansion. Here all of them are direct, each
one product of the same size as any other, as the separated children of a refined
colleague (a classical W list) are in the second kind. Everything else reaches `B`
through the translations: every pair of leaves is covered exactly once, by the near
field, a coarse table or one M2L (`check_coverage`, `test/test_coverage.jl`). In
three dimensions it is 27 + 208 + 208 positions, 0.9 GB of tables at order 8 in
Float64 and 10.6 GB at order 12; they are 22 tables up to the symmetries of the cube
(below).

The tree used to be the ghost-cell tree of the point code: a leaf with a refined
colleague got `2^D` ghost children carrying its polynomial restricted to them
(exact, one `2^D·q^D × q^D` product per such leaf), which the fine leaves saw as
colleagues of their own level, and whose multipoles went through the M2L. The
ghosts multiplied the nodes of a 3D tree by 1.7 to 2.8, and by ablation on the benchmark
problems their prolongation, S2M, near pairs and translations were 9 to 32% of a 3D
application on the host and 17 to 28% on Metal (10 to 25% of a 2D one on the host).
A coarse table does in one product per pair what a ghost did in `2^D` near products,
its S2M and its share of the M2L. (The coarse tables were once decided against as 32
more tables to save the prolongation alone, the smallest of those costs.)

`Laplace2D` is not homogeneous but obeys `K(λs, λt) = K(s, t) + C·log λ`
(`log_scaling`), so the table of width `w` is `w²·(T̂ + C·log(w)·1ωᵀ)` with `T̂` the
table of the unit box and `ω` the integrals of the source box's basis: one set of
tables for every level and a number per column. `Laplace3D` is homogeneous of
degree -1 and its table of width `w` is `w²·T̂`. In general the factor is `w^(D+a)`
for a kernel of homogeneity `a` (0 with a logarithm; `table_scaling`).

## The tables

`T[i, j] = ∫_S K(y, xᵢ) ℓⱼ(y) dy`, computed as Chebyshev moments of the kernel and
converted to the nodal basis by `VI` (The nodes).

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

### Three dimensions

For a kernel homogeneous of degree -1 (`Laplace3D`, `Stokeslet3D`).

*Target inside.* The cube of half side `ρ` centred at the target, `ρ` the target's
distance to the boundary of the source box, is cut into its 8 octants and each into
3 pyramids with the target as apex: `y = x + u·ρ·d(v, w)`, `d = (1, v, w)` up to the
axis and the signs, Jacobian `u²ρ³`. There `K = K(ρd)/u`, so along `u` the integrand
is `u` times a polynomial of degree `≤ 3q - 3`: Gauss–Legendre is exact with
`⌈(3q - 1)/2⌉` points, and there is no special rule. Over `(v, w) ∈ [0, 1]²` it is a
polynomial times a function analytic up to `±i`, and the pyramids of a cube about
its own centre are not thin: no panels either (`q + 10` points). The rest of the
source box, up to 26 boxes around that cube, does not hold the target and is taken
as for a target outside. (The 2D construction, the box cut at the target into boxes
with it as a corner, has thin pyramids for a target next to a face and would need
graded panels in two variables.)

*Target outside.* As in 2D: a box is bisected along its long sides until its longest
side is at most its distance from the target, and takes a tensor Gauss–Legendre
rule (`q + 10` points), its moments by one product per direction.

### Symmetry classes

A signed permutation `g` of the axes (the 8 of the square, the 48 of the cube;
`symmetry.jl`) maps the nodes of a box to its nodes, `i ↦ π_g(i)`, and for a kernel
invariant under it (`covariant`)

    T_{g·c}[π_g(i), π_g(j)] = T_c[i, j]

with `c` the centre of the source box. So one table is kept per class of centres
(`NearTables`): the box itself and one colleague per number of axes it is displaced
along (3 classes in 2D, 4 in 3D), the children of refined colleagues by their
offsets in quarters of the width, sorted (`(3,1)`, `(5,1)`, `(3,3)`, `(5,3)`,
`(5,5)` in 2D; 9 in 3D), and the coarse sources, whose centre is `-2` times that of
the fine source of the reversed pair, so that their classes and stabilisers are the
fine sources' (5 and 9). That is 13 tables for the 73 positions of the square and
22 for the 443 of the cube, 0.5 GB at order 12, with for every position its class
and the permutation that takes the class's table to it. Of a table only the rows of one
target node per orbit of the stabiliser of its centre are computed (for the self
table, a node in 8 or in 48), and the rest are copies.

A class is applied to all its pairs in one product, the leaves of every level
together: the tables are the unit box's, and a target's width enters as two numbers
of its column, `w^p` and `C·log w`. For a pair at `g·c`, the source's density is
gathered as `X[j] = f[π_g(j)]`, `Y = T̂_c·X`, and the target takes `u[i] +=
Y[π_g⁻¹(i)]`. With a list per level and class, the 2D lists of the fine and coarse
sources were 70 to 190 columns long on the 400 Gaussians and their products ran at
50 to 200 GFlop/s, against 160 to 370 for the colleagues'. One list per class
made the near field 3 to 24% faster there (the application 3 to 16%), and the 3D
near field 2 to 21% (the application 2 to 8%). A kernel without the symmetries (none in the
package; `test/test_volume_tables.jl` has one) gets every position as its own
class.

The host applies the classes in 3D only. In 2D it expands them to the 73 tables
(`expand_tables`, 38 MB at order 16, four times that for the Stokeslet) and moves
whole columns: a permuted gather or add is an indexed loop that does not vectorise
and takes twice the time of the plain one, and in 2D those two loops are a third
to a half of the near field (a pair costs `q⁴` in the product against `q²` to move).
By class the 2D near field was up to 40% slower between orders 4 and 16, and up to
twice as slow with a sign per entry; that was measured with the loops on one thread
and the product on twelve. In 3D the ratio is `q⁶` to `q³`, but on one thread the
loops were still a third to two thirds of the near field (12k leaves, orders 6 to
10, the product at 680 to 740 GFlop/s). The gather and the add now run on the
threads too, each over its own columns of a piece, as PVFMM's U list does them: a
target's pairs are contiguous in a list, and the add's ranges start and end at a
change of target, so no two threads write one column and the result is the serial
one bit for bit.

### Vector fields

A kernel of `C` components (`ncomp`; the Stokeslets, `C = D`) takes a density that
returns `C` numbers (an `SVector` or a tuple), and a leaf's column holds `C·q^D`
values, component major: row `(a - 1)·q^D + i` is component `a` at node `i`. The
table is

    T[(a, i), (b, j)] = ∫_S K_ab(y, xᵢ) ℓⱼ(y) dy,

each block the table of the scalar kernel `K_ab` by the quadratures above
(`KernelEntry`), which ask a scaling law of the kernel and nothing else. The
logarithm of `Stokeslet2D` multiplies the identity (`log_scaling`), so the term
`C·log(w)·ωᵀf_a` is added per component. The L2T acts per component; the S2M
matrix is the method's own on unit charges along
each axis.

The symmetry is `K(g·s, g·t) = g·K(s, t)·gᵀ`, so `g` acts on the components as
well as on the nodes, with its signs: `Π_g` takes `(g.perm[a], i)` to `(a, π_g(i))`
with the sign `g.sign[a]`, and

    T_{g·c}[Π_g(I), Π_g(J)] = s_g(I)·s_g(J)·T_c[I, J].

The classes are the same 13 and 22, the gather is `X[J] = s(J)·f[Π(J)]` and the
target takes `u[I] += s(I′)·Y[I′]`, `I′ = Π⁻¹(I)`. A sign belongs to a component,
so the loops go a component at a time with the sign outside. The scalar code is
this one with a single component and a sign of one.

For the refinement `δ` is the largest of the components', `|f|` the Euclidean
norm, and `ĝ` the largest row sum of the diagonal blocks of the self table.

Checked in `test/test_volume_tables.jl`, all at rounding level. In 2D at orders 4,
8, 12: a constant density against the closed form at all 73 positions (`2e-15`),
polynomial densities `-Δ(T_a T_b)` against Green's third identity (`1e-15`), a
colleague's table against the sum of its children's after restriction (`8e-17`), a
coarse table against the sum of the tables of the coarse box's children, of the
target's width (colleagues of the target or separated from it), after restriction
(`5e-16`), and no change when every rule is enlarged (`1e-16`). In 3D at orders 4,
6, 8, the same five (the closed form, the potential of a uniform cube, at all 443
positions; Green's identity on a table of every class; the coarse sums on a table
of every coarse class; `7e-15` the largest), and at ten positions the table
expanded from its class against the one computed with no symmetry. The 22 tables
build in 0.04, 0.19, 0.58 and 3.6 s at orders 4, 6, 8 and 12 (the 13 without the
coarse sources in 0.02, 0.07, 0.21 and 1.6 s). The Stokeslet tables (2D at orders 4 and 8, 3D at 3 and 4): a
constant density against the closed form for every entry of the kernel at every
position (the potential of a uniform box, and its second moments `∫ rₐr_b/r^D`),
the trace against the Laplace tables (`Σ_a T^{aa} = T_Lap + w²/(4π)·1ωᵀ` in 2D for
a source of width `w`, with the package's constant; `2·T_Lap` in 3D), the
children's sum, the coarse sums, the classes against the tables computed directly,
and the rules enlarged; `1e-15` throughout.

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
| `CubeKernelIndependent{3}` | `10^(0.1 - 0.85·p)` | 4, 8, 12, 16 |
| `KernelIndependent`, `Stokeslet2D` | `10^(-0.1 - 0.18·nequiv)` | 20, 36, 52, 68 |
| `SquareKernelIndependent`, `Stokeslet2D` | `10^(-0.6 - 0.744·p)` | 4, 8, 12, 16 |
| `BlackBox`, `Stokeslet2D` | `10^(-0.4 - 0.70·p)` | 4, 8, 13, 17 |
| `CubeKernelIndependent{3}`, `Stokeslet3D` | `10^(0.5 - 0.815·p)` | 6, 8, 12, 16 |

(The circle method's rate here, `0.63^nequiv`, is slower than the `0.547^nequiv` of
its worst-case translation, by a factor that reaches 100 at 56 points; part of it
is the scale, `max|u|` being smaller than the potential of `|f|` when `f = -Δu`.)
The cubes of 3D and the Stokes rows were calibrated on one tree and density, the
parameter varied against a large one. The first four rows serve every other
kernel, the Stokes rows the Stokeslets (`_calibration`). The circles with 16
points fail for `Stokeslet2D`, in the point
FMM as here (a relative error of `4e5`, where 12, 14, 18 and 20 points behave):
the map gives 20 in its place, and the cause is open.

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
about where the unknowns are fewest, and measured, past it. `default_order` takes
`s + 4` within 8:16 in two dimensions, `s = 2·⌈(2/3)·log₁₀(1/tol)⌉` (near the fewest
unknowns, which was the rule), over six densities and the circle and square methods
(`docs/notes/volume_benchmarks.md`, "The refinement constant and the order in 2D").
Unknowns (thousands), time of one application and error over `tol·scale` for
Gaussians of widths 0.05 and 0.01, `min_level = 5`, `KernelIndependent`, the
refinement at `√10·tol`:

| `tol` | `q = 4` | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|
| `1e-3` | 9.0, 3.3 ms, 0.03 | 12.8, 1.2 ms, 0.03 | **20.2, 1.2 ms, 0.03** | 29.8, 1.3 ms, 0.03 | 38.6, 1.3 ms, 0.03 | 52.5, 1.8 ms, 0.03 | 67.8, 2.4 ms, 0.03 |
| `1e-6` | 81.7, 14.9 ms, 0.17 | 35.9, 6.4 ms, 0.20 | 30.2, 2.6 ms, 0.19 | 37.9, 1.9 ms, 0.21 | **45.9, 1.8 ms, 0.22** | 61.9, 2.4 ms, 0.22 | 79.4, 3.4 ms, 0.23 |
| `1e-9` | 2635, 388 ms, 0.23 | 221.8, 21.2 ms, 0.33 | 92.0, 8.6 ms, 0.37 | 69.4, 5.8 ms, 0.40 | 68.8, 4.2 ms, 0.37 | 74.3, 3.2 ms, 0.39 | **84.0, 3.7 ms, 0.41** |
| `1e-12` | | 2125, 204 ms, 0.47 | 416.5, 26.4 ms, 0.57 | 187.6, 12.9 ms, 0.63 | 134.1, 8.7 ms, 0.66 | 106.6, 6.5 ms, 0.62 | **120.1, 7.0 ms, 0.65** |

The default, in bold, is the fastest or within 16% of it; the fewest unknowns are
2 to 4 orders lower, up to 2.8 times slower (`1e-3`, order 4). The error does not
depend on the order.

A user who fixes a low order with a tight tolerance gets the left of this table,
correctly and expensively. A density of limited smoothness (a kink) gains nothing
from a high order: refinement runs to `max_level` there, and `unresolved` counts
the boxes left above the tolerance.

**In three dimensions** the criterion is `δ·w² > tol·m` again (`w^(D+a)`, the
factor of the tables), but `m` cannot be `∫_Ω|f|`: the kernel decays, and what a
mass `μ` adds to `u` depends on how concentrated it is, `ĝ·μ/w` for a box of width
`w` holding it (`ĝ ≈ 0.18`, the largest potential of a unit density on the unit
cube at its nodes). So `m = max_B ∫_B|f| / w_B` over the boxes of the tree, the
root included, and `scale = ĝ·m`: the potential of the most concentrated mass at
its own distance. For a kernel of homogeneity `a` it is `max_B w_B^a ∫_B|f|`, which
is `∫_Ω|f|` at `a = 0` (the scale and the tree of a 2D problem are unchanged). The
first pass gives it from the integrals of the accepted boxes, summed into their
ancestors. For two Gaussians of widths 0.06 and 0.03 and `max|u| = 1`, `scale` is
0.63 to 0.68 from `tol = 1e-2` to `1e-6` (the errors are in Performance).

The refinement in three dimensions takes `10·tol` (`_refinement_slack`). The
criterion bounds a leaf's share of `u` by `δ·w²`, and the error the tree actually
leaves is far below it. Over six densities (one, two and sixty Gaussians, a
Gaussian with a narrow one beside it, a wave packet, a Stokes flow), `tol` from
`1e-2` to `1e-8` and orders 5 to 12, the largest error from the tree alone was 0.1
of the rule's tolerance, and the error of the result was the far field's floor at
the calibrated `p` (up to 0.67 of `tol`). No plan went over `tol` with the factor up
to 31.6; some did at 100. 10 keeps the tree's share at most `tol` in the worst case
seen, and the applications are 1.2 to 3.3 times faster (1.8 in geometric mean) at
the same error (`docs/notes/volume_benchmarks.md`, "The refinement constant in 3D").
The order rule and `p` were rechecked against the same data: the fastest `p` is the
calibrated one at every tolerance, and the best smooth order rule gains 10% over
`default_order`, within the noise of the measurements.

In two dimensions the refinement takes `√10·tol`. The bound is close to tight there:
over the same kind of problems (`tol` from `1e-2` to `1e-12`, orders 4 to 16, the
circle and square methods) no plan went over `tol` at `√10`, and at 10 the sixty
Gaussians went over by up to 1.5 at `1e-2` to `1e-3`, an error of the tree that a
larger `p` does not lower. With the order four higher, the applications are 1.6 to
1.9 times faster in geometric mean (2 to 6 from `1e-2` to `1e-6`, 1.0 to 1.5
beyond) at the same worst error.

The order in three dimensions is `s` within 6:12. The floor: a leaf of
order 4 has 64 nodes, and the translations of the cube method cost per leaf many
times what those do, so fewer and larger leaves pay. Unknowns (thousands) and
time of one application, `Laplace3D`, two Gaussians of widths 0.06 and 0.03:

| `tol` | `q = 4` | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|
| `1e-2` | 198, 0.115 s | **189, 0.050 s** | | | |
| `1e-3` | 518, 0.26 s | **487, 0.14 s** | 445, 0.12 s | | |
| `1e-4` | 2183, 2.36 s | **821, 0.43 s** | 947, 0.36 s | | |
| `1e-6` | | 5162, 3.66 s | **2327, 1.20 s** | 2108, 1.07 s | 1792, 1.07 s |
| `1e-8` | | | 8312, 6.79 s | 4838, 3.41 s | **3933, 3.09 s** |

The default is within 20% of the fastest order of its row, and from `1e-3` to
`1e-6` the fastest counting one build with one application; the build grows with
the order (at `1e-4`, 0.39 s at order 6 and 0.53 s at 8; at `1e-6`, 0.89, 1.4 and
2.5 s at 8, 10 and 12). Two orders more than the 2D rule everywhere was the first
choice and is not it: it gains 5 to 15% per application at `1e-4` and `1e-6`, for
a longer build and tables 3.8 times the size at `q = 8` (`(q + 2)⁶/q⁶`).

For `Stokeslet3D`, whose tables are nine times as large, the same rule: 0.49 and
0.24 s at orders 4 and 6 for `1e-2`; 4.2, 1.6 and 1.0 s at 4, 6 and 8 for `1e-3`,
with builds of 1.6, 2.0 and 4.7 s; 3.0 and 2.3 s at 6 and 8 for `1e-4`, with
builds of 2.4 and 4.7 s; at `1e-6` orders 8 and 10 apply in the same time (to the
10% between runs), with builds of 6.9 and 13 s. Order 8 is the faster to apply at
`1e-3` and `1e-4`, by a third and a fifth, for twice the build and 245 MB of
tables in place of 44 MB: `order = 8` asks for it, and the default stays one
rule for both kernels.

The cap: the 13 tables of order 16 are 1.7 GB, and by the count above
(`tol^(-3/q)` leaves of `q⁶` each) the near field at `1e-12` is the same work at
12 and at 16.

What a tolerance cannot do:

- **See a feature between the nodes.** A Gaussian of width 0.0025 was missed
  entirely at order 8 with `min_level = 4` (error of order 1) and found at 5. No
  estimate computed from samples can know what the samples do not show;
  `min_level` is the guard, and it is the user's knowledge of the density.
- **Go below the arithmetic.** `tol ≥ 500·eps`: `1.1e-13` in Float64, `6e-5` in
  Float32 (where the kernel-independent check maps truncate at `50·eps`). A device
  in Float32 under a Float64 plan stops at a few `1e-6` of `scale` with the Laplace
  kernels and at `1e-5` with `Stokeslet3D` (the device's section).
- **Give relative accuracy in a cancelling `u`.** The error is relative to `scale`.

### The planner

`plan_boxcode(kernel, f; bbox, tol, device, eltype)` (`src/volume/plan.jl`)
chooses the order, the basis (tensor, or total degree `q + 1` to `q + 3`), `p` and
the refinement tolerance for `Laplace3D` and `Stokeslet3D`, with the cube method or
the black box ("The planner takes the black box", in "The black box in 3D" below).
`BoxCode(kernel, f; …, plan=:estimate)` builds its choice, and
`DeviceBoxCode(plan)` builds a device plan. It refines `f` at each order, predicts
each tree's error off the nodes as `E/S ≈ κ·η + (far(p) + ρ)·max|u|/S`, and predicts
its time from wisdom measured on the machine (`calibrate_boxcode`). It then keeps
the fastest candidate predicted within `tol`. The head of `plan.jl` describes the
tables κ, far and ρ.

**The Stokeslet** (measured 2026-12-10; the scripts, logs and tables are in
`bench/volume/error_model`):
- **Orders:** 6 to 12. Its tables at order 12 take 4.4 GB.
- **κ:** 0.9 to 2.1 times Laplace's at the same order and basis.
- **Far field:** the measured far field is above the method's own envelope
  (`10^(0.5 - 0.815·p)`) at four of the five `p` from 4 to 12, by up to 2.3 times. So
  the planner's far field for the Stokeslet ends at the measured `p = 12`. Laplace's
  continues by its envelope, which bounds its measurements.
- **Float32 rounding:** it grows with `p`, unlike Laplace's: 2e-6 to 7.5e-6 of
  `max|u|` at `p ≤ 6`, and 3.65e-5 at `p = 8`. So a Float32 Stokeslet plan stops at
  about 3e-5 of `S`, and tighter tolerances are refused.

**Wisdom** is kept per kernel, backend, threads, element type and BLAS. Without the
Stokeslet's own, the planner takes Laplace's scaled to three components, with a
warning. On an RTX A6000 (Float32), over 36 Stokeslet applications, the predicted
time over the measured time was:
- 0.65 to 1.36 (median 1.12) with Laplace's scaled;
- 0.86 to 1.09 (median 1.00) with the Stokeslet's own. Its calibration
  (`calibrate_boxcode(kernel=Stokeslet3D(), device=CuArray, eltype=Float32)`) took
  41 minutes.

The bench's flows on the A6000 in Float32, with the Stokeslet's own wisdom (the
error off the nodes in `tol·scale`; `bench/volume/bench.jl problem=flow,flowmany
plan=rule,estimate`):

| problem | `tol` | rule: plan, time, error | planner: plan (q, n, p), time, error |
|---|---|---|---|
| flow | `1e-3` | 6, tensor, 6: 4.8 ms, 0.61 | 9, 11, 6: 4.2 ms, 0.48 |
| flow | `1e-4` | 6, tensor, 6: 13.0 ms, **1.36** | 9, 11, 6: 7.1 ms, 0.25 |
| flowmany | `1e-3` | 6, tensor, 6: 81.1 ms, **1.05** | 7, 9, 6: 66.7 ms, 0.51 |
| flowmany | `1e-4` | 6, tensor, 6: 149 ms, **1.40** | 8, 10, 6: 114 ms, 0.35 |
| flow, flowmany | `1e-5` | 8, tensor, 8: 48 and 568 ms, 1.22 and 1.16 | refused: the floor is 3.5e-5 and 2.9e-5 of `S` |

The planner is 1.1 to 1.8 times faster and within `tol` throughout. The rule goes
over `tol` in four of the six cases it runs, and the cause is its tree, not its
`p`. On the host in Float64, the rule's trees at `1e-3` and `1e-4` give the same
errors at `p = 6`, 8 and 10 (1.36 to 1.38 for flow at `1e-4`; 1.06 and 1.36 to
1.40 for flowmany). The refinement constant (`10·tol`) was set on Laplace, and the
Stokeslet's κ is up to 2.1 times Laplace's. Planning was slow on the
large problems: 239 s for flowmany at `1e-4`, against a 28 s build, and 163 s for
Laplace's "many" at `1e-5` on the same machine; 73 s and 29 s since 2026-12-14
("Setup: the plan and the build", below).

**On the 96-core Genoa node** (2026-12-16, Laplace's wisdom, Float64, OpenBLAS), the
host and the CPU backend (POCL) were calibrated at `-t 94` with the threads pinned
(`JULIA_EXCLUSIVE=1`) and at `-t 96` unpinned: 10 to 11 minutes on the host, 21 to 22
on the CPU backend. The fit's nonnegative least squares (`_nnls`) had dropped
coefficients that fell below a tolerance in the units of its columns: on the host the
near field's calls (~10³) and its `r²·pairs` (~10¹³, relative to the time) set it near
1, and every near-field coefficient from order 10 up came out zero, the model's time
0.02 to 0.57 of the measured. The x86 host wisdom measured before 2026-12-16 (the
Icelake node's of 2026-12-14 too) has these zeros; the shipped M3 Max wisdom, Metal's,
CUDA's and the CPU backend's do not. `_nnls` now scales its columns to unit norm, and
the host's unit trees are 0.67 to 1.23 of the measured but the smallest (64 leaves,
0.24 to 0.55 at the high orders). The bench's planned runs (`bench/volume/bench.jl
problem=paper,two,many,flow tol=1e-3,1e-5 plan=estimate`; flow is the Stokeslet's,
from Laplace's wisdom scaled), predicted over measured time:

| wisdom, session | paper 1e-3, 1e-5 | two | many | flow |
|---|---|---|---|---|
| host, Genoa's, `-t 94` pinned | 0.75, 0.65 | 0.66, 0.67 | 1.02, 1.19 | 1.42, 1.28 |
| host, Genoa's, `-t 96` | 0.79, 0.62 | 0.63, 0.56 | 1.04, 1.12 | 1.37, 1.01 |
| host, the shipped M3 Max's, `-t 96` | 1.10, 0.76 | 2.0, 1.79 | 3.50, 3.62 | 1.97, 2.42 |
| CPU backend, Genoa's, `-t 94` pinned | 1.10, 0.50 | 0.70, 0.82 | 1.48, 1.39 | 0.97, 1.15 |
| CPU backend, Genoa's, `-t 96` | 0.85, 0.63 | 0.75, 0.66 | 1.38, 1.80 | 1.07, 0.86 |
| CPU backend, of 2026-12-14 (before the near field by threads), `-t 96` | 2.9, 1.27 | 1.81, 1.04 | 1.54, 1.73 | 1.42, 1.50 |

The times are near; the choices are no better. At `-t 96` the host's own wisdom chose
as the shipped one in four cases, faster in two ("many 1e-5" 129 ms against 143,
"flow 1e-3" 43 against 50) and slower in two ("paper 1e-5" 18.5 against 14.5, "two
1e-5" 27 against 22); the CPU backend's chose as its wisdom of 2026-12-14 in six,
slower in two ("two 1e-5" 28.7 against 25.2 ms, "flow 1e-5" 188 against 161), both a
higher order on fewer leaves. The model's error depends on the tree's size, and it is
larger than the candidates' differences: on the CPU backend the unit trees ran 0.38 to
1.53 of the model by stage. The passes (`pass[1] + pass[2]·m2l`) are underpredicted on
the adaptive trees of 428 to 1562 leaves (0.32 to 0.9) and overpredicted on the
largest (4096 leaves, 1.3 to 1.5): each level reads the translations' operators again,
about 1.9 ms a level at `p = 8` and 5.5 at `p = 10` fitted as a term of their own,
which a line in the translations' count cannot follow. The near field by threads is
underpredicted on the 64-leaf tree (0.38 to 0.63; some 27 tasks for 94 threads) and
overpredicted by 1.2 to 1.3 on the largest, and "many" (14 to 16 thousand leaves) is
four times the largest unit tree. The scripts' logs: `bench/method_comparison/logs/planner_genoa.log`.

The Stokeslet's 3×3 blocks could be applied with fewer products, by their symmetry
or as four Laplace far fields. Measured on an RTX A6000 at the planner's plans, the
first would gain at most 1.13×, and the second at most 1.4× at `tol ≈ 1e-3` with a
loss at `1e-4`, so neither is built: `docs/notes/stokes_operator_split.md`.

### Setup: the plan and the build

Measured on the A6000's host (ccblin013, a 16-core Cascade Lake, 2026-12-14), the plan
and the build of the bench's cases (`bench/volume/bench.jl device=cuda
precision=float32 plan=estimate`, in seconds; "before" from the runs of 2026-12-09 and
2026-12-10 on the same machine, flow's build from `BoxCode` alone before the change):

| problem | `tol` | plan, before | plan, now | build, before | build, now |
|---|---|---|---|---|---|
| two | `1e-3` | 3.5 | 1.3 | 0.7 | 0.7 |
| two | `1e-5` | 11.2 | 3.5 | 3.3 | 3.4 |
| many | `1e-3` | 44.6 | 6.8 | 1.1 | 1.1 |
| many | `1e-5` | 163 | 29 | 4.6 | 3.3 |
| flow | `1e-3` | | 3.0 | 19 | 13 |
| flowmany | `1e-4` | 239 | 73 | 28 | 21 |

The plans are the same, to the bit: the candidates and their predicted errors and
times (`bench/method_comparison/plan_ref.jl` compares them). What changed:

- **The refinement's estimates on every thread.** A box's `∫|f|` (over its children's
  samples) and its error estimate δ were computed on one thread, `∫|f|` anew for every
  rung and both passes. Now `∫|f|` is kept per box for the order (it depends on the
  samples alone, like them), and both are computed for a level's boxes on all threads
  before its decisions. On "many" at `1e-5` (16 threads) they had taken about 70 of the
  plan's 131 s.
- **Balanced threads.** The sampling of `f` costs most near its features (a Gaussian
  within its cutoff): a contiguous share a thread left threads idle. The sampling and
  the estimates now take work in turn (`_balanced`).
- **The planner's trees without interaction lists.** The planner counts its trees
  (colleagues, parents, leaves); the lists took about 10 s of "many" at `1e-5`
  (`Tree(refine, …; lists=false)`).
- **The tensor product** (`_mode_apply!`) vectorized: the loop within runs over
  contiguous entries, 1.4 to 4.9 times faster, the same bits.

What a plan now takes is mostly `f` itself: on "many" at `1e-5`, the sampling at the
nodes of every order it examines (eight, 6 to 13) is about 11 s of 29 on 16 threads,
the estimates about 4 and the trees about 6. Fewer orders or rungs would change the
plans.

**The Stokeslet's tables** took most of its build: 14 s of 19 at order 9 (842 MB) and
21 s of 32 at order 10 (1.6 GB), 16 threads. Their quadrature's subdivision is of the
geometry alone, so in three dimensions the nine blocks now share it: the kernel is
evaluated once a point for all of them, where each block had its own quadrature
(`KernelEntry`, which evaluated the whole 3 × 3 kernel for one entry). The tables are
the same to the bit, and take 7.6 s at order 9 and 12 s at order 10. The contractions
remain nine a point; of what is left the self table's singular part is the most (its
moments added a point at a time).

**The session keeps the tables** a box code holds while one holds them: a box code of
the kernel, order and basis built while another is alive takes them without the build
(`near_tables`, by kernel, order and nodes; `_boxcode`, those of its basis, with a
degree on its coefficients). The reference is weak: dropped with the last box code
that holds them, so a session does not keep gigabytes of tables it no longer uses. A
Stokeslet box code of order 10 then builds in about 5 s instead of 32. With its order's
tables at hand, what a Stokeslet build takes is the cube's level operators (2 s at
order 10, `p = 8`), the S2M of each level (1.8 s) and, with a degree, the tables on its
coefficients (2.8 s, kept with them). `calibrate_boxcode` builds its tables anew
(`near_tables(…; cache=false)`), as it times them.

## Checks

`test/test_boxcode.jl`: the coverage invariant of `docs/tree.md` on a rule-built
tree, with the ghosts and without, and the tree without them as the tree with them
less its ghosts; a polynomial density of degree `< q` on a tree forced to be
adaptive (564 pairs with a coarse source, from 65 leaves), where every leaf
represents it exactly, against the root
box integrated directly at the target, `6e-16` for the circle and square methods
and `8e-15` for the black-box method; Gaussians with `f = -Δu` at `1e-3`, `1e-6`,
`1e-9` for the three methods, all within `tol·scale` (0.01 to 0.3 of it); other
densities on the same tree, complex and dual; the interpolant; Float32. In 3D: a
polynomial density on a tree forced to be adaptive, with every one of the 22
classes in use, against the root box integrated directly, to five times the cube
method's tolerance at `p = 10`; the permuted loops against the table in full, the
log term with them (which no box code takes: 2D has its tables in full and 3D no
logarithm); the weighted mass on trees where it is known, and a unit density on a
cube of width 2 (`scale = 4ĝ`); Gaussians at `1e-3` and `1e-6` within `tol·scale`;
the same generic paths, and no allocations in the box code's own stages. Stokes: fields `u = ∇^⊥ψ` (2D) and `∇ψ × e` (3D) with `ψ` and a
pressure `p` sums of Gaussians and `f = -Δu + ∇p`, so that `u` is the potential of
`f` with the Stokeslet, and the pressure checks that a gradient in `f` adds
nothing; in 2D at `1e-3`, `1e-6`, `1e-9` for the three methods and in 3D at `1e-2`
(and `1e-3` at order 4), within `tol·scale`; a vector polynomial on an adaptive
tree against the root box integrated entry by entry; the generic paths as above.

## Performance

One application of `volume_potential!` on an M3 Max, 12 threads, Float64, circle
method; the plan is built once and `N` is the number of leaf nodes. The tables of
this section are with the OpenBLAS Julia ships. Under Accelerate (`use_accelerate()`,
`docs/framework.md`) the 3D applications are 1.8 to 2.1 times faster for Laplace and
1.5 to 2.3 for the Stokeslet, the near field and the pseudo-inverse transforms being
products; the 2D ones 1.0 to 1.8 times, more at higher order, none at order 4. The
device applications do not change, so the device's lead over the host in 3D falls
from 6–11 times to 3.4–5. The rows below were measured on the tree with ghosts:
without them (The near field, without ghosts) the 3D applications are 6 to 36%
faster on the host and up to 27% on Metal (two rows of twelve level or 3% slower),
the 2D ones on the 400 Gaussians 2% slower to 11% faster on the host and 8% slower
to 2% faster on Metal, and the 3D tables take 2.3 to 2.8 times as long to build
(`docs/notes/volume_benchmarks.md`, "The coarse tables in place of the ghosts").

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

Three dimensions, `Laplace3D` with the cube method, everything from `tol`: two
Gaussians `u` of widths 0.06 and 0.03, `f = -Δu`, adaptive trees of 6 to 8 levels.

| `tol` | order | `p` | leaves | `N` | build | time | points/s | upward | downward | far (L2T) | near | error / (`tol·scale`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1e-2` | 6 | 4 | 876 | 0.19 M | 0.18 s | 0.051 s | 3.7 M | 0.003 | 0.022 | 0.001 | 0.019 | 0.025 |
| `1e-3` | 6 | 4 | 2255 | 0.49 M | 0.23 s | 0.128 s | 3.8 M | 0.008 | 0.057 | 0.001 | 0.059 | 0.29 |
| `1e-4` | 6 | 6 | 3802 | 0.82 M | 0.37 s | 0.475 s | 1.7 M | 0.041 | 0.292 | 0.005 | 0.115 | 0.034 |
| `1e-6` | 8 | 8 | 4544 | 2.33 M | 0.96 s | 1.17 s | 2.0 M | 0.134 | 0.517 | 0.025 | 0.455 | 0.064 |

A uniform tree of 4096 leaves takes 0.30 s at order 6 (0.88 M nodes, 2.9 M/s) and
0.68 s at order 8 (2.10 M, 3.1 M/s). The translations of the cube method are 45
to 60% of an application. The box code's own stages allocate nothing and stay within the buffers of
`BoxWorkspace`, 0.2 GB at order 8: a product is 2²⁰ numbers or 8 boxes per node,
whichever is more, and a buffer at most 2²⁴ numbers.

The Stokeslets, everything from `tol`; `N` counts the components. In 2D a flow of
two Gaussian stream functions of widths 0.05 and 0.02 with a pressure (`scale`
127 to 136, `max|u| = 21`), adaptive trees of 8 and 9 levels:

| method | `tol` | order | parameter | leaves | `N` | time | error / (`tol·scale`) |
|---|---|---|---|---|---|---|---|
| circles | `1e-3` | 4 | 20 | 538 | 17 k | 3.3 ms | 0.058 |
| circles | `1e-6` | 8 | 36 | 463 | 59 k | 8.0 ms | 0.065 |
| circles | `1e-9` | 12 | 52 | 376 | 108 k | 17.2 ms | 0.077 |
| squares | `1e-3` | 4 | 4 | 538 | 17 k | 3.1 ms | 0.20 |
| squares | `1e-6` | 8 | 8 | 463 | 59 k | 16.7 ms | 0.19 |
| squares | `1e-9` | 12 | 12 | 376 | 108 k | 27.7 ms | 0.22 |
| black box | `1e-3` | 4 | 4 | 538 | 17 k | 1.9 ms | 0.32 |
| black box | `1e-6` | 8 | 8 | 463 | 59 k | 10.1 ms | 0.63 |
| black box | `1e-9` | 12 | 13 | 376 | 108 k | 40.2 ms | 0.10 |

A uniform tree of 16384 leaves at order 8 (2.10 M values) takes 0.13 s with the
circles or the squares, 16 M values/s: 0.072 s of translations and 0.042 s of near
field, whose tables are four times the Laplace ones.

In 3D, a flow `∇ψ × e` of two Gaussians of widths 0.06 and 0.035 with a pressure
(`scale` 16, `max|u| = 13`), the cube method:

| `tol` | order | `p` | leaves | `N` | build | time | values/s | upward | downward | far (L2T) | near | error / (`tol·scale`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1e-2` | 6 | 4 | 876 | 0.57 M | 1.5 s | 0.25 s | 2.3 M | 0.010 | 0.100 | 0.002 | 0.118 | 0.080 |
| `1e-3` | 6 | 6 | 2304 | 1.49 M | 2.3 s | 1.52 s | 0.98 M | 0.152 | 0.922 | 0.025 | 0.394 | 0.024 |
| `1e-4` | 6 | 6 | 4565 | 2.96 M | 2.4 s | 2.81 s | 1.05 M | 0.277 | 1.69 | 0.048 | 0.737 | 0.25 |
| `1e-6` | 8 | 8 | 4992 | 7.67 M | 6.9 s | 7.61 s | 1.01 M | 1.07 | 3.41 | 0.216 | 3.35 | 0.48 |

The translations carry three components and are 40 to 60% of every row. Of the
build at order 8 the tables are 3.1 s and the S2M of one width 0.75 s (a rule of
`32³` points against `8³` basis functions for each of three unit forces); before
the two shortcuts of the Structure section it was 32 s, the L2T matrices three
quarters of it.

### On many-core x86 nodes

The tables above are from 12 threads of an M3 Max. On the cluster's 96-core Genoa
and 64-core Icelake nodes (no SMT, OpenBLAS) the host box code ran at a tenth of
the M3 Max's rate per core: its leaf products went to OpenBLAS with its own
threads, one call per piece of the lists, each call a handoff between Julia's
threads and OpenBLAS's; the spectral M2L took seven thread regions a level; and
OpenBLAS starts with half the cores on a machine without SMT. Three changes (`src/volume/boxcode.jl`,
`src/operators/spectral_m2l.jl`, `src/operators/interface.jl`,
`src/operators/ki_common.jl`):

- **Products by threads.** Where BLAS is not Accelerate and the tree has at least
  four leaves a thread, an application sets BLAS to one thread and runs each leaf
  stage (densities to coefficients, S2M, L2T, the near field, coefficients to
  values) as one region of Julia threads, each with its own columns and its own
  single-threaded GEMMs. On the Genoa node 96 such GEMMs together reach 3.3–5
  TFlop/s, against 1–1.4 for one OpenBLAS call on all its threads
  (`bench/method_comparison/gemm_threads.jl`). The near field splits the targets
  into ranges balanced by their pairs, and each thread runs all 22 classes over its
  range (`_near_threads!`, blocks of `nbt` columns of a per-thread buffer).
  `FLEXIBLEFMM_PRODUCTS=blas` (or `threads`) overrides the choice for a session.
- **The spectral M2L in three regions a level**: by source box (embed, forward
  transform, the box's blocks of the spectrum), by block of frequencies and chunk of
  targets (the Hadamard products), by target box (its blocks back, inverse
  transform, the corrections, extraction), with per-thread transform buffers. It
  had been seven steps, each a region of its own, with the whole level's spectra
  written and read in between.
- **M2M, L2L and the pseudo-inverse transforms** split over Julia threads by rows
  and columns (`_mul_blocks!`) when BLAS has one thread, so that a large operator is
  not read whole by every thread.

The near field by threads agrees with the BLAS path to rounding (≤ 4e-16 relative),
the M2L is unchanged to the printed digits, and the errors of the planned runs below
are identical. Under Accelerate only the M2L's change applies: its DGEMM runs on the
matrix units at the same rate however it is called, so the products stay as they were. `bench/volume/bench.jl problem=paper,two,many,flow
tol=1e-3,1e-5 fast=true plan=estimate`, the shipped M3 Max wisdom, all cores, run time:

| case | Genoa, 96 cores | Icelake, 64 cores | M3 Max, 12 cores |
|---|---|---|---|
| paper 1e-3 | 22.4 → 5.5 ms | 11.1 → 5.2 ms | 4.5 ms |
| paper 1e-5 | 35.2 → 16.5 ms | 23.9 → 15.5 ms | 14.0 ms |
| two 1e-3 | 39.6 → 10.4 ms | 18.9 → 8.9 ms | 12.8 ms |
| two 1e-5 | 74.8 → 24.2 ms | 54.9 → 26.8 ms | 39.8 ms |
| many 1e-3 | 208 → 47 ms | 155 → 55 ms | 125 ms |
| many 1e-5 | 648 → 136 ms | 528 → 208 ms | 525 ms |
| flow 1e-3 | 100 → 50 ms | 91 → 62 ms | 103 ms |
| flow 1e-5 | 241 → 130 ms | 242 → 164 ms | 349 ms |

Per core the x86 nodes are still 2 to 3 times slower than the M3 Max on the largest
problems ("many 1e-5": 0.89 and 0.87 M values/s a core, against 1.83), and the smaller
ones do not fill 64 or 96 cores. The M3 Max's DGEMM runs on its matrix units, and it
has 3 to 5 times the memory bandwidth per core (300–400 GB/s for 12 performance
cores, against about 920 GB/s for 96 on the two-socket Genoa node and 410 for 64 on
the Icelake node), which the gathers and scatters of the near field and the tables
read by every thread are bound by: "flow" (Stokes, `q = 10`) re-reads
22 tables of 13 MB each per thread. Of "many 1e-5" on the Genoa node 59 ms are the
downward pass and 65 the near field; on the Icelake node 94 and 80
(`bench/method_comparison/boxcode_stages.jl`, logs in `bench/method_comparison/logs`).

On a machine with SMT, start Julia with one thread a core: on the 16-core Cascade Lake
workstation (32 hardware threads) the planned runs took 1.27 to 1.37 times as long at
`-t auto` (32 threads) as at `-t 16`, two GEMMs sharing each core's caches and arithmetic.
Capping the products at 16 tasks inside a 32-thread session did not recover it: the tasks
are not pinned, two often land on one core while another idles, and the small stages took
twice as long.

Under MKL or AOCL instead of OpenBLAS the products by threads are still the faster
arrangement. AOCL runs the larger cases 1.2–1.3 times faster on the Genoa node, and
MKL 1.0–1.3 times faster on the Icelake node, with the OpenMP settings and the
measurements in `docs/framework.md`, "Other BLAS libraries".

### The black box in 3D

Every 3D box code above, on the host and on a device, translates with the cube method.
`BoxCode(BlackBox(K; p), f; …)` also builds in 3D, and `DeviceBoxCode` takes it in 2D
and 3D: the plan's compressed translations (by pairs of parents where the tree has enough
of them, else sibling groups and lists by offset; "Parent pairs for the black box",
below) and tensor passes, with the box code's leaf steps (its S2M and L2T, which have no
pseudo-inverse to fold in). It agrees with the host's to 1e-15 of `max|u|` on the CPU
backend. The leaves' order `q` and the black box's `p` are independent, as the cube's
`p` is.

**On the host.** On the planned trees of "two 1e-5",
"many 1e-5" and "flow 1e-5", each method's error against the cube at `p = 12` on the
same tree, and an application's time, ccblin013, 16 threads, Float64
(`bench/method_comparison/boxcode_bb_vs_cube.jl`, `logs/boxcode_bb_vs_cube_ccblin013.log`):

| case | cube `p` 6 | cube `p` 8 | black box `p` 6 | `p` 7 | `p` 8 |
|---|---|---|---|---|---|
| two (Laplace, 1016 leaves) | 40.5 ms, 0.28 | 74.5 ms, 0.006 | 95.2 ms, 2.0 | 127 ms, 0.35 | 151 ms, 0.065 |
| many (Laplace, 15800 leaves) | 485 ms, 0.21 | 780 ms, 0.004 | 469 ms, 1.3 | 622 ms, 0.18 | 993 ms, 0.041 |
| flow (Stokeslet, 890 leaves) | 301 ms, 2.2 | 458 ms, 0.047 | 460 ms, 5.8 | 525 ms, 1.5 | 844 ms, 0.25 |

Errors in `tol·scale`. The black box needs `p` one higher than the cube for the same
error, and at the same error takes 1.3 ("many"), 1.8 ("flow") and 3.1 ("two") times as
long. The difference is in the translations
(`boxcode_bb_stages.jl`, `logs/boxcode_bb_stages_ccblin013.log`): the downward pass
takes 81 against 14 ms on "two", 361 against 212 on "many" and 670 against 247 on
"flow". On the host the cube translates by FFTs on its surface lattice, while the black
box applies dense operators on its `p³` Chebyshev points. The upward pass is 2–2.5
times the cube's, and the evaluation at the leaf nodes 0.4–0.9 times. Compressing the
black box's translations at 0.3·`tol` (below) brings "many" to 1.08 times the cube's
time, but "two" and "flow" stay at 1.5–2 times (`logs/boxcode_bb_vs_cube_cuts_ccblin013.log`,
a busier run). With the floor (below), on Genoa (96 threads) and Icelake (64), the host
black box at its fastest `p` within the tolerance takes 1.2–2.4 times the host cube's
time over "two 1e-5", "many" and "flow" (the "host" column of
`logs/boxcode_bb_pocl_genoa.log` and `logs/boxcode_bb_pocl_icelake.log`).

**The cutoff from the tolerance.** A `BoxCode` built on a `BlackBox` at its default
cutoff compresses the translations no finer than 0.3·`tol` (`_BB_CUT` in
`src/volume/boxcode.jl`): the cutoff is the larger of that and the method's own, a
hundredth of its interpolation error at the level's width. A cutoff given with the
method (`BlackBox(K; p, tol=…)`) is kept. The method's own cutoff is far below a box
code's tolerance: at `p = 7` it keeps rank 133 of 343, against 107 at 3e-6 and 86 at
1e-5. On the A6000, a cutoff at 0.3·`tol` kept every error below 0.83·`tol·scale` over
seven cases, while 1·`tol` went over, to 1.47 (`boxcode_bb_cut.jl`,
`logs/boxcode_bb_cut_a6000.log`).

**On a device the two methods tie.** These tables were measured with the black box's
translations by sibling groups and lists; by parent pairs (below) its applications
take 0.85–0.99 times as long. On an RTX A6000 in Float32, on the trees of the
planner's CUDA plans, the cube by parent pairs (the default) against the black box at
the default cutoff before and with the floor. Times of an application, with the error
against the host's cube at `p = 12` in `tol·scale`, each method at its fastest `p`
within the tolerance (`bench/method_comparison/boxcode_bb_device.jl`,
`logs/boxcode_bb_device_a6000.log` before, `logs/boxcode_bb_floor_a6000.log` with):

| case | cube | black box, method's cutoff | black box, floor 0.3·`tol` | black box / cube |
|---|---|---|---|---|
| paper 1e-3 | `p` 4: 0.299 ms, 0.50 | `p` 4: 0.328 ms, 0.75 | `p` 4: 0.319 ms, 0.70 | 1.07 |
| two 1e-3 | `p` 4: 0.535 ms, 0.24 | `p` 4: 0.607 ms, 0.58 | `p` 4: 0.583 ms, 0.61 | 1.09 |
| two 1e-5 | `p` 6: 1.91 ms, 0.28 | `p` 7: 2.39 ms, 0.35 | `p` 7: 2.15 ms, 0.59 | 1.13 |
| many 1e-3 | `p` 4: 4.21 ms, 0.21 | `p` 4: 4.42 ms, 0.33 | `p` 4: 4.08 ms, 0.39 | 0.97 |
| many 1e-5 | `p` 6: 23.7 ms, 0.20 | `p` 7: 25.5 ms, 0.19 | `p` 7: 23.5 ms, 0.34 | 0.99 |
| flow 1e-3 | `p` 4: 2.80 ms, 0.49 | `p` 5: 3.62 ms, 0.35 | `p` 5: 3.18 ms, 0.41 | 1.14 |
| flow 1e-4 | `p` 6: 7.03 ms, 0.22 | `p` 6: 6.84 ms, 0.59 | `p` 6: 6.15 ms, 0.54 | 0.87 |

(The "flow 1e-4" row's middle column is from `logs/boxcode_bb_cut_a6000.log`.) The
floor takes 3–12% off the black box, which then takes 0.87–1.14 times the cube's time.
The cube's own compressed translations (`compress=true`, with `cut`) win only on "many
1e-5" and "flow 1e-4", by 3–12% (`logs/boxcode_bb_cut_a6000.log`). With the floor an
order above the needed one costs little: the error stays near 0.3·`tol·scale` (0.27 on
"many 1e-3" from `p = 5` to 7), and "many 1e-5" at `p = 9` takes 24.8 ms against 43.2
at the method's cutoff.

The stages (`boxcode_bb_device_stages.jl`, `logs/boxcode_bb_device_stages_a6000.log`,
at the method's cutoff) put the whole difference in the translations: 1.25–3.6 times
the cube's parent pairs (0.85 against 0.39 ms on "two 1e-5", 7.6 against 6.1 on "many
1e-5", 0.99 against 0.27 on "flow 1e-3"). The near field is the same, the leaf steps
take 0.01–0.36 ms with either method, and the black box's tensor M2M and L2L take
about half the cube's dense ones.

**At scale and at high accuracy** the black box keeps up or pulls ahead, each method
at its fastest `p` within the tolerance, with the floor, the cube at odd `p` too.
On an RTX PRO 6000 Blackwell in Float32, on larger problems ("many240": 240 Gaussians;
"flowmany": the Stokeslet's flow of "many"'s 60), with the A6000's CUDA wisdom
(`logs/boxcode_bb_blackwell.log`, `logs/boxcode_bb_odd_blackwell.log`):

| case | values | cube | black box | black box / cube |
|---|---|---|---|---|
| many 1e-3 | 3.3 M | `p` 4: 2.22 ms, 0.21 | `p` 4: 2.17 ms, 0.39 | 0.98 |
| many 1e-4 | 5.8 M | `p` 5: 4.48 ms, 0.17 | `p` 5: 4.22 ms, 0.61 | 0.94 |
| many240 1e-3 | 5.4 M | `p` 4: 3.32 ms, 0.07 | `p` 4: 3.09 ms, 0.17 | 0.93 |
| many240 1e-4 | 10.1 M | `p` 4: 6.16 ms, 0.68 | `p` 5: 7.18 ms, 0.24 | 1.16 |
| flowmany 1e-3 | 13.6 M | `p` 4: 14.4 ms, 0.70 | `p` 4: 14.2 ms, 0.79 | 0.98 |
| flowmany 1e-4 | 26.6 M | `p` 6: 49.3 ms, 0.21 | `p` 7: 40.1 ms, 0.21 | 0.81 |

On an H100 PCIe in Float64, on the host planner's trees, with the reference the cube at
`p = 16` (`logs/boxcode_bb_h100.log`, `logs/boxcode_bb_odd_h100.log`):

| case | values | cube | black box | black box / cube |
|---|---|---|---|---|
| paper 1e-7 | 0.26 M | `p` 8: 0.920 ms, 0.83 | `p` 9: 1.02 ms, 0.39 | 1.11 |
| two 1e-7 | 1.8 M | `p` 8: 3.04 ms, 0.59 | `p` 10: 3.44 ms, 0.49 | 1.13 |
| flow 1e-7 | 6.5 M | `p` 9: 43.2 ms, 0.87 | `p` 11: 31.3 ms, 0.48 | 0.72 |
| paper 1e-9 | 1.2 M | `p` 11: 3.73 ms, 0.30 | `p` 12: 4.05 ms, 0.54 | 1.09 |
| two 1e-9 | 3.2 M | `p` 11: 12.1 ms, 0.21 | `p` 12: 8.95 ms, 0.79 | 0.74 |

The black box needs `p` one to two higher than the cube, and its cost grows more
slowly with `p`: its compressed ranks follow the tolerance, while the cube's dense
parent pairs grow with its surface. On "flow 1e-7" the cube at `p = 9`, 10 and 12
takes 43, 58 and 109 ms, the black box at 10 to 12 26–33 ms. The planner's wisdom has
the cube at even `p` only, so there it would take `p = 10` (58 ms), and `p = 12` on
"paper" and "two 1e-9" (4.07 and 13.7 ms).

**Through KernelAbstractions' CPU backend** (POCL), Float64, on the host planner's
trees, with the floor: the black box's device box code against the host's cube box code
and the cube's device box code, each at its fastest `p` within the tolerance, error in
`tol·scale` (`boxcode_bb_device.jl` with `DEVICE=cpu`, `logs/boxcode_bb_pocl_genoa.log`,
`logs/boxcode_bb_pocl_icelake.log`; `OPENBLAS_THREAD_TIMEOUT=4`):

| case | Genoa, 96 threads: host cube | device cube | device black box | / host | Icelake, 64 threads: host cube | device cube | device black box | / host |
|---|---|---|---|---|---|---|---|---|
| paper 1e-3 | 5.4 ms | 7.8 | `p` 6: 6.8, 0.40 | 1.27 | 5.8 ms | 22.1 | `p` 6: 14.4, 0.40 | 2.47 |
| two 1e-3 | 12.0 | 24.3 | `p` 7: 24.3, 0.36 | 2.02 | 11.2 | 21.6 | `p` 4: 21.0, 0.61 | 1.87 |
| two 1e-5 | 44.2 | 43.2 | `p` 7: 62.4, 0.60 | 1.41 | 35.8 | 66.7 | `p` 8: 61.5, 0.44 | 1.72 |
| many 1e-3 | 49.7 | 73.3 | `p` 7: 63.0, 0.27 | 1.27 | 88.9 | 83.7 | `p` 4: 75.9, 0.39 | 0.85 |
| many 1e-5 | 248 | 268 | `p` 8: 262, 0.26 | 1.06 | 305 | 283 | `p` 8: 292, 0.26 | 0.96 |
| flow 1e-3 | 50.4 | 94.3 | `p` 6: 124, 0.18 | 2.45 | 60.6 | 71.1 | `p` 5: 82.7, 0.41 | 1.36 |
| flow 1e-4 | 146 | 210 | `p` 7: 148, 0.30 | 1.02 | 117 | 147 | `p` 7: 139, 0.30 | 1.18 |

The cube at the planned `p` (4 at 1e-3, 6 below; "flow 1e-4" on Genoa through POCL at
8). On the three largest ("many" and "flow 1e-4") the black box through POCL takes
0.85–1.27 times the host cube's time, and ties or beats the cube through POCL; on the
others 1.3–2.5 times, where launches and the threads' wake-ups weigh most. These machines are noisy at 48–96
threads: the best of five runs still jumps between neighbouring `p` (the host cube on
"paper", Genoa: 5.4 ms at `p = 4`, 54 at 6), so take the ratios to ±20%.

Where the cube's device box code loses its time on the CPU backend (`ka_boxcode_parts.jl`,
`ka_app_timeline.jl`, `logs/ka_boxcode_parts_other_genoa.log`,
`logs/ka_app_timeline_genoa.log`): on Genoa at "many 1e-5", 209 ms against the host's
139. Its translations by parent pairs take 53 ms of products (116 GFlop at 2.2 TFlop/s)
and 8 ms of gathers and scatters, against the host's whole downward pass (FFTs) at 54
ms. FFT translations would save little there; at `p = 8` ("flow 1e-5": 89 ms of
translations against the host's downward pass at 45) at most about 40 of 229 ms. The rest is the near field: its gathers write blocks larger than
the caches (about 300 MB a chunk) and its products read them back, 98–113 ms against
the host's 63, whose pieces stay in cache. The small up and down products run at
130–500 GFlop/s. And the application's time varies from run to run by up to 2 times
("paper": best 15.6 ms, median 33) while its stages, timed with a synchronize after
each, add up to 8.7.

**The planner takes the black box** (2026-12-14). `plan_boxcode(…; methods)` chooses
among `:cube` and `:bb`: by default both when the wisdom has the black box's costs, else
the cube. For the black box it chooses `p` and the translations' cutoff as well, and
`BoxCode(plan)` builds it with that cutoff as its floor.
- **Its error:** `E/S ≈ κ·η + (far_bb(p) + comp·c + ρ)·max|u|/S`. The interpolation's
  `far_bb(p)` and the compression's `comp` (2.0 for Laplace, 2.3 for the Stokeslet, the
  error per unit cutoff; the Stokeslet's 1.5 before 2026-12-15, from `p = 8` and cutoffs
  of 3e-4 and 3e-5 alone, where `p = 12` gave up to 2.26 at 3e-8) were measured against
  the cube at `p = 14`, and ρ on the A6000
  (`bench/volume/error_model/README.md`, "The black box"). The black box needs one to
  two more `p` than the cube for the same far field. Its Float32 rounding does not grow
  with `p` (2–7e-6 of `max|u|`), where the cube's Stokeslet's reaches 3.65e-5 at
  `p = 8`.
- **Its cutoff:** the compression takes a share θ of `tol`,
  `c = θ·tol/(comp·max|u|/S)` (at most 1e-2), with θ = 0.1, 0.3 and 0.6 each a
  candidate. A looser cutoff is cheaper: on the A6000 the translations at `p = 8` cost
  ten times as much at the method's own cutoff as at 1e-3.
- **Its cost:** `calibrate_boxcode(method=:bb)` measures the black box's stages per `p`
  and cutoff (`p` 4 to 8 in Float32, cutoffs 1e-3 to 1e-6 and the method's own), and its
  build, into the wisdom with the cube's. On a device the passes are fitted as a fixed
  part, a part per translation and a part per leaf; on the host as the cube's stages.
  Between measured cutoffs the planner interpolates in `log c`. On the A6000 in Float32
  it took 14 minutes for Laplace and 41 for the Stokeslet. A cube recalibration
  keeps the black box's entries.

On the A6000 in Float32, with the cube's wisdom of 2026-12-10 and the black box's
costs added, measured with its parent pairs (below; 2026-12-15, `cuda_f32_wisdom.toml`)
(`bench/volume/bench.jl device=cuda precision=float32
plan=estimate:cube,estimate:bb,estimate`, `estimate` choosing between them;
`bench/method_comparison/logs/boxcode_plan_bb_pairs_a6000.log`): the
plan (order, degree, `p`), an application's time and the error off the nodes in
`tol·scale`:

| problem | `tol` | the cube | the black box | both: the choice |
|---|---|---|---|---|
| paper | `1e-3` | 8, 10, 6: 0.4 ms, 0.27 | 8, 10, 6: 0.4 ms, 0.27 | the cube, 0.4 ms |
| paper | `1e-4` | 9, 12, 6: 0.6 ms, 0.12 | 9, 12, 8: 0.6 ms, 0.12 | the cube, 0.6 ms |
| two | `1e-3` | 7, 8, 4: 0.6 ms, 0.31 | 7, 8, 6: 0.6 ms, 0.38 | the cube, 0.6 ms |
| two | `1e-4` | 8, 9, 6: 1.1 ms, 0.43 | 8, 9, 7: 1.0 ms, 0.24 | the black box, 1.0 ms |
| two | `1e-5` | 10, 12, 8: 2.9 ms, 0.25 | 9, 11, 8: 2.4 ms, 0.19 | the black box, 2.4 ms |
| many | `1e-3` | 6, 7, 4: 4.4 ms, 0.53 | 6, 7, 6: 4.6 ms, 0.59 | the black box, 4.6 ms |
| many | `1e-4` | 7, 9, 6: 13.2 ms, 0.40 | 6, 7, 6: 10.6 ms, 0.58 | the black box, 10.6 ms |
| many | `1e-5` | 9, 11, 6: 21.0 ms, 0.28 | 9, 11, 8: 20.8 ms, 0.60 | the black box, 20.8 ms |
| flow | `1e-3` | 9, 11, 6: 4.1 ms, 0.48 | 7, 9, 6: 2.7 ms, 0.26 | the black box, 2.7 ms |
| flow | `1e-4` | 9, 11, 6: 7.1 ms, 0.25 | 8, 10, 7: 6.0 ms, 0.37 | the black box, 5.9 ms |
| flowmany | `1e-3` | 7, 9, 6: 66.5 ms, 0.51 | 6, 7, 7: 29.4 ms, 0.33 | the black box, 29.8 ms |
| flowmany | `1e-4` | 8, 10, 6: 116 ms, 0.35 | 6, 7, 7: 89.3 ms, 0.36 | the black box, 89.8 ms |
| flowmany | `1e-5` | refused: the floor is 2.9e-5 of `S` | 8, 10, 8: 525 ms, 0.28 | the black box, 521 ms |

"paper" and "flow" at `1e-5` are refused by both (floors 1.1e-5 and 1.16e-5 of `S` for
the black box, 1.21e-5 and 3.5e-5 for the cube). Every plan is within `tol`. With both
methods the planner chose within 5% of the faster one ("many 1e-3": the black box at
4.6 ms against the cube's 4.4). It took the black box in 10 of the 13 cases, and pays
most on the Stokeslet's flows: 1.5 and 2.2 times faster than the cube at `1e-3`, 1.2
and 1.3 at `1e-4`, and "flowmany" at `1e-5`, which the cube refuses in Float32. The
predicted time over the measured was 0.80–1.11 for the black box's plans and 0.83–1.11
for the cube's.

With the Stokeslet's `comp` raised to 2.3 (2026-12-15) its cutoffs are 0.65 times
these, and the planner's choice for the five flows above took 2.8, 6.3, 31.2, 86.1 and
553 ms: 0.96–1.07 times as long ("flowmany 1e-4" on another tree, faster), the black
box still chosen in each, every plan within `tol` (0.25–0.37 `tol·scale`;
`logs/boxcode_plan_bb_stokes_comp_a6000.log`).

Before the parent pairs, with the black box's costs measured on its sibling groups
(`logs/boxcode_plan_bb_a6000.log`), it took the black box in 8 of the 13, and its
applications took up to 11% longer: "two 1e-5" 2.9 ms, "many 1e-4" 11.7, "flow 1e-4"
6.6, "flowmany 1e-4" 94.0, "flowmany 1e-5" 564. Recalibrated with the pairs, its
fitted cost per translation is 0.74–1.13 times the groups' for Laplace and 0.63–1.09 for
the Stokeslet, per leaf 0.66–0.91 and 0.68–1.41, over the measured `p` and cutoffs, on
the calibration's uniform trees, where the groups are full.

On the RTX PRO 6000 Blackwell with its own wisdom (`cuda_f32_wisdom_blackwell.toml`,
both methods and both kernels, 94 minutes to measure;
`logs/boxcode_plan_blackwell.log`) the planner took the black box in 10 of the 13
cases, every plan within `tol` (0.12–0.58 `tol·scale`), the predicted time over the
measured 0.83–1.18 where it is above 0.5 ms. Against the first Blackwell run of this
box code (2026-12-09, before any of the device work above), the points a second were
3.8 times as many at "two 1e-5" (917 against 244 M/s, 1.1 ms), 5.4 at "many 1e-3"
(1973 against 367, 1.8 ms) and 4.3 at "many 1e-5" (1465 against 337, 8.7 ms).

- **The refinement's rungs are shared by the methods:** of two within `10^(1/8)` the
  tighter is kept. So with both methods the cube's best tree can be a rung tighter
  than with the cube alone ("many 1e-5": 21.7 against 20.9 ms; "two 1e-4": the same
  time).
- **Planning both** took about 5% longer than the cube alone (95 against 89 s on
  "flowmany 1e-4"). "flowmany 1e-5" took 312 s to plan, for 64,331 leaves and 99 M
  values, most of it in refining `f` at the orders it examines.
- **The build** is longer with the black box, whose translations are compressed by
  SVDs: 32 against 14 s for "flow 1e-4" (the Stokeslet at `p = 8`) and 37 against 23
  for "flowmany 1e-4". The planner weighs the build only with a finite `solves`.

**At tight tolerances, in Float64 on an H100** (PCIe, 2026-12-15; its own wisdom, both
methods, the black box measured to `p = 12` for Laplace and `p = 10` for the Stokeslet,
2.5 hours to measure beside the cube's Laplace; `logs/boxcode_plan_h100_f64.log`), ms,
the cube / the black box / the choice of `estimate`:

| problem | `1e-6` | `1e-8` | `1e-10` |
|---|---|---|---|
| paper | 0.7 / 0.9 / cube 0.7 | 1.9 / 2.2 / cube 1.9 | 8.9 / refused / cube 8.9 |
| two | 2.0 / 2.1 / bb 2.2 | 5.7 / 6.1 / cube 5.8 | 16.8 / refused / cube 16.9 |
| flow | 31.3 / 16.8 / bb 16.8 | 122 / refused / cube 122 | both refused |
| many | 28.6 / 24.5 / bb 24.4 | 88.8 / 80.1 / cube 88.2 | not run |

Every plan was within `tol` (0.19–0.78 `tol·scale`). For Laplace the cube is 5–30%
faster on the small problems and the black box 11–17% faster on "many"; for the
Stokeslet the black box took 0.54 of the cube's time at `1e-6`. The black box is
refused where its measured orders stop: its floors are 2.8e-9 and 1.25e-9 of `S` for
Laplace at `p = 12` and 3.6e-7 for the Stokeslet at `p = 10` (1.54e-8 at `p = 12`
since: below), against the cube's 1.15e-9 for "flow". Its build is 1.4–3.5 times the
cube's at these orders (SVDs of the translations). The planner chose within 10% of the
faster: "two 1e-6" the black box at 2.2 against the cube's 2.0, and "many 1e-8" the
cube, predicted 4% faster, at 88.2 against the black box's 80.1. "many 1e-10" ended the
session while planning: the job's memory limit (62.5 GiB) killed it at 66.6 GB resident
(the node's kernel log).

**The Stokeslet past `p = 10`** (2026-12-15). Measured to `p = 12` (its far field
5.74e-8 and 1.54e-8 of `max|u|` at `p = 11` and 12, against 3.82e-7 at 10;
`bench/volume/error_model/README.md`), and its costs on the H100 (`p = 11` at the cutoffs
1e-5, 1e-7, 1e-8 and its own, 44 minutes; `p = 12` at 1e-8 and its own, 6.9e-10, 34
minutes; `calibrate_boxcode(method=:bb, bbps=…)` keeps the other `p`'s entries), the
black box plans the Stokes flows to `1e-7`, ms, the cube / the black box / the choice
(`logs/boxcode_plan_h100_f64_stokes.log`):

| problem, `tol` | the cube | the black box | the choice |
|---|---|---|---|
| flow, `1e-6` | 31.3 (`p` 10) | 18.2 (`p` 10) | bb 18.2 |
| flow, `1e-7` | 59.0 (`p` 10) | 35.8 (`p` 12, cutoff 1.4e-8) | bb 35.9 |
| flow, `1e-8` | 122 (`p` 12) | refused: its floor 1.54e-8 of `S` | cube 123 |
| flow, `1e-9` | refused: its floor 1.15e-9 | refused | refused |
| flowmany, `1e-6` (80–81 M values) | 379 (`p` 8) | 265 (`p` 10) | bb 267 |
| flowmany, `1e-7` (97–118 M) | 784 (`p` 10) | 578 (`p` 11, its own cutoff) | killed |

Every plan within `tol` (0.30–0.67 `tol·scale`), the black box's predicted time
0.97–1.12 of the measured; it takes 0.58–0.74 of the cube's time. Planning "flowmany"
took 11–30 minutes (the refinement's trees on the host), and its last case, the planner
choosing at `1e-7`, was killed at the job's memory limit. On "flow" at `1e-6` it takes
18.2 ms against 16.8 before, its cutoffs 0.65 times as large with the compression's factor at
2.3 (above). Its build at `p = 12` is 2.4 times the cube's (205–212 s against 88; the
translations' SVDs on the host's 8 cores). The calibration holds every entry's operators
at once, each `p = 12` entry 3.4 GB of upward and downward operators besides its
translations, and the build of one needs about 29 GB more: within the job's 62.5 GiB one
process measured `p = 11` (47 GB at its peak), another `p = 12` (48 GB); both in one
were killed.

**Parent pairs for the black box** (2026-12-14). On a device the black box's
compressed translations go by pairs of parents, as the cube's dense ones do
(`BBPairs` in `src/device_bbfmm.jl`; `DeviceBoxCode(…; pairs=false)` keeps the sibling
groups and lists).
- **What a pair is:** a parent P and a colleague Q of it, both with children. The far
  pairs between their children all go through one product: Q's 8 children's compressed
  multipoles (`8·rv` values, one stretch, since a node's children are consecutive) to
  P's 8 children's compressed locals (`8·ru`), by the operator `S_κ` of Q's slot κ
  around P (26 in 3D). `S_κ` is the slot's block of the sibling groups' wide operator,
  zero where two children are neighbours, so the pairs need no new operators and the
  same memory.
- **How it runs:** per batch of up to `lb` pairs per slot, a gather of the source
  blocks, one strided-batched GEMM over the 26 slots (`8ru × 8rv` by `8rv × lb`), and
  per target parent a sum of its slots' results in a fixed order: deterministic, with
  no atomics. The slots are sorted by their pair counts, so a batch's GEMM covers only
  the slots that still have pairs.
- **What it saves:** a sibling group multiplies all 26 slots of a target parent, also
  the colleagues without children. On the A6000's planned trees 27–41% of the groups'
  products were such zeros, and the parents with few children went to lists by offset,
  0.4–1.3 ms more, 3.8 on the largest Stokes case (`bb_m2l_parts.jl`,
  `logs/bb_m2l_parts_a6000.log`). Pairs multiply only the slots with children.
- **The batch width:** each batch reads the whole stack of 26 operators again, so the
  batches are as wide as the memory cap of the lists allows: up to 128 pairs per slot
  the largest count rounded up, past it a multiple of 128 (cuBLAS's tile). On "two
  1e-5" the translations took 2.5 ms at 16 pairs a batch and 0.87 at 128. One GEMM per
  slot instead was no faster on large trees and three times slower on small ones.
- **Where their time goes** (A6000, Float32, on the planner's plans, `bb_pairs_parts.jl`,
  `logs/bb_pairs_parts_a6000.log`): the strided-batched GEMM takes 68–85% of the
  translations, at 16.5–22.5 TFlop/s on all its columns, about half the card's Float32
  peak, and 11–20.5 on the pairs alone (the batches pad them by 1.04–1.57); the per-target
  sums 6–16%, the gathers 3–11%, the compression and expansion (`Vt`, `U`) 5–9%. The
  groups' GEMMs ran at 14–22 TFlop/s on their columns, zeros included.
- **Where they're used:** where every merged level part has on average 16 pairs per
  slot (`_BB_PAIR_MIN`) and the stack fits the groups' budget. Smaller trees keep the
  groups and lists, since a batch's padding there cost up to 3.7 times ("paper", 120
  leaves). The cube's compressed translations (`compress=true`) go by the same pairs.

An application and its translations, groups against pairs, ms, on the planner's
black-box plans (`methods=[:bb]`; order, degree, `p`), and on an H100 in Float64 on
the host cube planner's trees with the black box at a fixed `p`
(`bench/method_comparison/bb_pairs_vs_groups.jl`, `logs/bb_pairs_a6000.log`,
`logs/bb_pairs_blackwell.log`, `logs/bb_pairs_h100.log`):

| case | plan | A6000, Float32: groups | pairs | pairs / groups | Blackwell, Float32: groups | pairs | pairs / groups |
|---|---|---|---|---|---|---|---|
| two 1e-3 | 7, 8, 6 | 0.713 (0.205) | 0.609 (0.088) | 0.85 | 0.427 (0.127) | 0.397 (0.071) | 0.93 |
| two 1e-5 | 9, 11, 8 | 2.82 (1.30) | 2.44 (0.87) | 0.86 | 1.45 (0.56) | 1.28 (0.37) | 0.88 |
| many 1e-3 | 6, 7, 6 | 4.75 (1.55) | 4.72 (1.48) | 0.99 | 2.19 (0.69) | 2.11 (0.59) | 0.96 |
| many 1e-4 | 6, 7, 6 | 11.7 (5.10) | 10.5 (3.93) | 0.90 | 4.80 (2.05) | 4.07 (1.61) | 0.85 |
| many 1e-5 | 9, 11, 8 | 22.7 (7.60) | 21.4 (6.02) | 0.94 | 8.78 (3.07) | 8.19 (2.54) | 0.93 |
| flow 1e-3 | 7, 9, 6 | 3.07 (0.89) | 2.70 (0.52) | 0.88 | 1.62 (0.41) | 1.57 (0.28) | 0.97 |
| flow 1e-4 | 9, 11, 8 | 6.43 (1.41) | 6.15 (1.14) | 0.96 | 3.22 (0.66) | 2.93 (0.42) | 0.91 |
| flowmany 1e-3 | 6, 7, 7 | 33.0 (10.9) | 31.0 (9.11) | 0.94 | 12.6 (4.40) | 12.5 (3.50) | 0.99 |
| flowmany 1e-4 | 8, 10, 7 | 94.8 (27.5) | 84.9 (18.9) | 0.89 | 33.0 (8.29) | 32.4 (7.80) | 0.98 |

On the Blackwell also "many240 1e-3" (6, 7, `p` 5) 3.01 → 2.74 ms and "many240 1e-4"
(6, 7, `p` 6) 6.82 → 6.51. "paper 1e-4" (120 leaves) has too few pairs and keeps the groups.

| case, H100 PCIe, Float64 | plan | groups | pairs | pairs / groups |
|---|---|---|---|---|
| two 1e-7 | 12, 15, `p` 10 | 3.44 (0.86) | 3.29 (0.68) | 0.95 |
| flow 1e-7 | 11, 13, `p` 11 | 31.5 (10.4) | 31.4 (10.6) | 1.00 |
| paper 1e-9 | 16, 19, `p` 12 | 4.04 (1.45) | 3.78 (1.16) | 0.93 |
| two 1e-9 | 13, 16, `p` 12 | 9.08 (3.24) | 8.11 (2.34) | 0.89 |

The translations take 0.43–0.96 times the groups' time on the A6000, 0.56–0.95 on the
Blackwell, 0.72–1.02 on the H100; an application 0.85–0.99, 0.85–0.99 and 0.89–1.00.
The gain is least where the groups were nearly full (the Stokeslet at `p = 11` in
Float64; "flowmany" on the Blackwell) and the products dominate either way. Their errors
are the same: in Float32 5e-7 to 2e-6 of `max|u|` against the host's Float64 box code ("many
1e-5": 2.2e-6 with the groups, 1.7e-6 with the pairs), in Float64 3–8e-15. Against the
groups the pairs differ by 3.5e-16 to 2.6e-15 in Float64.

Not done: the black box's wisdom on the host and in Float64 on a GPU, and on Metal.

## On a device

`DeviceBoxCode(bc, to)` moves the plan of a host `BoxCode` to a device (`to` as for
`DevicePlan`; `src/volume/device_boxcode.jl`). The tree is refined and `f` sampled
on the host, where `f` is a callable; an application runs on the device, and every
stage of it is a gather, a GEMM and a scatter:

| stage | on the device |
|---|---|
| densities | the leaves' into their nodes' columns |
| upward | per level, multipoles = S2M · densities of the childless nodes, then the device plan's own M2M, translations and L2L |
| far | per level, L2T · the leaves' partial locals |
| near, same level | the leaves of all levels through the tables `[T̂ₖ; ω]`, `(q^D + 1) × q^D`, one per colleague slot `k`, in chunks of leaves: the colleagues' densities gathered, a slot to a slice (zero where a colleague is missing or refined), one batched GEMM of the `3^D` products (one GEMM over the slots stacked on the CPU and CUDA, below), and their sum added to the leaf's column times its `w²`, the last row times `C·log w` |
| near, refined colleagues | per class of colleague slots (an edge and a corner in 2D; a face, an edge and a corner in 3D), the pairs (leaf, refined colleague) through `[T̂ₖⱼ; ω/2^D]` of the class's slot `k`, one per child `j`: the children's densities gathered through the pair's permutation, one batched GEMM, and a kernel over the targets' entries that sums the children's products and the target's pairs through the inverse permutations |
| near, coarse sources | per class of colleague slots, the same pairs reversed and grouped by refined colleague: the leaf's density gathered through the pair's permutation, one GEMM with the stacked tables `[T̂ⱼ; 2^D·ω]` of the `2^D` children, `2^D·(q^D + 1) × q^D`, and a kernel over the children's entries that sums their parent's pairs through the inverse permutations |

The scaling law is what lets one set of tables serve every level: the width enters
as two numbers per leaf in the last kernel. A leaf occurs once in the same-level
list. In a class of slots it occurs once per refined colleague of the class, so
there the addition is owned by the target: a work-item is an entry of `u` and
reads the columns of its leaf's pairs, which are contiguous, and a chunk holds
whole targets; so in the coarse stage, where a work-item is an entry of a child
of the refined colleague. The host code's lists, one per class of tables (73 in
2D, 22 in 3D), would be as many GEMMs here; the batch is one per 4·10⁶ gathered
values (1.6·10⁷ on CUDA, On CUDA below). In 3D the tables are `27·q⁶`, `3·8·q⁶` and `3·8·q⁶` numbers, expanded from
the classes at build time (79 MB together at order 8 in Float32, 0.9 GB at order
12).

On Metal the products are batched, one per slot or child, rather than one GEMM over the
slots stacked side by side (`[T̂₁ … T̂₉; ω … ω]`, the first version): Metal's GEMM
sums its inner dimension in Float32 one term after the other, and the stack's is
`3^D·q^D`, 46,656 at order 12 in 3D. On positive data its error grows with that
dimension, `3.4e-6` of `|A|·|B|` at 2,304 to `1.6e-5` at 46,656, where the CPU stays
at `6e-7` and the same product as 27 sums of a slot each is at `6e-7`; on signed
random data it hides (`3e-7` at every size), which is how a first look missed it
(`bench/gpu/metal_gemm_sums.jl`). The batch is one MPS call
(`ext/FlexibleFMMMetalExt.jl`) and as fast as the stacked GEMM at these shapes; the
sum of the slices is in the scatter. The CPU and CUDA, whose GEMMs sum in blocks,
take the stacked GEMM (`_near_concatenated`): a column's slots are gathered one after
another, the tables sit side by side, and one GEMM writes a column's products once,
where the batch writes them once per slot and the scatter reads them that often. On
16 cores of a Cascade Lake workstation in Float64 the same-level stage (gather,
products, scatter) of "many 1e-5" went from 371 to 267 ms and of "flow 1e-5" from 196
to 175, and chunks of 2^25 gathered values on the CPU (`_near_values`; 1024 leaves for
"flow", 4096 for "many", against 512) took them to 239 and 111 (the CPU backend now
runs its near field by threads instead: "On the CPU backend"). On an RTX A6000
in Float32 an application of "paper 1e-3" took 0.348 ms against 0.410, "two 1e-5"
1.95 against 2.12, "many 1e-5" 21.8 against 22.1 and "flow 1e-5" the same, with
errors the same or smaller (`bench/method_comparison/cuda_near_cat.jl`). Other
backends take a GEMM per slice.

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
for the adaptive tree below 13 instead of 56 with the squares, and 40 instead of
320 with the circles while they had an operator per offset (13 with their classes,
on today's tree). `DevicePlan(…; merge_levels=false)` keeps a list per level,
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
code on 12 threads, also in Float32, the best of a second:

| tree | method | order | `N` | host | Metal | points/s | error / (`tol·scale`) |
|---|---|---|---|---|---|---|---|
| uniform | circles | 8 | 1.05 M | 0.017 s | 0.0082 s | 128 M | 0.23 |
| uniform | circles | 8 | 4.19 M | 0.069 s | 0.025 s | 167 M | 0.063 |
| uniform | squares | 6 | 9.44 M | 0.37 s | 0.065 s | 145 M | 0.032 |
| uniform | squares | 8 | 1.05 M | 0.038 s | 0.0061 s | 171 M | 0.23 |
| uniform | squares | 8 | 4.19 M | 0.122 s | 0.020 s | 209 M | 0.030 |
| uniform | squares | 8 | 16.8 M | 0.46 s | 0.078 s | 214 M | 0.031 |
| uniform | squares | 12 | 2.36 M | 0.058 s | 0.0086 s | 275 M | 0.050 |
| uniform | squares | 16 | 4.19 M | 0.12 s | 0.0124 s | 339 M | 0.032 |
| adaptive, 400 Gaussians, 10 levels | circles | 6 | 0.31 M | 0.010 s | 0.0063 s | 49 M | 0.19 |
| adaptive, 400 Gaussians, 10 levels | squares | 6 | 0.31 M | 0.029 s | 0.0043 s | 72 M | 0.19 |
| adaptive, 400 Gaussians, 9 levels | squares | 8 | 0.42 M | 0.026 s | 0.0040 s | 104 M | 0.039 |

The potentials agree with the host's to Float32 rounding (`1e-6` to `4e-6` of
`max|u|`), and with the exact solution as the host's do. Of the 0.020 s at order 8
and 4.19 M nodes, the near field takes 0.006 s (700 M nodes/s), the densities
0.001 s, and the plan's passes with the leaf GEMMs the rest. The application of a
small tree is bound by the number of its launches, not by arithmetic, and what
remains of them is per level (M2M, L2L and the leaf steps): 2.8 ms for an adaptive
tree of 9 levels and 2.3·10⁴ nodes, which the host with circles does in 1.3 ms.
(The refined-colleague pairs by class of slot, in place of a launch per slot, took
that from 3.6 ms and the adaptive rows from 7.0, 4.8 and 4.3 ms.)
With lists per level (the first version) that floor was 11 ms with the squares
and 25 ms with the circles, the levels times the class operators, 7 against 40
(one per offset). The circles' rows above are of that operator per offset, with
which the squares were the faster method on a device in every row measured, while
the circles are the faster on the host. The elements of the square's group that
permute a circle's points give the circles classes too (`circle_symmetry_classes`:
7 when the points are a multiple of 4, as `method_for_tolerance` picks them, 12 for
another even number, 22 for an odd one), and with them the circles take the
squares' time on the device. On today's trees: 5.9 against 8.2 ms at 1.05 M uniform
nodes, 19.0 against 24.0 ms at 4.19 M, and 4.2 against 6.2 ms on the adaptive tree
of the 400 Gaussians (0.25 M nodes with today's refinement constant); the squares
take 5.9, 19.0 and 4.1 ms on the same trees.

Three dimensions, `Laplace3D` with the cube method, the two Gaussians of the host
table on adaptive trees of 5 to 9 levels, Float32 on both sides, the orders and
`p` given:

| `tol` | order | `p` | leaves | `N` | host | Metal | points/s | Metal against the host, of `scale` | error / (`tol·scale`) |
|---|---|---|---|---|---|---|---|---|---|
| `1e-2` | 4 | 4 | 3095 | 0.20 M | 0.078 s | 0.0105 s | 18.8 M | `2.5e-6` | 0.030 |
| `1e-3` | 4 | 4 | 8093 | 0.52 M | 0.158 s | 0.0235 s | 22.1 M | `2.6e-6` | 0.30 |
| `1e-4` | 6 | 6 | 3802 | 0.82 M | 0.283 s | 0.032 s | 25.5 M | `2.9e-6` | 0.040 |
| `1e-4` | 8 | 6 | 1849 | 0.95 M | 0.249 s | 0.024 s | 39.7 M | `1.3e-5` | 0.13 |
| `1e-4` | 12 | 6 | 470 | 0.81 M | 0.213 s | 0.018 s | 44.3 M | `2.2e-5` | 0.22 |

Seven to twelve times the host. At orders 8 and 12 the last column is the device's
arithmetic and not the method's: Metal differed from the host by `1e-5` of `scale`
there, where the CPU backend in the same precision differs by `1e-6`. That was the
stacked GEMM's inner dimension (above); with the products batched, the same rows on
today's trees (`bench/gpu/metal_boxcode.jl`) differ from the host by `0.7e-6` to
`3e-6` of `scale`, and the errors against the exact solution are the host's
(`2.0e-6` against `8.4e-6` before at order 8, `2.4e-6` against `2.5e-5` at 12), at
the same times.

The Stokeslets on Metal, Float32, the flows of the host tables (`tol = 1e-4` in 2D):

| kernel | tree | method | order | `N` | host | Metal | values/s | Metal against the host, of `scale` | error / (`tol·scale`) |
|---|---|---|---|---|---|---|---|---|---|
| `Stokeslet2D` | uniform, 8 levels | squares | 8 | 2.10 M | 0.083 s | 0.0119 s | 176 M | `3.5e-7` | 0.14 |
| `Stokeslet2D` | uniform, 9 levels | squares | 8 | 8.39 M | 0.309 s | 0.039 s | 213 M | `2.0e-7` | 0.14 |
| `Stokeslet2D` | adaptive, 8 levels | squares | 6 | 28.8 k | 0.0057 s | 0.0048 s | 6.0 M | `2.9e-7` | 0.13 |
| `Stokeslet2D` | adaptive, 8 levels | circles | 6 | 28.8 k | 0.0025 s | 0.0174 s | 1.7 M | `2.9e-7` | 0.048 |
| `Stokeslet3D` | adaptive, `tol = 1e-2` | cubes, `p = 4` | 6 | 0.57 M | 0.152 s | 0.0147 s | 38.5 M | `4.7e-6` | 0.080 |
| `Stokeslet3D` | adaptive, `tol = 1e-3` | cubes, `p = 6` | 6 | 1.49 M | 0.80 s | 0.079 s | 18.9 M | `3.0e-6` | 0.037 |
| `Stokeslet3D` | adaptive, `tol = 1e-4` | cubes, `p = 6` | 8 | 2.79 M | 1.25 s | 0.100 s | 28.0 M | `4.9e-6` | 0.38 |

The uniform 2D rows are at the values per second of the Laplace kernel: the same
launches on columns twice as long. The translations of `Stokeslet2D` are lists per
level (the merged list's log law is the scalar one), which the squares bear with
their 7 operators per level and the circles did not with 40: 17 ms for a tree the
host does in 2.5 ms (the circles' row). With their classes the circles have 7 too:
on today's adaptive tree (order 10, 23 k values) they take 3.9 ms on the device
against 11 ms with an operator per offset, the squares 3.8 ms, the host 1.6 ms
with circles. In 3D the device is 10 to 12 times the host.

Metal has no Float64. A plan in Float64 goes to it with `eltype=Float32`: the
tree's coordinates, the operators and the tables are rounded to Float32 on the way,
and the plan's tolerance, order and tree are the host's. The error of `Laplace2D`
against the exact potential is then that of the host down to `tol = 1e-5`, and
`4.5e-7` and `4.2e-7` of `scale` at `1e-6` and `1e-7` (host `1.6e-7`, `1.1e-8`);
for `Laplace3D` it is `9.5e-7` at `1e-6` (host `6.0e-8`). At `1e-3` and `1e-4`,
where a Float32 kernel can build the plan, the two give the same tree and order and
times within 4%. Over the six densities of the 3D calibration at `p = 8` the
device's error stops, whatever the order, at 0.5 to 3.8e-6 of `scale` with
`Laplace3D` and 0.8 to 1.2e-5 with `Stokeslet3D` (the host's below 1e-7 and at
5.5e-7). Single precision sets it: a plan built in Float32 does no better. Below
it a tolerance is not met on the device: `Stokeslet3D` at `1e-5` gives `1.3·tol`.
The device takes the host's order rule and refinement constant (Decided against).
The suite runs the device code on
KernelAbstractions' CPU backend in Float64, where it reproduces the host's
potentials to `1e-13` (`test/test_device_boxcode.jl`: adaptive and uniform trees in
two and three dimensions, the Stokeslets in both, every list cut into several
chunks, complex and dual densities, a non-finite density followed by a clean one,
and the classes of the slots against the tables).

### Translations by parent pairs

With the cube method and a homogeneous kernel, the merged translations go by pairs
of parents (`src/volume/device_m2l.jl`; `DeviceBoxCode(…; block_m2l=false)` keeps
the plan's). The far pairs of a box are the children of its parent's colleagues
that are not its neighbours, so every pair belongs to a pair (P, Q) of colleagues
with children, and `Pl[children of P] += B_O · M[children of Q]`: `B_O` holds the
`2^D × 2^D` translations between the children (`n × n`, the multipole length),
zero where two children are neighbours (16 of 64 blocks for a face, 4 for an
edge, 1 for a corner; 9% of the products). Under the cube's symmetries
`B_O = Π_g·B_{O_c}·Π_gᵀ`, `Π_g` the permutation of the children times the signed
permutation of a multipole's entries. So there is one operator per class of
colleague offsets (a face, an edge and a corner in 3D, an edge and a corner in 2D),
applied as the plan's classes are: a gather through `Π_gᵀ`, one GEMM, and a
target-owned scatter through `Π_g`. A node's children are consecutive, so a source
block is one stretch of the multipoles. Against the pairs of children, a pair moves
`2^D·n` values for about 7 child pairs in 3D, so the gather and the scatter move a
seventh of the data. The GEMM's inner dimension is `8n` (1216 at `p = 6`), where
cuBLAS runs at 18 to 20 TFLOP/s on an RTX A6000, against 13 at `n`. The translations
of the 60 Gaussians at `tol = 1e-5` (`p = 6`, 1.2·10⁷ values; table below) went
from 17.0 to 6.6 ms on the A6000, and those of the two Gaussians at `1e-5` (`p = 8`)
from 2.2 to 1.1 ms. On the CPU backend an application of 3·10⁵ values went from
0.110 to 0.072 s. The operators are `3·(8n)²` numbers, 18 MB at `p = 6` in Float32;
above 512 MB (on the CPU in Float64, an eighth of the memory: `_block_m2l_cap`) the
box code keeps the plan's classes. On 16 cores of the workstation the higher cap took
the passes of "flow 1e-5" (Stokes, `p = 8`, 1.2 GB of operators) from 483 to 278 ms,
the potentials the same to 3e-14. In Float32 the cap stays: there the Stokeslet's
operators at `p = 8` tripled the far field's rounding on CUDA. They need a tree without ghosts
whose nodes all have sources, as a box code's: a ghost takes no translations, and a
sourceless node gives none. They also need partial locals as long as multipoles.
In Float64 on the CPU backend the potentials are the host's to `1e-13`. In Float32
the longer sums move them by up to `2.0e-6` of `max|u|` from Float64, against
`1.5e-6` with the classes, on the 60 Gaussians at `1e-5`. On Metal, whose GEMM sums
its inner dimension in order, they are not measured yet.

The particle FMM's compressed translations (`DeviceBoxCode(…; compress=true)`,
`docs/bbfmm.md`) are the same parent pairs in compressed coordinates: a parent's 26
colleagues' blocks side by side in one GEMM of `8r × 208r`, `r` the rank, with a
projection of the multipoles before and an expansion of the locals after. Their
products cost `(r/n)²` of these, but at the box code's orders (`p = 4` to `8`) and
the Float32 cutoff (`8ε`, about `1e-6`) `r` is close to `n`. On an RTX A6000, on
the planned cases of `bench/volume/bench.jl` (Float32, the CUDA wisdom), they ran
0.72 to 1.08 times as fast as the parent pairs: faster only for the two Gaussians
at `1e-5` (`p = 8`, by 8%), 10 to 28% slower elsewhere, and with 9 times the
rounding on the Stokes flows (1.0e-5 of `max|u|` against 1.1e-6). A cutoff of
`1e-4` made the Stokes flows 12 to 14% faster at 3.4e-4 of `max|u|`, a quarter of
the error budget at `tol = 1e-3` and past it at `1e-4`; the Laplace cases stayed
slower. The translations are 17 to 41% of an application here (the near field 55 to
62%), so they bound what any change to them can give. The box code keeps the parent
pairs (`compress=false`, the default; `bench/method_comparison/boxcode_translations.jl`).
With the compressed translations by parent pairs too (`compress=true`, `pairs=true`,
"Parent pairs for the black box" below), on an RTX PRO 6000 Blackwell in Float32 they
took 0.80–0.99 times the compressed groups' time but still 0.77–1.25 times the dense
parent pairs': faster only on "two 1e-5" (`p = 8`, 1.00 against 1.30 ms), within 4% on
the Laplace cases at `p = 4` and 6 and on "flowmany 1e-3", 12 and 25% slower on "flow",
with the Stokes flows' rounding 5–10 times the dense pairs' (8–10e-6 of `max|u|`). So
the default stays (`bench/method_comparison/cube_compressed_pairs.jl`,
`logs/cube_compressed_pairs_blackwell.log`).

### On CUDA

The device code was written on Metal and ran unchanged on CUDA, where an application
was bound by the host. A profile of the 60 Gaussians at `1e-5` on an RTX A6000
found 1155 GEMMs, one per slice of the near batches (18.5 of the device's 45.6 ms).
Each cuBLAS call also made two pool allocations and two pageable copies, because
CUDA.jl's `mul!` uploads α and β every time. The extension
(`ext/FlexibleFMMCUDAExt.jl`) takes the backend hooks of `device_passes.jl` and
`device_boxcode.jl`:

- every GEMM through `CUBLAS.gemm!`, with α and β kept on the device per context and
  type (`_gemm!`);
- the near batches as one `gemm_strided_batched!`, 18 against 5.5 TFLOP/s at the
  near field's shapes (`_batched_mul!`);
- no zeroing before a GEMM, since cuBLAS does not read C at β = 0
  (`_gemm_reads_output`);
- near chunks of 1.6·10⁷ gathered values (`_near_values`), 8% off the 60 Gaussians
  at `1e-5` and 3% at `1e-3`;
- each application captured in a CUDA graph the second time it is called with the
  same arrays (their type, address, size and strides), and that graph launched from
  then on (`_run_application!`): one launch in place of a few hundred to a few
  thousand. A box code keeps 4 graphs, dropping the least recently used, and runs
  its stages directly from the first capture that fails. For this the box code's
  passes no longer wait for the device between the sweeps
  (`_device_passes!(…; sync=false)`); the device's stream orders them.

Under the profiler, the device then sits idle for 0.12 ms of an application of the
two Gaussians at `1e-3`, between its 74 operations. The bench's problems in Float32 (`bench/volume/bench.jl`, `plan=estimate` with the
same plans before and after), one application:

| problem | `tol` | order | degree | `p` | `N` | A6000 before | A6000 | RTX PRO 6000 Blackwell before | Blackwell |
|---|---|---|---|---|---|---|---|---|---|
| paper | `1e-3` | 13 | 16 | 6 | 0.14 M | 1.2 ms | 0.50 ms | 0.9 ms | 0.26 ms |
| two | `1e-3` | 7 | 8 | 4 | 0.30 M | 1.9 ms | 0.59 ms | 2.1 ms | 0.40 ms |
| two | `1e-5` | 10 | 13 | 8 | 0.88 M | 5.2 ms | 2.73 ms | 3.6 ms | 1.40 ms |
| many | `1e-3` | 6 | 8 | 4 | 3.0 M | 11.9 ms | 5.16 ms | 8.2 ms | 2.55 ms |
| many | `1e-5` | 9 | 11 | 6 | 12.3 M | 49.9 ms | 21.1 ms | 36.3 ms | 9.05 ms |

The Blackwell went from 0.9 to 1.5 times the A6000's speed to 1.5 to 2.3 times. Of
the 21 ms of the 60 Gaussians at `1e-5` on the A6000, the near field takes 14, the
passes 7.7 (6.6 of it the translations), and the coefficient GEMMs 1.0. Wisdom
calibrated before these changes, including the shipped Metal wisdom, prices the
passes and the near field as they were: `calibrate_boxcode` again.

### On the CPU backend

KernelAbstractions' CPU backend (POCL under KernelAbstractions 0.10) runs the same
stages. Once the host box code's products moved to Julia threads ("On many-core x86
nodes"), the device box code there took 1.5 to 5 times the host's time on the rule's
plans. Five changes (`src/volume/device_boxcode.jl`, `src/device_passes.jl`,
`src/volume/device_m2l.jl`) brought that to 1.0 to 2.3:

- **The near field's slots in one GEMM** (`_near_concatenated`, above), in chunks of
  2^25 gathered values.
- **Products split over Julia threads.** A product of `Matrix`es above 4·10⁶ flops a
  thread runs as single-threaded GEMMs on Julia threads, one block of C each
  (`_gemm!`, `_split_gemm!`; not under Accelerate, as the host's): blocks of columns,
  at least 8 each, and of rows too where the operator exceeds 64 MB or the columns
  are too few for the threads. At the box
  code's shapes 96 such GEMMs on the Genoa node ran 2 to 3.5 times the rate of one
  OpenBLAS call on 24 threads, and 64 on the Icelake node 1.5 to 2.5 times one on 16
  (`bench/method_comparison/ka_cpu_gemm_split.jl`). On the Genoa node the planned
  applications below took 6.8, 33, 219 and 181 ms against 9.3, 57, 400 and 341 with
  BLAS's threads (`FLEXIBLEFMM_PRODUCTS=blas`).
- **Parent-pair operators** up to an eighth of the memory in Float64 (above).
- **Buffers of 2^19 entries or more zeroed over the threads** (`_zero!`): one thread
  fills 9 GB/s on the Icelake node and 28 on the Genoa node, all of them 107 and 402.
- **The gathers' work-items in the order of the stacked columns**, so that
  consecutive ones write consecutive entries.

The rule's plans (`bench/method_comparison/ka_boxcode.sh`, all cores, POCL with 24,
16 and 16 BLAS threads; logs `ka_boxcode_*.log` before, `ka_boxcode_now_*.log`
after), the device box code's time over the host's:

| case | Genoa, 96 cores | Icelake, 64 cores | workstation, 16 cores |
|---|---|---|---|
| paper 1e-4 | 1.5 → 1.15 | 2.2 → 2.3 | 3.7 → 2.2 |
| paper 1e-6 | 2.5 → 1.9 | 2.1 → 2.2 | 2.9 → 1.5 |
| two 1e-4 | 2.1 → 1.3 | 2.1 → 1.7 | 3.3 → 1.6 |
| two 1e-6 | 3.3 → 2.2 | 2.3 → 1.8 | 2.5 → 0.97 |
| many 1e-4 | 3.8 → 1.6 | 2.3 → 1.4 | 2.6 → 1.5 |
| many 1e-6 | 5.0 → 2.1 | 2.8 → 1.5 | 2.2 → 1.14 |

The planned cases of `bench/volume/bench.jl` (`boxcode_stages.jl` and
`ka_boxcode_stages.jl`), host / device box code, one application:

| case | Genoa | Icelake | workstation |
|---|---|---|---|
| paper 1e-3 | 4.9 / 6.9 ms | 6.1 / 16.6 ms | 6.1 / 13.5 ms |
| two 1e-5 | 25 / 38 ms | 27 / 55 ms | 43 / 62 ms |
| many 1e-5 | 137 / 216 ms (602 before) | 192 / 269 ms (500) | 507 / 686 ms (1105) |
| flow 1e-5 | 131 / 216 ms (460) | 168 / 207 ms (382) | 434 / 515 ms (964) |

The potentials are unchanged (the tests, Float64, to `1e-13` of the host's). The
particle FMM on the CPU backend, which shares `_gemm!` and the parent-pair cap, took
0.83 to 1.05 of its time on the Genoa node and 0.94 to 0.99 on the Icelake node
(3D, black box `p = 6`, 10⁶ points, Laplace and Stokes, three distributions).

What is left, on "many 1e-5" on the Genoa node (226 ms; `ka_boxcode_parts.jl`):

- **The translations:** 59 ms of products, 116 GFlop of dense parent pairs, where the
  host's whole downward pass with FFTs takes 58 ms.
- **The products in an application run at half to two thirds of their rate alone:**
  the translations at 2.0 TFlop/s against 3.3 to 4.5 on their own arrays, the coarse
  pairs at 1.4 against 3.0 to 3.6 (`ka_cpu_gemm_context.jl`). Caches left cold by the
  gathers and scatters cost 10 to 40% (`ka_cpu_gemm_cold.jl`, where no split into row
  and column blocks was better on both nodes), and the threads' placement some:
  pinning Julia's threads (`JULIA_EXCLUSIVE=1`) took 10% off both paths on the Genoa
  node but added 10 to 25% to the device box code on the Icelake node, and POCL's
  (`POCL_AFFINITY=1`) changed little.
- **A launch with work costs** about 0.1 ms on the Genoa node and 0.2 to 0.4 on the
  Icelake node, where a small application's 45 or so launches are most of "paper".
- **The near field's gathers and scatters:** 24 ms, against 58 for the host's whole
  near field.

Tried and left: the compressed translations (`compress=true`), whose passes took
1.2 to 2.7 times as long here; translation chunks of 4 and 16 times the pairs (the
same or slower on both nodes); near chunks twice as long (above).

**The host's near field in the device box code** (`DeviceBoxCode(…; host_near=true)`,
2026-12-15). On the CPU backend the device's near field takes 1.3 to 17 times the
host's on the same densities: its chunks gather blocks far larger than the caches, its
products run on BLAS's threads or split per product, and each chunk costs launches.
With `host_near` the host's runs in its place, on the device box code's densities by
node: each Julia thread its own target leaves, class by class with the symmetry
classes' tables, in blocks of 32 to 256 columns that stay in cache, BLAS on one thread
(`_near_threads!`). The device's near tables and buffers are then not built. In
Float64 only, the host tables' type; in the tests the potentials agree with the host's
to 1e-13.
The application's time over the host box code's, over two or three runs, and the near
field alone, device's / host's (`bench/method_comparison/ka_near_host.jl`,
`logs/ka_near_host_genoa.log`, `logs/ka_near_host_icelake.log`; `OPENBLAS_THREAD_TIMEOUT=4`):

| case | Genoa, 96 cores: KA | KA + host near | near, ms | Icelake, 64 cores: KA | KA + host near | near, ms |
|---|---|---|---|---|---|---|
| paper 1e-3 | 3.8–4.4 | 0.92 | 4.2–7.8 / 0.8 | 7.0–8.2 | 1.5–2.1 | 14–17 / 1.0 |
| two 1e-5 | 1.45–1.57 | 0.92–0.94 | 18–19 / 7.5–8.3 | 2.1–2.9 | 1.46–1.51 | 23–24 / 7.5–7.7 |
| many 1e-5 | 1.63–1.84 | 1.16–1.24 | 102 / 48–56 | 1.32–1.37 | 1.00–1.02 | 151–180 / 72–83 |
| flow 1e-5 | 1.52–1.64 | 1.27–1.65 | 96–99 / 70 | 1.23–1.37 | 1.07–1.46 | 89–101 / 63–70 |

So with the near field done the host's way, the rest through KernelAbstractions comes
within 0.92–1.24 of the host on the Genoa node and 1.0–1.5 on the Icelake node, but for
"paper" on the Icelake node, where its launches cost most, and "flow" (the Stokeslet at
`p = 8`), whose translations by dense parent pairs take about twice the host's
downward pass by FFTs. These nodes vary from run to run: "flow" on the Genoa node took
185 and 215 ms with the same near field.

**BLAS held through the application, and the scatters split by rows** (2026-12-15).
Each launch timed inside the passes (`ka_boxcode_parts.jl`'s pieces, every launch
kept) showed that the slow pieces on the Genoa node were stalls, not rates: an L2L
product of 0.3 GFlop took 0.3 to 1.6 ms in most applications and 7 to 29 ms in some,
on 48 of BLAS's threads among the Julia and POCL threads (a descheduled BLAS thread
holds up the call); and the parent pairs' scatter of "flow" (126 target parents, rows
of 7112 entries, a workgroup per parent) took 0.5 ms alone and 8.4 ms after the GEMM
before it, which leaves its output in the caches of 96 cores. A threaded loop costs
0.3 ms there however few its tasks (waking the threads, about 3 μs each; free tasks
20 ms). Three changes:

- **BLAS on one thread for the whole application** on the CPU backend, as the host box
  code's (`volume_potential!` of a `DeviceBoxCode`): BLAS's threads never wake.
- **Under that hold, products of 2^24 flops or more split over Julia threads**
  (`_split_gemm_ok`, `_SPLIT_HELD`), the rest on the calling thread: at the box code's
  shapes 6 to 24 MFlop took 0.08 to 0.4 ms on one thread against 0.35 split and 0.12
  to 0.38 on BLAS's threads. With BLAS's own threads (the particle FMM) the threshold is
  unchanged.
- **The CPU backend splits the scatters' rows** (`_split_rows`), as CUDA: "flow"'s
  scatter 0.55 to 0.6 ms after its GEMM, the same sums in the same order.

The application's time, before → after, the median of 30 applications in blocks of 15
on one session (`jlrepl`, the same plans), and its ratio to the host's; and one fresh
process of `ka_near_host.jl` (best of ≥ 3, `logs/ka_near_host_genoa.log`, run 3):

| case | KA, ms | ratio | fresh | KA + host near, ms | ratio | fresh |
|---|---|---|---|---|---|---|
| paper 1e-3 | 51 → 8.8 | 10 → 1.7 | 1.65 | 4.3 → 4.5 | 0.85 → 0.90 | 0.89 |
| two 1e-5 | 51 → 35 | 1.8 → 1.2 | 1.25 | 38 → 24 | 1.37 → 0.86 | 0.91 |
| many 1e-5 | 238 → 195 | 1.7 → 1.4 | 1.42 | 198 → 149 | 1.41 → 1.06 | 1.14 |
| flow 1e-5 | 233 → 216 | 1.7 → 1.6 | 1.47 | 181 → 172 | 1.32 → 1.26 | 1.15 |

The potentials are unchanged (the device box code's tests; to 1e-15 of the host's, 1e-13
for "flow"). What is left in "flow": the translations' products, 175 GFlop of dense
parent pairs at 2.9 TFlop/s (60 ms); POCL's first launch after a product, 2.2 ms
where it reads the product's output (the scatter) or writes over what the product read
(the next gather); and the near field (61 ms, the host's 70).

**The near field by threads** (`NearByThreads`, 2026-12-15). With BLAS held, the
kernels' near field still took 1.5 to 4.4 times the host's on the Genoa node (one
session, 94 threads pinned: "paper" 3.3 ms against 0.75, "two" 15.4 against 6.4,
"many" 74 against 47, "flow" 68 against 46), most of it in its products:

- **The padded stack:** a slot for each of the 3^D colleagues, zero where one is
  missing or refined. On these trees 50 to 75% of the slots hold a leaf, and the stack
  does 1.2 to 1.3 times the host's flops (0.7, 15.7, 157 and 118 GFlop against 0.5,
  12.3, 132 and 93).
- **A round trip to memory:** a chunk's gathered block, hundreds of MB, is written out
  and read back. The gathers alone ran at 780 GB/s, but a same-level GEMM took 2.25 ms
  after its gather against 1.19 alone ("many": its same-level products 16 ms alone, 32
  after their gathers).
- **The split of a product with few columns** (`_split_gemm_blocks`): the pairs'
  products have a few hundred columns, which the rule cut into tasks of 8 to 13 columns,
  each streaming its whole block of the table for little work.

Two changes:

- **The split rule:** about 128 columns a task where a product has few, the other
  threads on its rows (at least 32 a block). On the Genoa node 1278 × 10200 by 288
  columns took 3.2 ms against 7.2, and 426 × 11475 by 1024 took 3.9 against 5.4; the
  kernels' near field of "two" 12.1 ms against 15.9 and of "flow" 51.5 against 67.9,
  and the application of "flow" with the host's near field 108 against 124 (its
  translations).
- **On the CPU backend the near field runs by threads** (`_near_by_threads!`), on the
  kernels' lists and tables. A loop of the threads runs the products: tasks of 128 to
  256 items of one list (a colleague slot, which holds only the colleagues that are
  leaves, so nothing is padded; a class of pairs; a class of reversed pairs), each
  gathered into its thread's buffer of about 2 MB, which stays in cache, and multiplied
  by the list's table in one BLAS call into a buffer `Y` of the application's products.
  A second loop sums them: tasks of target leaves, each adding its products into its
  column of `u` through the pairs' inverse permutations, as the scatters do. Where `Y`
  would exceed 1/256 of the machine's memory, every list is cut into rounds that run in
  a pipeline on two `Y`s (round r's products and round r − 1's sums in one loop); none
  of the bench's cases needs one on these nodes ("many": 1.2 GB). The kernels' buffers
  are then not built. `near_kernels=true` keeps the kernels (for their tests), and so
  does Accelerate (`_host_by_threads`).

The potentials agree with the kernels' and the host's near field to rounding (to 2e-15
of the host box code's, 8e-14 for "flow"; also in 12 to 48 rounds). In one session
each (`jlrepl`; Genoa 94 threads pinned, Icelake 64 unpinned; medians of two runs), the
near field, by threads / kernels / the host's, in ms, and the application's time over
the host box code's, by threads / with the host's near field:

| case | Genoa near | Genoa application | Icelake near | Icelake application |
|---|---|---|---|---|
| paper 1e-3 | 1.13 / 1.77 / 0.78 | 0.76–0.85 / 0.66–0.75 | 1.02 / 2.1 / 0.86 | 1.07–1.10 / 1.11–1.17 |
| two 1e-5 | 6.5 / 12.4 / 6.5 | 0.88–0.89 / 0.93 | 9.5 / 21–31 / 7.6 | 1.01–1.14 / 0.87–0.99 |
| many 1e-5 | 51 / 71 / 48 | 0.92–0.93 / 0.92 | 99–109 / 170 / 76–95 | 1.00–1.01 / 0.95–0.98 |
| flow 1e-5 | 38 / 50 / 46–47 | 0.91 / 0.98 | 80–81 / 111–114 / 70–87 | 1.12–1.21 / 1.06–1.19 |

In fresh processes (`ka_near_host.jl`, best of ≥ 3; `logs/ka_near_host_genoa.log` run 4,
`logs/ka_near_host_icelake.log` run 4; `numactl --interleave=all` on the Genoa node), the
application's time over the host box code's, by threads / kernels / with the host's near
field (run 3 on the Genoa node, before: 1.65, 1.25, 1.42, 1.47 with the kernels):

| case | Genoa, `-t 96` | Genoa, `-t 94` pinned | Icelake, `-t 64` | Icelake, `-t 62` pinned |
|---|---|---|---|---|
| paper 1e-3 | 0.92 / 1.39 / 0.91 | 0.90 / 1.20 / 0.78 | 1.09 / 1.36 / 1.12 | 1.07 / 1.28 / 1.03 |
| two 1e-5 | 0.99 / 1.58 / 1.14 | 0.84 / 1.05 / 0.92 | 1.06 / 1.49 / 0.99 | 0.92 / 1.25 / 0.88 |
| many 1e-5 | 1.13 / 1.71 / 1.27 | 0.89 / 1.05 / 0.93 | 1.10 / 1.37 / 0.93 | 0.96 / 1.10 / 0.85 |
| flow 1e-5 | 1.23 / 1.58 / 1.40 | 0.92 / 1.06 / 1.00 | 1.13 / 1.35 / 1.08 | 0.99 / 1.05 / 0.99 |

and the near field alone, by threads / the host's, in ms:

| case | Genoa, `-t 96` | Genoa, `-t 94` pinned | Icelake, `-t 64` | Icelake, `-t 62` pinned |
|---|---|---|---|---|
| paper 1e-3 | 0.99 / 0.74 | 1.03 / 0.70 | 0.95 / 0.87 | 0.96 / 0.90 |
| two 1e-5 | 7.95 / 10.9 | 6.51 / 6.33 | 8.92 / 7.23 | 8.96 / 6.96 |
| many 1e-5 | 70.6 / 69.2 | 51.2 / 51.3 | 96.9 / 67.2 | 88.6 / 67.9 |
| flow 1e-5 | 48.2 / 63.8 | 37.3 / 45.1 | 74.9 / 63.5 | 65.3 / 63.1 |

On the Genoa node the near field by threads is the host's on "two" and "many" and below
it on "flow", where a thread's tasks reuse the Stokeslet's tables (13 MB a class) that
the host's reads per target leaf; "paper" (120 leaves) is 1.3 to 1.5 times the host's,
under a millisecond. On the Icelake node it is 1.0 to 1.45 times the host's, most on
"two" and "many": there the sums take 8 ms of "many"'s 100 or so, and the rest is the
products, with `Y` (1.2 GB) written to memory and read back where the host's near field
adds into its targets in cache; tasks of 128 colleagues were about 10% slower than of
256 there too. The planner's device counts (`_device_counts`) model the kernels' near
field; the CPU backend's wisdom of the Genoa node, measured again with the near field by
threads, is in "The planner" above, with how far its model follows it.

Tried and left:

- **Each thread its own target leaves**, gathering and summing in cache, as the host's
  near field: "many" about 50 ms, but "two" and "flow" slower (few leaves a thread, each
  thread reading the Stokeslet's tables).
- **Chunks of the targets, or rounds of one list after another:** "many" 73 to 83 ms
  against 50. With 5 rounds against 1 (perf, the Genoa node) the instructions and the
  fills from memory were the same (21.1 against 19.9·10⁹ instructions an application,
  22 against 23·10⁶ fills) and the cycles 1.6 times as many: each loop ends with threads
  idle, and a round of one kind of list loads the memory more than a mix of kinds.
  Rounds pipelined on two `Y`s: 61.6 ms in 5, 56.8 in 3, 50.6 in 1.
- **Tasks in the order of the target blocks:** no change. **Tasks of 64 colleagues:**
  "flow" 49 ms against 34 at 128 and 36 at 256 (its tables reused less).

### FFT translations on a device (a prototype)

The host's cube translates by FFTs on its surface lattice (`spectral_m2l.jl`); a
device translates by GEMMs, by parent pairs or compressed. Per target box (3D
Laplace), FFT translations would take 2.4, 5.7 and 9.5 times fewer flops than the
parent pairs at `p` = 4, 6 and 8: per frequency of the half spectrum, the 26 colleague
offsets of the parent as 8×8 complex blocks between the children. A prototype measured
what that is worth on an RTX A6000 in Float32, on full octrees, each box with values on
a `p³` lattice spanning it. That is the black box on equally spaced nodes; the cube's
surface is the same lattice with a zero interior.

- **The transforms** are tensor transforms, as the black box's M2M: pruned DFT
  matrices along each axis, one workgroup per box, the padding never stored. They run
  3–4 times faster than cuFFT's batched transforms of the padded lattices, which
  reach about 200 GB/s, a quarter of the card's bandwidth.
- **The products** ran at 5–7 TFLOP/s in all five kernels tried. Each gathers a
  colleague's 64-byte chunk per target and frequency. Nsight Compute on the fastest:
  L1 at 95%, the FMA pipe at 25%; each load touches four lines and uses 8–16 bytes
  of each. They are about 80% of the FFT translations' time.

Translations at levels 2 to L, in ms; the FFT's error against direct sums is 4–8e-7:

| tree | p | FFT | cube, compressed | cube, parent pairs | black box |
|---|---|---|---|---|---|
| L = 4, 4672 boxes | 4 | 0.48 | 0.49 | 0.48 | 0.50 |
| | 6 | 1.35 | 1.58 | 1.73 | 1.21 |
| | 8 | 3.10 | 2.61 | 5.69 | 3.50 |
| L = 5, 37440 boxes | 4 | 3.16 | 2.90 | 4.15 | 2.70 |
| | 6 | 10.1 | 11.7 | 15.0 | 12.2 |
| | 8 | 25.1 | 16.2 | 54.4 | 22.9 |

- **Against the compressed translations** (at their default cutoff): 0.85–1.09 times
  their time at `p` = 4 and 6, 1.2–1.55 times at `p` = 8. A cutoff from the tolerance
  makes the compressed ones faster still.
- **Against the parent pairs**: 1.3–2.2 times faster from `p` = 6, a tie at `p` = 4
  on the small tree.
- **With products twice as fast**, from a kernel that tiled the colleagues' chunks
  through local memory: 1.6–1.9 times faster than the compressed translations at
  `p` = 4–6, and 1.1–1.4 at `p` = 8.

**What a box code would gain:** translations are 10–29% of a device box code's
application, and the near field 54–81% (the A6000 stages of "The black box in 3D").
Translations 1.9 times faster would save 5–14%. In the particle FMM the translations
are 2.5–12% of a Laplace matvec. For the Stokeslet at `p` = 6 they are 38%, where an
FFT version would matter more: 9 products per pair but 3 transforms per box.

**For the black box**, FFT translations need equally spaced nodes:
- **More points:** one more per dimension than Chebyshev nodes for the same
  interpolation error down to about 1e-6 (at the nearest far box), two more to about
  1e-8.
- **A floor near 1e-8:** below it they stall, with a Lebesgue constant of 51–158 at
  `p` = 12–14 against 2.5–2.6 for Chebyshev nodes.
- **Little to gain:** the Chebyshev black box's compressed translations already run in
  0.85–1.2 times the FFT prototype's time at the same `p`.

**Not measured:**
- Float64, where an H100's DGEMM runs on the tensor cores and a product kernel doesn't;
- the Stokeslet;
- adaptive trees: the prototype's colleagues are a full grid's.

The scripts are `bench/method_comparison/fft_*.jl`; the prototype is
`fft_m2l_proto.jl`, run with `--check-bounds=no`. Their logs are
`bench/method_comparison/logs/fft_*`.

## Decided against

- **FFT translations on a device**, for now: a prototype ties the compressed
  translations on an RTX A6000 in Float32, and with products twice as fast a box code
  would gain 5–14% (FFT translations on a device).
- **The host's lists on the device** (73 in 2D, 22 in 3D, a GEMM each): the launches are what a device application waits for; the tables take
  all levels in one batched GEMM per chunk of leaves.
- **All 443 tables in memory**, or the same-level stack on the host: the classes
  are 22 tables; the device expands 27 of them for its stack because a GEMM there
  is worth more than the memory, the host has no such reason.
- **Order 16 by default in 3D**: see The order. It can be asked for.
- **The classes on the 2D host**: they made the 2D near field up to 40% slower
  (Symmetry classes). The tables in full go through the same lists, with the plain
  loops.
- **Threads in the gather and the add**: a target occurs several times in a list
  by class, so the add would need the lists cut by target; the tables in full
  remove most of what there was to gain in 2D.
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
  slots take the launches without the zeros, and are what the device does now.
- **A W list** (the separated children of a refined colleague through their
  multipoles), or an X list (the separated coarse sources to the fine target's local
  expansion): a second mechanism to save products that cost what every other near
  interaction costs.
- **A shared `OperatorCache` between box codes**: the cache snaps a root box to its
  widths, which would evaluate `f` outside the box asked for.
- **An order rule or refinement constant of the device's own**: on the six 3D
  densities the rules rank alike on Metal and on the host, within 10%, and the rule
  is 2.5 times slower than each problem's fastest run on the device (2.9 on the
  host). In 2D it is 1.3 to 1.4 times on the device, and no other rule gains more
  than 13% (`docs/notes/volume_benchmarks.md`, "The calibration on Metal").

## Next

`docs/notes/volume_codes_report.md` compares with PVFMM's volume code and
volumential, and measures the truncated leaf bases. Gradients of `u` (and the
pressure and stress of a Stokes flow) need tables of the kernel's gradient: the
interpolant's derivative loses a factor `q²/w`. In 3D the application is bound by
the cube method's downward pass, which is also the one stage that allocates. On a
device the translations of `Stokeslet2D` stay lists per level: the merged list's
log law is the scalar one. `docs/notes/boxcode_status.md` lists the choices of the
3D and Stokes stages, what was deferred and what is open.
