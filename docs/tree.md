# The ghost-cell quadtree

`FlexibleFMM` uses an adaptive quadtree in which, after the usual 2:1 level
restriction, every leaf that touches a finer neighbour is given a full set of
"ghost" children. The effect is that the FMM needs only two kinds of interaction:

- **near field**: a target in leaf `B` sums directly over the sources of the
  same-level *colleagues* of `B` (the 3×3 block of boxes around it, itself included);
- **far field**: a node receives multipole-to-local translations only from
  same-level, same-width boxes (the children of its parent's colleagues that are not
  its own colleagues).

There are no W or X lists, the only M2L operators ever needed are the
`7² − 3² = 40` same-width translations per level, and the tree can be stored as flat
per-node arrays. This file describes the construction, the price, and the invariants
the tests check. The code is in `src/tree/`.

## Storage

Nodes have global indices; `level_range[l]` is the index range of level `l`, the root
being level 1. Each node stores its integer lattice `cell` (coordinates in
`[0, 2^(l-1))²`), its `parent`, `child_first` (children are the four consecutive
nodes starting there, in `child_offsets` slot order: slot `k` has bit pattern `k-1`
with coordinate 1 as the least significant bit), its sorted-point range `points`,
and the colleague list `colleagues[:, i]` (one slot per offset in `(-1:1)²`, 0 if
absent). All geometry is derived from the cell: `center = origin + (cell + ½)·w_l`
with `w_l = ldexp(W0, 1-l)`, which is exact in floating point. Nothing in the
builder or the locator ever rounds a float to recover a lattice position.

Points are permuted so that every node owns a contiguous range; `perm[j]` is the
original index of the `j`-th sorted point and `point_node[j]` the real leaf holding
it. The tree stores no coordinates: positions are passed to the FMM at evaluation
time, which is what makes the FMM a generic (differentiable) function of them.

Three orthogonal flags describe a node:

| flag | meaning |
|---|---|
| `leaf` | terminal for target location; real leaves, including xlist leaves |
| `ghost` | a fake child of an xlist leaf: has sources and a multipole, is never a target, never has children |
| `xlist` | a real leaf with a non-leaf colleague; keeps its targets but has ghost children |

The passes themselves only need `has_children`: a childless node (real non-xlist
leaf or ghost) gets its multipole from its sources, a node with children (non-leaf
or xlist leaf) from its children. The Python `compute_upwards`/`compute_downwards`
flags reduce exactly to this.

## Construction

1. **Refinement.** Starting from the root box, every node with more than `ppl`
   points is split into four children; the node's points are counting-sorted in
   place by child slot. This fixes the number of levels: neither of the later steps
   ever adds one (a leaf on the two deepest levels can never be "bad", and ghosts are
   only added below levels `2..L−1`). More than `ppl` coincident points would refine
   forever; `max_levels` guards against that.
2. **Colleagues, by the parent rule.** The node at `c' = c + o` exists on the level
   iff its parent cell `c' >> 1` exists on the level above and was split (every
   level ≥ 2 consists of whole sibling groups), and `|c'_k − c_k| ≤ 1` gives
   `⌊c'_k/2⌋ − ⌊c_k/2⌋ ∈ {−1, 0, 1}`, so that parent cell is at a colleague offset of
   `parent(i)` and is read from its row; the colleague is then that node's child in
   the slot of `c'`'s low bits. Cells outside the lattice have parent cells outside
   the lattice above, absent by induction down to the root, whose row holds only
   itself. So a level is tagged top-down from the one above in `3^D` lookups per
   node, no sort, no search, and the retagging after a split below costs the same.
   (The first version sorted a level's cells and searched `3^D` keys per node; on a
   surface, where the ghost levels are the large ones, that was 0.67 of the 1.1 s
   build of 10⁷ points, `docs/notes/tree_plan.md`.) Cells must be unique on a level,
   which holds by construction (distinct parents have distinct prefixes, siblings
   distinct low bits) and is asserted by the tests; it is also what guarantees that
   a target receives at most one source per far offset (so the M2L scatter-add has
   no write conflicts).
3. **Level restriction.** With `depth` the height of a node's subtree, a leaf is
   *bad* if a colleague's depth differs from its own by more than one. Bad leaves are
   split, colleagues of the new level are retagged, depths recomputed, until no bad
   leaf remains. Balance on colleagues implies the usual adjacency balance: two
   touching real leaves differ by at most one level (if `A` at level `l` touched `B`
   at level `l+2` or deeper, `B`'s ancestor at level `l` would be a colleague of `A`
   with depth ≥ 2).
4. **Ghosts, in two phases.** (a) Every real leaf with a colleague that has (real)
   children is marked `xlist`, on all levels, before anything is added. (b) Every
   xlist leaf receives four ghost children covering its point range; the leaf stays a
   leaf. Phase (a) must be complete before phase (b) starts: if "has children" were
   evaluated live, a freshly ghosted leaf would make its neighbours xlist and the
   whole level would ghost itself. (The Python code achieved the same by letting its
   depth arrays go stale and skipping ghosts with `cj < n`.)

The builder works on growable per-level arrays and is flattened to global indices at
the end; sibling groups of an appended level are contiguous in level order but not
in parent order, so `group_parent[l][g]` records the parent of each group and the
driver gathers by it (the Python used an `argsort` instead). The splits, the
tagging, the flattening and the interaction lists (a count pass, a prefix sum and a
fill pass per level, each over the targets) run one thread region per level with
their bodies in their own functions; the few large nodes of the first levels are
sorted chunk-parallel, the same stable counting sort whatever the chunking, so the
tree is independent of the thread count (asserted in `test/test_tree.jl`). The restriction scans and the depths are cheap and stay serial. 10⁷ sphere points at
800 per leaf build in 0.21 s on 12 threads of an M3 Max (0.63 s on one; 1.1 s
before), 10⁷ uniform points at 200 per leaf, 52 M pairs, in 0.33 s (1.5 s before).

## Groups of points

`Tree(groups::Tuple)` builds the tree on the concatenation of several point groups
and adds per group the range of every node in the group's own numbering, the
original index within the group of each group-local sorted point, and its leaf
(`gpoints`, `gperm`, `gpoint_node`; `group_sizes`). Nothing in the construction
changes: in the sorted order restricted to one group, every node's points of that
group are one contiguous range (the restriction of a contiguous range to a
subsequence is contiguous), so the tables are a post-processing of `perm`:
childless nodes take their group counts in sorted order, nodes with children the
union of their children's ranges. With one group the tables alias `points`,
`perm` and `point_node`. The FMM uses them to carry a different density type per
group in one pass (`docs/framework.md`, Groups of sources).

## The same tree on the device

`device_tree(xs; ppl, bbox)` (`src/tree/device_builder.jl`) builds the tree from
points on a GPU (KernelAbstractions; `Array`s run on its CPU backend) with the same
phases as kernels over nodes and the level loop on the host, one small readback
per level per pass. The points get a Morton key, their child slots on levels
2..22 by the exact comparison against the box centers that `child_slot` and
`locate` use (no coordinate is ever rounded), and are sorted once by the backend's
`sortperm!`; from then on every box of every level is a run of its key prefix
inside its parent's run, found by two binary searches, and no point moves again.
The refinement decision, the colleague tagging (the parent rule as a kernel), the
depths, the bad-leaf and xlist flags, and the appends of the restriction and ghost
children are flag, scan, compaction and fill kernels; the flattening numbers the
levels as the host does (refinement children in parent order, restriction
children appended per round, ghosts last), so every structural array, the
interaction lists and the point set of every leaf are identical to the host
tree's, which `test/test_device_tree.jl` asserts; only the order of the points
within a leaf differs (the full key here, the input order there). The result is a
`DeviceTree` (the fields of `Tree` as `Int32`/`UInt8` device arrays plus the sorted
points); `Tree(dt)` downloads one. `device_tree(…; group_sizes)` adds the group
tables of the section above from the device `perm`: per group a flag kernel over
the sorted points, the package's scan, a range kernel that reads the scanned flags
at each node's bounds, and a compaction for `gperm` and `gpoint_node`; the ranges
equal the host's, the order within a leaf differs as it does for `perm`.
`DevicePlan(method, xs; …)` builds the plan from it with nothing of the tree on
the host: 10⁷ sphere points on the M3 Max's
GPU in 0.17 s (0.044 s at 10⁶), the whole plan in 0.31 s, against a 0.91 s matvec
there. A build at a point count not seen before costs what a repeated one does:
Metal compiles its reduction kernels (`mapreduce`, and with it the bounds check of
indexing by an index array) anew for every array length, 0.2–0.9 s each, so the
build uses none: the bounds of the points come from a strided kernel finished on
the host, and every gather is a kernel. Metal's `sortperm!` (MPSGraph) takes a few
milliseconds at a new size. What remains is KernelAbstractions compiling a second
variant of a kernel, without the range check, the first time its range divides
evenly by the workgroup size, once per kernel and run.

## Why it works

After step 4, every colleague of a non-leaf node has children, and none of them is a
ghost (a ghost's parent is a leaf of depth 0 next to the non-leaf's parent of depth
≥ 2, which balance forbids). Hence the interaction list of any real node consists
of actual nodes with multipoles, all at its own level. Ghost multipoles are formed
from their sources; the xlist leaf's own multipole is the M2M of its ghosts; a real
leaf next to a ghosted leaf sees the ghosts in its colleague list (near field) and
the other ghosts of that neighbour in its interaction list (far field).

The combinatorial statement that makes this a correct FMM, checked by
`test/test_coverage.jl` on every distribution: for each childless node `T` with
sources and each real leaf `B`, exactly one of

- some colleague of `B` is an ancestor-or-self of `T` (near field), or
- exactly one pair `(X, Y)` with `X` an ancestor-or-self of `T`, `Y` an
  ancestor-or-self of `B`, and `X` in the interaction list of `Y`

holds. The second case is the standard argument: walking down from the root, the
first level at which the ancestors of `T` and `B` stop being colleagues is the one
and only level where they interact; a childless `T` coarser than `B` is never a
colleague of `B`'s ancestor at that level because that ancestor has children.

Without step 4 (`Tree(refine, origin, W0; ghosts=false)`, the tree of the box code)
a third case completes the statement: `T` a leaf among the colleagues of `B`'s
parent, twice `B`'s width, next to `B` or one of `B`'s widths away. Those are the
pairs the ghosts serve. The box code applies them directly, by tables of a source
of twice the target's width (`docs/boxcode.md`); a point FMM has no such operator,
and keeps the ghosts. `check_coverage` checks the three cases on trees with and
without the ghosts.

## The price

- A target in a coarse leaf sums directly over the *whole* source range of each
  non-leaf colleague (up to `4·ppl` sources each, since balance makes those
  colleagues' children leaves). The classical adaptive FMM would handle the far half
  of those by multipole evaluation (W list).
- Ghosts add one multipole, one `s2m!` and a handful of M2L pairs per xlist leaf
  quadrant.
- Colleague-based restriction refines empty space next to deep clusters down to
  within one level of the cluster (the three empty quadrants of a one-quadrant
  distribution are refined along their border with the populated one).

For uniform data none of this costs anything measurable; for strongly adaptive data
the near field grows by a bounded factor.

## Invariants (all asserted in `test/test_tree.jl`)

- `perm` is a permutation; childless ranges partition the points; children's ranges
  partition the parent's in slot order; `cell(child) = 2·cell(parent) + bits(slot)`.
- Every level ≥ 2 consists of whole sibling groups; cells are unique per level.
- Colleagues equal the brute-force 3×3 lattice block and are symmetric.
- 2:1 balance on colleagues; adjacency balance between real leaves.
- `ghost ⇒ !has_children`; `leaf ∧ has_children ⇒ xlist` with ghost children;
  every colleague of a real non-leaf is a non-ghost with children;
  a real leaf is `xlist` iff it has a real non-leaf colleague.
- The locator (`locate`), which walks from the root with the same `child_slot`
  predicate the builder used (strictly greater than the center goes up), returns
  `point_node[j]` for every sorted source `j`.

## What changes in three dimensions

Nothing in this file except the constants: 8 children, 27 colleagues,
`7³ − 3³ = 316` far offsets, and `child_offsets`/`colleague_offsets`/`far_offsets`
enumerate them generically from the dimension parameter `D`. The same builder,
invariants and coverage check run on 3D point sets (uniform, clustered, a sphere, a
helix, one octant, and a sphere with a tight cluster) in `test/test_3d.jl`. What
does not carry over for free is the operator side: the cube surfaces with spectral
translations (`docs/kifmm.md`) are the 3D method, since 316 dense M2L operators per
level would not fit; circles remain 2D. The Chebyshev black box carries over with its
translations compressed on shared bases (`docs/bbfmm.md`).
