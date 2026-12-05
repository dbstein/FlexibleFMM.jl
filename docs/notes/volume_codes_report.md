# What the box code can take from PVFMM's volume FMM and from volumential

Sources studied: `dmalhotra/pvfmm` at `610ce2c` (2026-11-04), its volume code
(`include/fmm_cheb.{hpp,txx}`, `cheb_node.*`, `cheb_utils.*`, and
`interac_list.txx`, `precomp_mat.txx`, `fmm_tree.txx`, `fmm_pts.txx`, `kernel.txx`,
`mpi_tree.txx` where the volume path uses them); and `xywei/volumential` at
`1e3631d` (2026-12-02), `volumential/{nearfield_potential_table, table_manager,
list1, list1_gallery, orbit_arithmetic, volume_fmm, singular_integral_2d,
rke_table_assembly, meshgen, tree_interactive_build, function_extension,
interpolation}.py`, `wranglers/{helmholtz_split, list4_upsampling}.py` and
`doc/source`. Nothing of either was built or run. The point code of PVFMM is in
`pvfmm_report.md`; this note is the companion for `docs/boxcode.md`, whose terms
it uses. Line numbers are of those commits. A statement marked (docs) is from a
code's own documentation and was not reproduced; one marked (inferred) is ours.

Two measurements were made for this note, both in the repository:
`bench/volume/truncation.jl` and `bench/volume/truncation_potential.jl` (§1).

## 0. Summary

| # | Idea | Where | For us | Status |
|---|---|---|---|---|
| 1 | Leaves in a truncated basis | PVFMM: total degree | Measured: total degree loses `√D` in box width at equal accuracy; Euclidean degree halves the unknowns of a 3D leaf for 5 to 20% in width | Total degree: decided against. Euclidean: an option for 3D, §1 |
| 2 | Symmetry classes of the near tables | PVFMM | 41 → 8 tables in 2D, 235 → 13 in 3D | Planned (`docs/boxcode.md`, Next) |
| 3 | Orbits of the entries inside a table | volumential | About 2.7 times less quadrature again in 3D (inferred) | For the 3D table build |
| 4 | Unit tables cached on disk | both | Nothing at 0.3 s in 2D; the 3D build decides | For 3D |
| 5 | A table build that checks its own convergence | PVFMM | A guard when a kernel is added | Small |
| 6 | Homogeneity exponents per kernel component | PVFMM | The form of the scale for 3D Stokes | For Stokes |
| 7 | Split of a kernel with a length scale into scalable pieces | volumential | One reference table per piece instead of tables per level | When such kernels come |
| 8 | Periodic box: the mean density by an analytic potential | PVFMM | Only with periodicity | Not planned |

Neither code has anything for the device path: PVFMM offloads its near lists only
(`fmm_tree.txx:138-189`), volumential applies its tables entry by entry
(`list1.py:1075-1165`), not as products.

## 1. The basis of a leaf

PVFMM keeps on every leaf, for the density and for the potential, the Chebyshev
coefficients of total degree at most `d` only, `(d+1)(d+2)(d+3)/6` of the
`(d+1)³` (`cheb_utils.txx:161-174`, where `cheb_approx` samples the tensor grid
and writes the coefficients with `i+j+k < d+1`; `fmm_cheb.txx:807`), and all its
near tables act between such vectors. At our order 8 in 3D that is 120 unknowns
per leaf for 512, and a factor 18 in the size and the application of a table.

At equal order that is not equal accuracy. The measurement
(`bench/volume/truncation.jl`): a feature of unit size (a Gaussian, `1/(1+r²)`, a
plane wave of any direction), a box of width `h` anywhere near it, its interpolant
on the `q^D` first-kind nodes with the coefficients outside a set dropped, and
`h*(ε)`, the largest width at which the sup error stays below `ε`. The sets:
tensor (all), total degree `Σk ≤ q-1`, Euclidean degree `Σk² ≤ (q-1)²`. With
`ρ = h*/h*(tensor)`, at `ε = 1e-6` (`1e-3` and `1e-9` agree to a few percent):

| `D` | feature | set | `|S|/q^D` at `q` = 4, 8, 16 | `ρ` at `q` = 4, 6, 8, 12, 16 |
|---|---|---|---|---|
| 2 | Gaussian | total | 0.62, 0.56, 0.53 | 0.76, 0.72, 0.71, 0.71, 0.71 |
| 2 | Gaussian | Euclidean | 0.69, 0.70, 0.75 | 0.83, 0.84, 0.87, 0.93, 0.97 |
| 2 | `1/(1+r²)` | total | | 0.76, 0.71, 0.71, 0.71, 0.71 |
| 2 | `1/(1+r²)` | Euclidean | | 1.00, 1.00, 0.96, 0.97, 0.96 |
| 2 | plane wave | total | | 0.60, 0.63, 0.65, 0.67, 0.67 |
| 2 | plane wave | Euclidean | | 0.69, 0.81, 0.84, 0.88, 0.91 |
| 3 | Gaussian | total | 0.31, 0.23, 0.20 | 0.67, 0.59, 0.57, 0.57, 0.57 |
| 3 | Gaussian | Euclidean | 0.45, 0.47, 0.50 | 0.75, 0.78, 0.83, 0.91, 0.95 |
| 3 | `1/(1+r²)` | total | | 0.67, 0.59, 0.57, 0.57, 0.57 |
| 3 | `1/(1+r²)` | Euclidean | | 1.00, 1.00, 0.94, 0.95, 0.92 |
| 3 | plane wave | total | | 0.45, 0.48, 0.50, 0.52, 0.53 |
| 3 | plane wave | Euclidean | | 0.65, 0.76, 0.81, 0.87, 0.94 |

The total-degree leaf must be smaller by `1/√D` (0.71 and 0.58), at every order
measured and not only asymptotically: the factor of Trefethen's analysis of
polynomial approximation in the hypercube (Proc. AMS 2017), in which the total
degree needed along the diagonal of the box is `√D` times the degree needed along
an axis. So at equal accuracy it has 2 times the leaves in 2D and 5.4 times in 3D,
and what it saves per leaf it spends on leaves. For the Gaussian at `ε = 1e-6`,
relative to tensor leaves of the same `q`:

| `D`, `q` | set | leaves and samples of `f` | unknowns, one-sided tables | two-sided tables |
|---|---|---|---|---|
| 2, 8 | total | 2.0 | 1.13 | 0.64 |
| 2, 8 | Euclidean | 1.33 | 0.94 | 0.66 |
| 3, 8 | total | 5.3 | 1.24 | 0.29 |
| 3, 8 | Euclidean | 1.77 | 0.82 | 0.38 |
| 3, 12 | total | 5.5 | 1.16 | 0.24 |
| 3, 12 | Euclidean | 1.34 | 0.65 | 0.32 |
| 3, 16 | Euclidean | 1.16 | 0.58 | 0.29 |

(One-sided: the density in the truncated basis, the potential at the `q^D` nodes,
tables `q^D × |S|`. Two-sided: the potential truncated as well, tables
`|S| × |S|`, as PVFMM's.) Each set at its own best `q`, the same costs per unit
volume come out at 0.22 to 0.32 (total) and 0.31 to 0.38 (Euclidean) for the
two-sided tables in 3D, 1.1 to 1.2 and 0.63 to 0.82 for the one-sided, and 5.4 and
1.2 to 1.4 for the samples.

The potential behaves as the density does. With the 2D box code on a uniform
tree (`bench/volume/truncation_potential.jl`: the density of a Gaussian `u`
truncated, the error of the potential at the nodes against `u`, orders 6, 8 and
12, `ε` from `1e-3` to `1e-9`): `ρ` is 0.69 to 0.94 for the total degree and 0.80
to 1.00 for the Euclidean with the source truncated, and 0.66 to 0.79 and 0.80 to
0.89 with the potential truncated too.

What follows for us:

- **Total degree: decided against.** No fewer unknowns at equal accuracy, 5.4
  times the leaves in 3D, hence that many more samples of `f` and that much more
  tree and far field, for a quarter of the near-table work. PVFMM's refinement
  also tests the kept coefficients only (`cheb_utils.txx:67-80`, the sum of the
  moduli on the shell `i+j+k = d`), so the corner it drops is never measured.
- **Euclidean degree: an option for 3D, not for 2D.** In 2D it buys 6 to 20% of
  the unknowns. In 3D it halves a leaf's unknowns for 5 to 20% in width: 0.6 to
  0.8 of the unknowns and one-sided table work, a third of the two-sided, for 1.2
  to 1.8 times the leaves. It changes nothing in the structure (the ghosts'
  prolongation, S2M and the tables take a coefficient subset as columns; the
  refinement measures the dropped coefficients from the tensor samples it has),
  so it can follow a tensor version once the 3D near field is measured, which at
  27 products of `q³ × q³` per leaf is expected to dominate there.

## 2. Symmetry of the near tables

**Classes of tables (PVFMM).** The class of an offset is its sorted absolute
value (`interac_list.txx:352-363`); only the representatives are built and stored
(`fmm_cheb.txx:488-497`), and a list is applied as a gather with a signed
permutation, one product per class over all its pairs, and a scatter with one
(`fmm_pts.txx:2134-2195`). On coefficients a reflection is the sign `(-1)^k` and
an axis swap an index permutation, composed with the permutation of the kernel's
components for vector kernels (`fmm_cheb.txx:219-293`). On nodal values, as ours,
a reflection is a permutation of the nodes (first-kind points are symmetric), no
signs. For our tables: the 9 same-level offsets are 3 classes and the 32
(slot, child) tables 5 in 2D, the 27 and 208 are 4 and 9 in 3D: 41 → 8 and
235 → 13. This is the plan of `docs/boxcode.md`; the same permutations give the
device code its lists of refined-colleague pairs by class (2 in 2D, 3 in 3D)
instead of by slot.

**Orbits of entries (volumential).** Every entry (source mode, target node,
case) is canonicalised under all signed axis permutations, 8 in 2D and 48 in 3D,
and the singular quadrature runs once per orbit
(`nearfield_potential_table.py:2348-2356, 2492-2514, 3554-3570`; the orbit count
in closed form, `orbit_arithmetic.py:780-828`). Its documentation quotes
101,331 → 2,510 entries for the 3D Laplace kernel at `q = 3` (docs). Beyond
the classes this uses the stabiliser of each representative offset (48 for the
self table, 8 for a face neighbour, 4 for an edge, 6 for a corner), about 2.7
times less quadrature again for our 3D set (inferred, from 235/48 against 13).
It fits the row-wise build of `tables.jl`: the target rows of a fundamental
domain of the stabiliser, the others by permutation of the columns.

For derivative and tensor kernels volumential restricts the group to the
permutations fixing the kernel's axes and builds every component separately
(`nearfield_potential_table.py:716-735`); the covariance `symmetry.jl` already
uses for the Stokeslet (`K(Rs, Rt) = R K Rᵀ`) keeps the full group over the set
of components (inferred).

## 3. Tables kept on disk

volumential keeps its tables in SQLite under (dimension, kernel, `q`, level),
with the orbit representatives and a revision of the builder, so that a
correction of the quadrature invalidates what was stored
(`table_manager.py:1146-1167`, `237-300`). PVFMM writes
`Precomp_<kernel>_q<deg>_m<mult>.data` with the quadrature-built matrices only
(`fmm_cheb.txx:157-211`). Our reason against a shared `OperatorCache` between box
codes (the snapping of the root box) does not apply to the unit tables, which do
not know the box. At 0.3 s the 2D build needs none; the 3D build time decides.

## 4. Smaller items

- **A build that checks itself (PVFMM).** `cheb_integ` raises the order of its
  rule by 1.3 until two successive tables agree to `eps·n` and reports a failure
  at 300 (`cheb_utils.txx:791-812`). Ours has fixed rules and tests against
  closed forms; the check is a guard for a kernel added later.
- **Scale per component (PVFMM).** The level scale is `2^(exponent)` per kernel
  component inside the permutation's diagonal, the volume element included
  (`fmm_cheb.txx:227-238, 314-319`); scale-invariant kernels run all levels in
  one pass (`fmm_tree.txx:138-152`). 3D Stokes needs exponents per component and
  no matrix law; the matrix `log_scaling` is a 2D matter, which PVFMM does not
  have (`int dim=3; //Only supporting 3D`, `fmm_cheb.txx:85`).
- **Kernels with a length scale (volumential).** `G_k = G₀ + Σ βₙ(k) φₙ(r) +
  smooth`, `φₙ = r²ⁿ log r` in 2D and `r^(2j-1)` in 3D, one reference table per
  `φₙ` scaled as a homogeneous kernel's and the remainder by a smooth rule
  (`wranglers/helmholtz_split.py:1453-1509, 1792-1836`); its documentation gives
  a saturation near `1e-11` at `q = 15` (docs). Otherwise both codes build tables
  per level (`precomp_mat.txx:31`, `list1.py:430-444`). The `φₙ` obey a
  triangular scaling law, the shape of our `log_scaling` (inferred).
- **Periodic boxes (PVFMM).** The root is its own colleague, so the near tables
  serve across the boundary (`mpi_tree.txx:1078-1104`), and the mean density
  goes through an analytic potential (`-r²/6` for Laplace) added to the root's
  operator and subtracted per leaf (`fmm_cheb.txx:1076-1130`).

## 5. Where the three codes agree, or ours differs on purpose

- **Near quadrature.** Both use one construction for inside and outside targets:
  the singular rule centred at the target clipped into the source box (PVFMM:
  six pyramids, `cheb_utils.txx:507-698`, clamp at `601-604`; volumential:
  orthants and collapsed simplices, Gauss in the regular variables and tanh-sinh
  in the radial one, `nearfield_potential_table.py:3236-3240`,
  `singular_integral_2d.py:861-901`). The basis is never extrapolated, which was
  our objection to a corner construction outside; nothing is gained in accuracy
  over our Duffy rule inside and subdivision outside.
- **Scaling of the log kernel.** volumential's `log(w)` times a "mode
  normaliser", its quadrature weights (`list1.py:340-344`), is our `ω` term.
- **Coarse next to fine.** PVFMM has tables for the coarse source next to a fine
  target (U0) and takes the X list by quadrature to the check surface
  (`fmm_cheb.txx:599-630, 752-789`); volumential has direct tables for the three
  size ratios and takes its List 4 from the coarse leaf's nodes as points,
  upsampled to `⌈1.5q⌉` Gauss nodes because point quadrature at half a source
  width is that much worse (`wranglers/list4_upsampling.py:23-52`). Our ghosts
  removed the direction; since then (`docs/boxcode.md`, The near field, without
  ghosts) direct tables of a source of twice the width take it, the separated
  sources included (152 of the 208 in 3D, as for the fine tables).
- **Fine next to coarse, the separated children.** PVFMM: multipole to the
  target's Chebyshev nodes and a fit, no quadrature (`fmm_cheb.txx:733-751`);
  volumential: multipoles evaluated at the nodes. Ours sums them through tables
  (decided against a W list). In 3D 152 of the 208 fine tables are of this kind,
  which is worth one measurement there.
- **Sources of the far field.** volumential: the nodes as points with the
  quadrature weights (`volume_fmm.py:954-959`). PVFMM and ours: matrices on the
  leaf's data with the pseudo-inverse folded in (`fmm_cheb.txx:523-582`).
- **Refinement.** PVFMM: the top shell's coefficients against an absolute
  tolerance, no weight of the box and no scale (`cheb_utils.txx:67-80`,
  `cheb_node.txx:96-134`). volumential: flags from the user; its example refines
  the leaves above half the largest indicator up to a budget
  (`examples/laplace2d_adaptive.py:119-162`). Ours is the tolerance in units of
  `u`.
- **Gradients.** Tables of the derivative kernel in both (one power of `w`
  less, no log term: `list1.py:284-321`); PVFMM can also differentiate the output
  coefficients (`cheb_utils.txx:852-955`). The tables are our plan.
- **2:1 balance** is required by all three.

## 6. Looked for and not found

In either code: refinement on the potential, a treatment of continuity across
leaf faces, tables for second derivatives (volumential refuses mixed source and
target derivatives as hypersingular, `nearfield_potential_table.py:834-848`),
symmetry between the components of a tensor kernel, kernel-specific closed forms
for the tables (our decision against the anti-Laplacian construction has
company), and a 2D path in PVFMM.
