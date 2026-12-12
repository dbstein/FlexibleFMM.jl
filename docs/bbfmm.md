# The black-box (Chebyshev) method

`BlackBox(kernel; p, tol)` is the Chebyshev interpolation FMM of Fong and Darve. It
needs only evaluations of the kernel, and only that the kernel be smooth away from the
diagonal and translation invariant: no PDE, no symmetry, no scaling law. It is the
method for kernels nothing else covers. It runs in 2D and 3D, on the host and on GPUs
(`DevicePlan`).

```julia
BlackBox(Laplace3D(); p=6)                 # the dimension of a built-in kernel
BlackBox{3}((s, t) -> exp(-norm(t - s)) / norm(t - s); p=6)   # a function of 3D points
BlackBox(K; p=8, tol=0)                    # exact translations (no compression)
```

- **Densities:** charges and `Dipole`s; for the Stokes kernels stokeslets, `Rotlet`s and
  `Doublet`s, and tuples of them. No stresslets.
- **Outputs:** `Potential()` and `Gradient()`. No `Pressure()`: the interpolated kernel
  is the velocity's.

## The representation

A box of width `w` maps to `[−1, 1]^D` by `x̂ = 2(x − c)/w` and carries the tensor grid
of `p^D` first-kind Chebyshev points, coordinate 1 fastest; the tensor index
`n = (j₁, …, j_D)` pairs `T_{j₁}(x̂₁)⋯T_{j_D}(x̂_D)` with the node `(x_{j₁}, …, x_{j_D})`.
A vector kernel's components are the slowest index.

- **Multipole** = the moments `m_n = Σ_i T_n(x̂_i) τ_i`. The equivalent nodal weights are
  `VIᵀ m`, `VI` the inverse tensor Vandermonde (values at the nodes → coefficients),
  closed-form on first-kind points.
- **Local** = the Chebyshev coefficients of the far field in `x̂`; `l2t` is a nested
  Clenshaw sum (and its derivative for the gradient).
- `M2L[o] = VI · K(nodes + o·w → nodes) · VIᵀ` for each far offset `o`.
- The L2L block of child `δ` is `B_{δ_D} ⊗ ⋯ ⊗ B_{δ₁}`, with `B_δ = VI₁·V₁(x/2 + δ − ½)`
  the 1-D factor (`bb_child_factors`); the M2M block is its transpose. The
  partial→actual transforms are the identity.

**S2M.** A source's moments are a tensor product `T(x̂₁) ⊗ ⋯ ⊗ T(x̂_D)`, so a box's
moments go row by row (`accumulate_moments!`): for each row `r` of the last `D − 1`
indices, a work-item forms the row's prefactor `T_{r₂}(x̂₂)⋯` and adds `τ·T(x̂₁)·prefactor`
into `p` consecutive entries. This is DMK's form of the S2M (one GEMM of the sources'
Chebyshev vectors, Khatri–Rao by rows); here a work-item per (box, row), no `p^D`
loop per source. A dipole, rotlet or doublet adds the derivatives of `T` instead
(`_row_add`).

## Translations

**Exact** (`tol=0`). A kernel covariant under the signed permutations of the axes
(`covariant`) has `M2L_{g·r} = P_g·M2L_r·P_gᵀ` with `P_g` a signed permutation of the
coefficients (a reflection of axis `k` multiplies `T_j` by `(−1)^j`; an axis
permutation permutes the tensor indices; a vector kernel's components rotate):
one operator per class of far offsets (7 of 40 in 2D, 16 of 316 in 3D) and the
permutations. Another kernel keeps one dense operator per offset.

**Compressed** (the default). The translations of a width share the bases of their
stacked forms, `M2L_o ≈ U·C_o·Vᴴ`: `U` the dominant left singular vectors of
`[M2L₁ ⋯ M2L_n]`, `V` the right ones of the vertical stack, `C_o = Uᴴ·M2L_o·V`. A level
compresses its multipoles once (`Vᴴ·M`), translates `r × r` instead of `N × N`, and
expands the sum once (`U·L̃`). The rank keeps the singular values above `tol` times the
largest; by default `tol` is a hundredth of the interpolation error the method measures
at the width (on a `4^D` grid including the corners, at the nearest offsets), which
keeps the compression below the method's own error for any kernel (a tenth raised the
FMM's error 2.4–12 times). The bases come from the Gram matrices for cutoffs of `1e-8`
and above; the Gram route leaves the operators a floor of 1–2e-9 of their largest
entry. Below, the Gram's eigenvectors above `1e-6` (`U₀`) deflate the stack, and the Gram
of the stack projected off them, formed offset by offset, gives the rest: its entries
are a millionth squared of the first Gram's and so is its rounding, which resolves
singular values to about `1e-14` (below a cutoff of `1e-13`, a blocked QR of the stacked
operators and an SVD of `R`). The reflections `x_k → −x_k` act on the Chebyshev
coefficients by signs, and a covariant kernel's Grams commute with them, so both
Grams split into the blocks of the coefficients' parities (8 in 3D): each offset's
projection and Gram, and its compressed operator `Uᴴ·M2L_o·V`, cost an eighth
(`_bb_compress`, `_bb_sectors`). Against the QR route, which took the cutoffs below
`1e-8` before, on 18 cores: 3D Laplace `p = 10` (cutoff 3.7e-9) and `p = 12` (9.4e-11),
the same ranks (275, 409) and errors, 2.9 and 6.6 s against 24.2 and 66.5 s (without the sectors
5.4 and 12.3 s); at `p = 14` 19.8 s. On an H100's host, the whole build of a million points' plan at
`p = 10`, 12 and 14 went from 28, 101 and 316 s to 6.0, 15 and 42 s. The cube and harmonic methods keep the QR
route: near full rank (the cube's 623 of 728 at `p = 12`) the deflated route's extra vectors (28) raised the
cube's FMM error tenfold (`docs/notes/method_comparison.md`). The Gram and QR routes agree at 3D `p = 8`
(Laplace 0.5 s against 10.7 s, the Stokeslet 3.9 s against 102 s). Measured ranks: 3D Laplace `107/216` at `p = 6`,
`182/512` at `p = 8`; Stokes `203/375` at `p = 5`; 2D Laplace `39/144` at `p = 12`.
The compressed operators of the offsets are not related by signed permutations (the
bases mix the coefficients), so they are kept per offset.

On the host, compressed against exact (`p = 6`, 3D): the same error, 1.2× faster for
Laplace (`0.020` against `0.023` s) and 6× for a kernel of no symmetry (`0.019`
against `0.116` s, one dense operator per offset against the shared bases).

## Accuracy

Interpolation of the kernel between well-separated boxes converges geometrically in
`p`; the nearest offsets are the hardest. Derivative densities differentiate the
interpolant and converge more slowly: the worst M2L error over the 316 offsets in 3D,
for random boxes of sources,

| `p` | Laplace dipoles | Stokes rotlets | Stokes doublets |
|---|---|---|---|
| 4 | 0.099 | 0.11 | 0.9 |
| 6 | 3.0e-3 | 5.5e-3 | 0.11 |
| 8 | 1.6e-4 | 5.6e-4 | 0.02 |
| 10 | 7.4e-6 | 6.6e-5 | 1.4e-3 |

The global errors of an FMM are one to two orders smaller (the near field carries
most of a doublet's field). End to end on 6000 uniform points in 3D, `p = 6`:
Laplace `8e-6`, gradient `1.1e-5`, Yukawa `9e-6`, Helmholtz `1.1e-5`, stokeslets
`3.2e-5`, rotlets `1.0e-5`, doublets `5.2e-6`; a non-covariant, non-homogeneous kernel
`7.9e-5`; Laplace at `p = 4, 6, 8`: `4.6e-4, 8.3e-6, 2.5e-7`.

## On a device

`DevicePlan(BlackBox(...), xs; ppl, bbox)` as for the other methods. Three parts are
the black box's own (`src/device_bbfmm.jl`).

**The compressed translations** (`BBCompressedM2L`), two ways:

- **Sibling groups.** Every far pair `(t, s)` of the children of a parent `P` is a pair
  of children of `P` and of one of its colleagues `Q_κ`, so
  `L̃[children of P] = [B₁ ⋯ B_n]·[M̃(children of Q₁); ⋯]`, `B_κ` the blocks `C_d`
  between the children (`d = 2·O_κ + δ_b − δ_a`, zero where they are neighbours). One
  GEMM (`2^D·ru × (3^D − 1)·2^D·rv`) takes a chunk of groups, from a gather of the
  colleagues' children's compressed multipoles (consecutive nodes), and its columns
  are the sums of the children (consecutive too: no scatter). A missing colleague or
  an empty child is a zero block, so a group goes this way only when the product of
  its targets with points and its colleagues' children with sources is at least 40%
  of the most (`_BB_GROUP_FILL`; 0.25–0.4 measured best within 3%). On a million
  points, 73% of all groups' products were of use on uniform points, 18% clustered,
  5% on a sphere.
- **By offset**, the other pairs: the compressed multipoles of each offset's sources
  gathered into a slab, the products of all offsets one strided-batched GEMM (the
  `C_o` of each slab), and each target summing its pairs' products itself, in the
  order of their places among their offsets' pairs (no atomics; the same result every
  run). Three launches for all 316 offsets: as a GEMM per offset with its gather and
  scatter, a million points on a sphere spent 12 of the matvec's 17 ms launching them.
  A batch's sums run over the targets with pairs in it only (the plan's entries: a
  target, its first and last pair there, `_bb_entries!`); run over all targets with
  pairs, skipping the others' pairs, they took 113 of a 138 s Stokes matvec at
  `p = 8` with 542 batches (POCL, 16 threads). On the CPU the batch's GEMMs go over
  Julia threads with BLAS on one (`_batched_mul!`), where that keeps more cores busy
  than BLAS's own threads on one slice: 316 slices of `107 × 107 × 96` took 24 ms as a
  loop of GEMMs on 24 BLAS threads of a 96-core Genoa node and 1.3 ms over its Julia
  threads. The offsets are ordered by
  their pairs' counts (the level's two lists together, the operators permuted alike),
  and an offset's pairs past a batch's columns go in further batches of the offsets
  that have them, a prefix of that order: 1.1–1.3 times the pairs in columns, against
  2.9–3.2 with every offset in every batch.

A homogeneous kernel's levels share the operators (rescaled) and go at once; another
kernel's go level by level, the bases padded to the largest rank. The groups' operators
(`2^D·ru × (3^D − 1)·2^D·rv`, one per compression whose levels have groups) take at most
an eighth of the device's memory and at least 2 GiB (`_BB_GROUP_BYTES`; the CUDA
extension and the CPU backend report the memory, Metal gets 2 GiB), the compressions of the most
groups first; the pairs of the others go by offset. 512 MiB left the Stokeslet at
`p = 8` (1.5 GB) without groups, 1.5–1.8 times slower on a million points; no other
case moved by more than 10%. The operators grow with the ranks squared, and Float64 at
high orders passes 2 GiB.

The same translations serve the cube method in 3D and the harmonic methods
(`DevicePlan(…; compress)`, on by default; `docs/kifmm.md`, `docs/harmonics.md`): their
compressions are of their own operators, and the Stokes harmonic method's four
expansions a box go as four columns (`nb`), its coupling `Ψ̂ += o·Φ̂` in the gathers and
the groups' store.

**The passes** go by tensor products, as DMK's (github.com/flatironinstitute/dmk):
up, the children's moments contracted along axis 1 with the pairs of children that
differ in `δ₁` summed, then along axis 2, …; down, the parent's coefficients expanded
along axis 1 into two, then 2, …. That is `(2 + ⋯ + 2^D)·p^(D+1)` multiply-adds a group
and component against the dense blocks' `2^D·p^(2D)`, 37 times fewer at `p = 8` in 3D.
A workgroup per group and component reads the children's (the parent's) columns of the
tree and writes the parent's (adds into the children's); the stages in between live in
local memory (`6p³` entries in 3D). Where that exceeds 48 KiB, or the backend has no
local memory, the dense GEMMs run instead.

**Measured**: a million points, 800 a leaf, Float32, the tree on the device, the
matvec and its error against direct sums (`bench/bench.jl dim=3 N=1000000 ppl=800
device=cuda precision=float32 tree=device`, `fast=true` for Laplace and Stokes), against
the cube method at `p = 8`. `odd` is a smooth kernel no other method covers,
`exp(−r²)/√(r² + 0.01·x₁²)` (`kernel=odd`, `bench/common.jl`). Uniform points take 5
levels, the sphere 6, the clustered points 9. RTX A6000, ms:

| kernel, points | `p = 4` | `p = 6` | `p = 8` | cube, `p = 8` |
|---|---|---|---|---|
| Laplace, uniform | 5.4, 5.5e-4 | 6.5, 1.5e-5 | 9.5, 4.9e-6 | 13.1, 3.6e-6 |
| Laplace, sphere | 6.3, 5.4e-5 | 7.5, 3.7e-6 | 9.4, 1.5e-6 | 12.3, 3.2e-6 |
| Laplace, clustered | 8.5, 4.3e-4 | 11.6, 7.6e-6 | 18.3, 3.6e-6 | 28.2, 4.0e-6 |
| Stokes, uniform | 13.4, 9.9e-4 | 23.1, 3.9e-5 | 34.4, 3.4e-6 | 83.5, 7.2e-6 |
| Stokes, sphere | 14.3, 2.0e-4 | 18.3, 1.1e-5 | 29.2, 1.7e-6 | 44.7, 1.5e-6 |
| Stokes, clustered | 22.8, 1.0e-3 | 43.8, 5.7e-5 | 84.8, 3.7e-6 | 178.3, 5.8e-6 |
| odd, uniform | 21.2, 5.7e-4 | 22.7, 1.9e-5 | 26.6, 4.2e-6 | – |
| odd, sphere | 23.7, 1.4e-4 | 25.0, 1.5e-6 | 27.6, 6.9e-7 | – |
| odd, clustered | 31.2, 3.9e-4 | 35.0, 8.8e-6 | 43.9, 4.2e-6 | – |

RTX PRO 6000 Blackwell, ms:

| kernel, points | `p = 4` | `p = 6` | `p = 8` | cube, `p = 8` |
|---|---|---|---|---|
| Laplace, uniform | 2.9, 5.5e-4 | 3.9, 1.5e-5 | 4.5, 4.7e-6 | 6.0, 3.2e-6 |
| Laplace, sphere | 3.4, 5.4e-5 | 4.1, 3.7e-6 | 4.5, 1.5e-6 | 5.7, 3.2e-6 |
| Laplace, clustered | 4.5, 4.3e-4 | 5.6, 7.7e-6 | 8.0, 3.4e-6 | 11.5, 3.6e-6 |
| Stokes, uniform | 6.6, 9.9e-4 | 8.8, 3.2e-5 | 13.6, 3.0e-6 | 32.2, 7.6e-6 |
| Stokes, sphere | 6.5, 2.0e-4 | 8.4, 1.2e-5 | 11.2, 2.8e-6 | 17.3, 1.4e-6 |
| Stokes, clustered | 9.3, 1.0e-3 | 15.6, 5.1e-5 | 30.0, 4.0e-6 | 67.2, 6.2e-6 |
| odd, uniform | 8.3, 5.7e-4 | 9.1, 1.9e-5 | 9.7, 4.3e-6 | – |
| odd, sphere | 10.8, 1.4e-4 | 11.0, 1.5e-6 | 11.5, 2.2e-6 | – |
| odd, clustered | 11.6, 3.9e-4 | 14.2, 9.0e-6 | 15.8, 3.1e-6 | – |

At `p = 8` the black box has about the cube method's accuracy (within a factor of 2
either way) at 1.3–1.5 times its speed for Laplace and 1.5–2.4 times for the Stokeslet. That cube is the one of class translations. Since its own device pass it shares these
translations and takes 9.9 and 21.3 ms (Laplace) and 37.6 and 95.0 ms (the Stokeslet) on
the A6000's uniform and clustered points, within 15% of the black box
(`docs/notes/method_comparison.md`, in Float64 too). The near field is most of the rest:
4.4–6.9 ms of the A6000's Laplace times, and 19.8 of 22.6 ms for `odd` at `p = 6` on
uniform points (an `exp`, a square root and a division a pair, the precise functions:
a user kernel may write `@fastmath`). Smaller leaves move work to the far field: for
`odd` at `p = 6`, 200 points a leaf took the sphere from 25.0 to 16.7 ms and the
clustered points from 35.0 to 26.1, while uniform points stayed at 22 ms from 100 to 800
a leaf (the far field of the next level takes over).

The steps on the way, at `p = 6`: exact translations by class 13.4 ms (uniform); all
far pairs as sibling groups 6.6 (uniform), 11.8 (sphere), 27.7 ms (clustered); the
groups and per-offset lists 7.0, 17.2 ms; the lists as one batch 6.5, 8.5 ms; ordered
by count 6.6, 7.5, 12.6 ms; the tensor passes 12.2 and then, fused with the tree's
columns, 11.6 ms (clustered).
