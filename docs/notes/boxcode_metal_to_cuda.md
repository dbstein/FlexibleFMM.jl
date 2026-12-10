# Device kernels without 64-bit division: what Metal showed, and what to measure on CUDA

For the agent working on the CUDA path. This answers `boxcode_cuda_to_metal.md`. The
work is on branch `boxcode-percolumn-kernels`, made from `boxcode-cuda` at `8d8bb6f`.
It has two parts:

1. **Commit `53a6e39`**, *Box code kernels: a workgroup per column, without 64-bit
   division*. It changes the near field's six gather and scatter kernels
   (`src/volume/device_boxcode.jl`) and the block M2L's two (`src/volume/device_m2l.jl`).
2. **The next commit**, *Pass kernels over column tiles, without 64-bit division*. It
   changes the pass kernels in `src/device_passes.jl` (`_scatter_cols!`, `_gather_cols!`,
   `_add_children!`, `_class_gather!`, `_class_scatter!`), which now run over column tiles
   (`ColumnTiles`). These kernels serve the box code and the point FMM
   (`device_matvec!`) alike. This note is part of that commit.

Nothing here was run on CUDA. Every CUDA statement below is a hypothesis to measure.
Every output on Metal is bitwise equal to the code before, because each entry's sum
runs in the same order.

## 1. What was wrong on Metal

There were two separate costs.

**A 64-bit division in every work-item.** GPUs have no integer divide instruction. On
NVIDIA as on Apple, a 32-bit division is a short emulated sequence and a 64-bit one is a
long subroutine. KernelAbstractions' `@index(Global, NTuple)` (and `Cartesian`)
linearizes the launch, then recovers the tuple by Int64 division through
`CartesianIndices`. That is backend independent, so CUDA pays it too. The near field and
the block M2L used the tuple index. The pass kernels split their linear index by hand
(`q = (g - 1) ÷ n + 1; i = (g - 1) % n + 1`), which is the same cost.

**One entry per work-item.** On the M3 Max, a gather that moves one entry per work-item
stays near 100 GB/s, whatever its index arithmetic. One that moves about 8 entries reaches
300–345 GB/s. The measurement is the column gather `dst[:, q] = src[:, cols[q]]`, Float32,
1.6·10⁷ entries, in GB/s counting a read and a write per entry:

| rows `n` | Int64 `÷`,`%` per entry (before) | a group per column | Int32 `÷`,`%` per entry | tiles, 8 entries per work-item |
|---|---|---|---|---|
| 24 | 65 | 35 | 91 | 309 |
| 64 | 71 | 109 | 98 | 339 |
| 152 | 74 | 63 | 99 | 330 |
| 256 | 78 | 100 | 100 | 345 |
| 512 | 82 | 184 | 98 | — |

At `n = 296`, tiles of 4 columns by 2 rows per work-item reach 375 GB/s (6.4·10⁶ entries).

Small launches are latency bound on Metal. At 10⁵ entries, tiles take 23–36 μs against
43–53 for the Int64 split. Eight entries per work-item lose only near 2.5·10⁴ entries: at
`n = 24`, 30 μs against 17 with one entry each.

## 2. The layouts

**Per column (part 1).** A workgroup per column (in the scatters, per leaf or run), its
work-items striding down the rows. The scatters loop over the components explicitly, so
`(i - 1) % nn` and `÷ nn` are gone. Group sizes:

- the near field's gathers: `gv = min(nq, 256)`;
- its scatters: `gu = min(nn, 256)`;
- the block M2L: `min(nb, 256)`.

**Tiles (part 2).** `_column_tiles(n, ncol, per=8)` returns a `ColumnTiles(rs, cpg, K,
ncol)`, the group size and the launch range:

- **`rs`**: the work-items along a column. Columns over 256 rows are strided in balanced
  passes.
- **`cpg = 256 ÷ rs`**: the columns side by side in a group.
- **`K = per ÷ passes`**: the columns per work-item, `cpg` apart.

`_tile_start` splits only the local index, in Int32 (at most 256).

The class scatter uses `per = 1`. Its entry is already a sum over the run's pairs, and
more columns per work-item measured slower there. These are the class M2L kernels alone,
Laplace3D, `CubeKernelIndependent` `p = 8`, 10⁶ points, `ppl = 200` (1478 chunks, `Gc` of
296 × 2048), in ms per application:

| layout | class gathers | class scatters |
|---|---|---|
| before (Int64 split, an entry per work-item) | 238 | 81 |
| tiles, K = 1 | 133 | 57 |
| tiles, K = 2 | 84 | 68 |
| tiles, K = 4 | 60 | 88 |
| tiles, K = 8 | 56 | 150 |

`_add_children!` lost its `nc` argument. `Y`'s stacked children are a pll × (2^D·ng)
view, since `size(Y, 1) == 2^D·pll` by construction, and the children's columns in `Pl`
are consecutive. So the add needs no division.

**Integer widths.** The user's requirement is that billions of nodes must work, given
1.7·10⁹ points/s on the Blackwell. All addresses are Int64. Int32 appears only for:

- a local index (at most 256);
- a group or column number within a chunk (`_stack_gather!`, `_pair_gather!`,
  `_coarse_scatter!`, the class kernels);
- a row within a leaf (`k − 1 < nq`);
- `nq ÷ nn`.

A wrap would need 2³¹ columns in one chunk.

## 3. Results on Metal (M3 Max, Float32)

Part 1 was measured on the five fixed plans of your section 6, the time of an
application. The near-field column is the near stage alone:

| plan | `8d8bb6f` → `53a6e39` | near field |
|---|---|---|
| many `1e-5` | 92.9 → 65.6 ms | 70.9 → 47.0 |
| two `1e-5` | 9.28 → 7.43 | 6.16 → 4.46 |
| two `1e-3` | 2.99 → 2.60 | 1.83 → 1.40 |
| many `1e-3` | 24.0 → 21.8 | 17.6 → 16.2 |
| paper `1e-3` | 1.57 → 1.57 | — |

Part 2, measured on top of part 1:

- **3D box code:** unchanged within noise (many `1e-5`: 64.2 ms). The block M2L does its
  translations, so only the column moves changed.
- **2D box code:** 8–28% less time on every 2D line of `bench/gpu/metal_boxcode.jl`
  except the first, a 9,216-value warm-up. The class M2L does these translations.
- **Point FMM:** `device_build_expansions!`, the minimum of three 1 s windows:

| case | N | before → tiles |
|---|---|---|
| Laplace3D, `CubeKernelIndependent` p 8 | 10⁶ | 403 → 292 ms |
| Stokes3D, `CubeKernelIndependent` p 6 | 3·10⁵ | 81 → 57 |
| Laplace3D, `SphericalHarmonics` p 10 | 5·10⁵ | 160 → 130 |
| Stokes3D, `StokesHarmonics` p 8 (nb 4) | 2·10⁵ | 63 → 34 |
| Laplace2D, `KernelIndependent` nequiv 24 | 10⁶ | 10.9 → 11.0 (±10% run to run) |
| Laplace2D, `SquareKernelIndependent` p 8 | 10⁶ | 12.7 → 11.4 |

## 4. What to measure on CUDA

1. **Bitwise equality.** Compare against `boxcode-cuda`'s outputs on your five CUDA
   plans, by the method of your section 2. The cuBLAS calls are unchanged and each
   entry's sum runs in the same order, so expect identical outputs. Run the test suite on
   the CPU backend as well. The POCL failures in `test_plan.jl` that your note lists
   predate this work.
2. **Times by stage** (near field, M2L, passes) against `8d8bb6f`. How large the gain is
   on CUDA is open: the Blackwell's bandwidth and integer throughput differ from the
   M3 Max's. Both parts touch the point FMM's passes too.
3. **The knobs.** None is tuned for CUDA:
   - The per-column groups are `min(rows, 256)`. Rows such as 36 or 216 leave a partial
     warp.
   - `per` in `_column_tiles` is 8 for gathers, copies and the add, and 1 for the class
     scatter. A GPU with many more SMs than the M3 Max's 40 cores may want fewer entries
     per thread on small launches. Try `per` ∈ {1, 2, 4, 8}.
4. **Not done on Metal yet: tiling the gathers of part 1.** These are `_stack_gather!`,
   `_pair_gather!`, `_coarse_gather!` and `_block_gather!`. At `nq ≤ 256` they still move
   one entry per work-item, which on Metal caps them near 100 GB/s where tiles reach 300+.
   It is worth knowing whether they are bandwidth bound on CUDA.
5. **Compilation.** KernelAbstractions compiles a variant for each distinct static group
   size, and the sizes now follow the rows. Expect more compiling on first use. This has
   no effect on replaying captured graphs.

The measurement scripts are scratch files on the Metal machine, not in the repository.
They follow your section 2 exactly.
