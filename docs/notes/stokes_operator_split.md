# The Stokeslet's operators as sums of scalar ones: experiments and decision, 2026-12-10/11

**Question.** The Stokeslet box code (`Stokeslet3D`, `CubeKernelIndependent{3}`) does
about nine times Laplace's work. Every operator is a 3×3 block of scalar-kernel
blocks, and a product with one costs nine products of the size Laplace's. Can the
3k × 3k operators be applied as cheaper combinations of k × k ones?

**Decision: neither construction is built.** Two exact ones exist. Measured on an RTX
A6000 in Float32, at the plans `plan_boxcode` chose for the Stokeslet in the bench
(all at `p = 6`):
- **Six products (symmetric blocks):** a whole application would be at most
  1.01–1.13× faster (Experiment 2). The k × k GEMMs run well below the 3k × 3k
  GEMM's rate, and the gathers and scatters around them would move twice the blocks.
  Getting there needs new gather and scatter kernels for both the near field and the
  M2L, and operators reordered by component.
- **Four Laplace fields in the far field:** at most 1.1–1.4× faster at `tol ≈ 1e-3`
  on large trees, and slower at `1e-4` (Experiments 3 and 4). Its far field is 2–4×
  less accurate at the same `p`.

**What would reopen it:**
- **Six products:** a GPU where the k × k GEMMs run near the 3k × 3k ones' rate. The
  ceiling (six products at the nine's rate, gathers at no extra cost) is about 1.37×
  on these plans. `gemm_s6.jl` and `s6_application.jl` (section 4) answer it in a few
  minutes per GPU. Worth building only if they show 1.2× or more.
- **Four fields:** Float64 at tight tolerances, where the Stokeslet runs at `p ≥ 8`.
  At `p = 8` the bound on the gain was 1.7–2.1× (in Float32).

## 1. Six products: the blocks are symmetric

`G_ab = G_ba`, so the near tables and the cube method's M2L operators have
`M_ab = M_ba`. The operators with the pseudo-inverse folded in (S2M, L2T, M2M, L2L)
do not. For a symmetric block operator, `y = M·x` takes six k × k products:
- `P_ab = M_ab·(x_a + x_b)` for `a < b`;
- `Q_a = (M_aa − Σ_{b≠a} M_ab)·x_a`;
- `y_a = Q_a + Σ_{b≠a} P_ab`.

The products cost 2/3 of the nine-product form's flops. Six is the minimum: the six
distinct blocks are linearly independent (`σ_min/σ₁ ≥ 0.024`, `rank6.jl`). The trace
identity (`Σ_a T^{aa} = 2·T_Lap`) adds a seventh matrix rather than removing one.

**Checked** (`identities.jl`):
- The blocks are exactly symmetric in the near tables (order 4) and in the M2L at
  `p = 4` and 6 (its 3N × 3N part; the cube method's multipole has one more entry).
- In Float64 the six-product form agrees with the nine-product one to 1.7e-15.
- In Float32 its error is 0.26–0.68× the nine-product GEMM's, on near tables and on
  M2L at `p = 4` and 6.

### Experiment 1: the GEMMs alone

`gemm_s6.jl` times the near field's same-level product on random data with cuBLAS's
strided batched GEMM:
- **Nine products:** 27 slots of `(3k)² · (3k × len)`.
- **Six products:** 162 of `k² · (k × len)`.
- **Sums:** the input sums and output adds as separate broadcasts (81 sums of
  `k × len` in, 162 adds out).

`len` is the device box code's near chunk for the Stokeslet. A6000, Float32, best of
at least 5 runs and 0.5 s:

| order, degree | k | len | nine: 27 × (3k)² | six: 162 × k² | six ÷ nine | separate adds |
|---|---|---|---|---|---|---|
| 6, 8 | 135 | 2048 | 1.02 ms, 17.8 TF/s | 1.07 ms, 11.3 TF/s | 1.05 | 1.17 ms |
| 7, 9 | 190 | 2048 | 1.79 ms, 20.1 TF/s | 1.71 ms, 14.0 TF/s | 0.96 | 1.65 ms |
| 8, 10 | 256 | 1024 | 1.46 ms, 22.3 TF/s | 1.13 ms, 19.2 TF/s | 0.78 | 1.12 ms |
| 9, 11 | 334 | 1024 | 2.51 ms, 22.1 TF/s | 2.22 ms, 16.7 TF/s | 0.88 | 1.45 ms |
| 10, 13 | 500 | 512 | 2.84 ms, 21.9 TF/s | 2.21 ms, 18.8 TF/s | 0.78 | 1.10 ms |

At 2–4 times the chunk, the ratios are the same within 0.03, except order 6
(1.20). Two findings:
- **The k × k GEMMs are slower per flop:** 10–19 TFLOP/s against 18–23. So the six
  products save at most 22% of the GEMM time, against the flops' 33%.
- **The sums must be fused:** as separate passes over the data they cost as much as
  the GEMMs. They would have to go into the gather and the scatter.

### Experiment 2: the whole application

`s6_application.jl` profiles a Stokeslet application on the planner's trees and
plans:
- **Stage times:** the whole application, the near stage and the passes.
- **Kernel times:** the near stage, the passes and their M2L, each split into the
  GEMMs and the rest (gathers, scatters).
- **GEMM ratios:** six ÷ nine products at the stage's own shapes. The near field
  uses its chunk. The M2L goes by parent pairs: per chunk one `(8n)²` GEMM against
  six of `(8N)²`, `n = 3N + 1`, `8N = 1216` at `p = 6`.

From those it estimates the application with both stages done in six products, their
gathers and scatters taking 1.5× (by the bytes moved) or 2× (by the products' size)
as long:

| tree, order, degree | leaves | application | near: GEMMs, rest | M2L: GEMMs, rest | rest of the passes | six ÷ nine: near, M2L | with six products |
|---|---|---|---|---|---|---|---|
| uniform, 8, 10 | 512 | 2.57 ms | 0.79, 0.14 ms | 1.32, 0.09 ms | 0.13 ms | 0.78, 0.89 | 1.09× / 1.03× |
| flow `1e-4`, 9, 11 | 855 | 6.96 ms | 3.49, 0.67 ms | 2.05, 0.13 ms | 0.36 ms | 0.86, 0.82 | 1.07× / 1.01× |
| many `1e-3`, 7, 9 | 11460 | 60.2 ms | 16.5, 5.16 ms | 31.5, 1.84 ms | 1.52 ms | 0.92, 0.85 | 1.05× / 0.99× |
| many `1e-4`, 8, 10 | 14078 | 96.5 ms | 40.2, 8.32 ms | 38.6, 2.27 ms | 2.75 ms | 0.74, 0.86 | 1.13× / 1.06× |

All at `p = 6`.
- **GEMMs dominate:** the near field's and the M2L's GEMMs are 80–82% of the
  application, so the products are the right target.
- **The M2L's six products gain little:** 0.82–0.89, though `8N = 1216` is large.
  Why was not looked into.
- **The ceiling:** six products at the nine's rate (2/3 of the time) with gathers
  at no extra cost would give 1.36–1.38× on all four.

`p = 8` was not measured: in Float32 its parent-pair operators are over the 512 MB
cap, so its M2L goes by child pairs (`N = 296`), and the planner did not pick it.

## 2. Four Laplace fields in the far field (Tornberg–Greengard)

With `φ_b` the Laplace potential (`1/(4π r)`) of `f_b` and `φ₄` that of `y·f`:

    u_a = ½ [φ_a − Σ_b x_b ∂_a φ_b + ∂_a φ₄]

(the Stokeslet `(δ/r + r rᵀ/r³)/(8π)`; checked on 1000 random pairs to below 1e-15,
`identities.jl`).
- **The far field becomes four Laplace far fields:** M2M, M2L and L2L do 4/9 of the
  work, with Laplace's own operators, parent-pair blocks included.
- **The L2T takes gradients.**
- **The near field gains nothing:** 15 products where it has 9.

Recentring per box (`y − c`, as `src/operators/harmonics_stokes.jl` does for the
particle FMM, which already implements this construction) changes only the
rounding. Every operator is linear, so the truncation error is the same in global
coordinates.

### Experiment 3: a bound on the speed

`gpu_split.jl` times the stages of a Stokeslet application and of a Laplace one on
the same tree, order, degree and `p`. The four-field application is bounded by
today's with its passes replaced by four times Laplace's:
`all_S − passes_S + 4·passes_L`. A6000, Float32:

| p | whole application, Stokes ÷ bound | Stokes passes ÷ Laplace passes |
|---|---|---|
| 4 | 0.92–1.06 | 2.9–5.5 |
| 6 | 1.08–1.37 (the larger on trees of 10⁴ leaves) | 5.1–7.7 |
| 8 | 1.66–2.14 | 9.4–10.6 (the Stokes parent pairs off, over the 512 MB cap) |

### Experiment 4: the accuracy

`tg_far.jl` is a host prototype, in Float64. It builds Laplace's far field of the four
densities from the box code's own S2M, passes and locals, adds a gradient L2T, and
combines the fields at the nodes. Its far field is compared with the Stokeslet box
code's at the same `p`, both against the Stokeslet's at `p = 14`. The cases: flow,
aniso and multi, order 6 at `tol = 1e-3` and order 8 at `1e-5`. Error over `max|u|`:

| p | Stokeslet | four fields | ratio |
|---|---|---|---|
| 4 | 1.0–1.9e-3 | 3.1–4.3e-3 | 2.2–3.9 |
| 6 | 2.7–4.9e-5 | 5.7e-5–1.1e-4 | 1.8–3.9 |
| 8 | 6.5e-7–8.7e-7 | 1.3–3.2e-6 | 2.0–4.6 |
| 10 | 1.9–2.7e-8 | 2.6–7.5e-8 | 1.0–3.3 |

The gradients converge in `p` with a larger constant than the values. So at equal
accuracy the four-field version needs a `p` between the Stokeslet's and two above
it. In Float32 the planner's Stokes plans are at `p = 6`:
- **At `tol = 1e-3`:** four fields at `p = 6` (about 1e-4) can replace the
  Stokeslet at `p = 6` (`p = 4` misses). Gain: 1.1–1.4×.
- **At `tol = 1e-4`:** the four-field floor at `p = 6` (about 1.2e-4 with rounding)
  is over the tolerance. `p = 8` costs more than the Stokeslet at `p = 6` (on the
  "many" tree, 76 against 45 ms of passes). A loss.

Its Float32 rounding was measured only on a chain of one S2M, M2L and L2T
(`chain.jl`), not in a box code: at `p = 6`, 0.7–1.1e-5 against 1.8–4.0e-6 for the
Stokeslet; at `p = 8`, 1.1–2.7e-5 against 1.9–9.6e-5.

**To build it** on the device:
- an S2M of four densities;
- the `y − c` shifts in M2M, M2L and L2L, or global coordinates with their Float32
  cancellation;
- a gradient L2T;
- its own error tables and calibration.

## 3. Not pursued: a biharmonic form of the near field

`G = (2δ/r − ∂∂r)/(8π)`, so `u = 2L f − ∇B(∇·f)`: about 6k² per pair instead of 9k².
Integrating by parts over each leaf leaves terms on every leaf face, where the
piecewise-polynomial density jumps, and on the domain's boundary. Counted by hand
with them, it is 2364k against 2304k at k = 256 and 4305k against 4500k at k = 500:
no gain, and new face tables. In the far field it is the four-field construction.
The identity itself is checked in `identities.jl`.

## 4. The scripts

In `bench/volume/stokes_split/`, with their output in `logs/`. The GPU ones ran on an
RTX A6000.

| script | what | run |
|---|---|---|
| `identities.jl` | the four-field and biharmonic identities; the blocks' symmetry; six against nine products in Float64 and Float32 | `julia --project=. -t 1 bench/volume/stokes_split/identities.jl` |
| `rank6.jl` | the six blocks' singular values (six is the minimum) | `julia --project=. -t 1 bench/volume/stokes_split/rank6.jl` |
| `gemm_s6.jl` | Experiment 1 | `julia --project=bench/cuda -t auto bench/volume/stokes_split/gemm_s6.jl` |
| `s6_application.jl` | Experiment 2 | `julia --project=bench/cuda -t auto bench/volume/stokes_split/s6_application.jl` |
| `gpu_split.jl` | Experiment 3 | `julia --project=bench/cuda -t auto bench/volume/stokes_split/gpu_split.jl` |
| `tg_far.jl` | Experiment 4 | `julia --project=. -t 8 bench/volume/stokes_split/tg_far.jl` |
| `chain.jl` | one far translation's Float32 rounding, both forms | `julia --project=. -t 1 bench/volume/stokes_split/chain.jl` |

Their trees, but the uniform one, are the planner's for the flows of
`bench/volume/error_model/problems.jl`.
