# On the A6000: what the six-product form (the 3×3 blocks' symmetry, M_ab = M_ba) could save in a whole Stokeslet
# application, in the near field and in the translations by parent pairs (the M2L), at the planner's plans (p = 6).
# Per case: the stages' times; the profiled kernel time of the near stage, of the passes and of the M2L, each split
# into the GEMMs and the rest (gathers, scatters); the GEMM time of the six-product form over the nine-product one,
# timed at the stage's own shapes (the near: 27 slots of (3k)² against 162 of k², at its chunk; the M2L: per chunk an
# (8n)² GEMM, n = 3N + 1, against six of (8N)²); and the application with both replaced, the gathers and scatters
# taking 1.5 or 2 times as long (they would move six blocks where they move three).
#     julia --project=bench/cuda -t auto bench/volume/stokes_split/s6_application.jl
using CUDA, FlexibleFMM, StaticArrays, Printf, KernelAbstractions
using CUDA.CUBLAS
import Logging
const FM = FlexibleFMM
const KA = KernelAbstractions
include(joinpath(@__DIR__, "..", "error_model", "problems.jl"))
quiet(g) = Logging.with_logger(g, Logging.NullLogger())
S = Stokeslet3D()
cal = FM._calibration_trees()
function planned_tree(pname, tol, q, n)
    bc = quiet(() -> BoxCode(CubeKernelIndependent{3}(S; p=4), FLOWS[pname]; bbox=BOX, tol=tol, order=q, degree=n, threaded=true))
    return bc.fmm.tree
end
cases = Any[("uniform", cal.trees[cal.uniform], 8, 10)]
for (pname, tol, q, n) in (("flow", 1e-4, 9, 11), ("many", 1e-3, 7, 9), ("many", 1e-4, 8, 10))
    push!(cases, ("$pname $tol", planned_tree(pname, tol, q, n), q, n))
end
isgemm(name) = occursin(r"gemm|cutlass|sm\d+_xmma|ampere_|cublas"i, name)
function kernel_split(f)                      # the profiled kernel time of f(), GEMMs and the rest, the best of 5
    f(); CUDA.synchronize()
    best = (Inf, Inf)
    for _ in 1:5
        dev = (CUDA.@profile f()).device
        g = o = 0.0
        for i in eachindex(dev.name)
            nm = dev.name[i]
            (nm === missing || occursin(r"^\[copy|^\[set", nm)) && continue
            isgemm(nm) ? (g += dev.stop[i] - dev.start[i]) : (o += dev.stop[i] - dev.start[i])
        end
        sum(best) > g + o && (best = (g, o))
    end
    return best
end
function best(g; mintime=0.2)
    g(); CUDA.synchronize()
    t = Inf; k = 0; t0 = time()
    while k < 5 || time() - t0 < mintime
        t = min(t, CUDA.@elapsed g())
        k += 1
    end
    return t
end
bgemm!(Y, A, X) = CUBLAS.gemm_strided_batched!('N', 'N', 1f0, A, X, 0f0, Y)
# nine products: nb slots of (3k)²·(3k × len); six: 6·nb of k²·(k × len)
function ratio(k3, k, len, nb)
    A3 = CUDA.rand(Float32, k3, k3, nb); X3 = CUDA.rand(Float32, k3, len, nb); Y3 = CUDA.zeros(Float32, k3, len, nb)
    A1 = CUDA.rand(Float32, k, k, 6nb); X1 = CUDA.rand(Float32, k, len, 6nb); Y1 = CUDA.zeros(Float32, k, len, 6nb)
    t9 = best(() -> bgemm!(Y3, A3, X3)); t6 = best(() -> bgemm!(Y1, A1, X1))
    A3 = X3 = Y3 = A1 = X1 = Y1 = nothing; GC.gc(); CUDA.reclaim()
    return t9, t6
end
@printf("%-12s %-6s %6s | %8s %8s %8s | %-24s | %-24s | %-24s | %5s %5s | %s\n", "tree", "q n p", "leaves", "all ms", "near",
        "passes", "near: GEMM, rest (ms)", "passes: GEMM, rest", "M2L: GEMM, rest", "r nr", "r M2L", "six products: all, ×1.5 / ×2 the rest")
for (name, tree, q, n) in cases
    p = 6
    dens = rand(3 * q^3, count(tree.leaf))
    bc = FM._boxcode(CubeKernelIndependent{3}(S; p=p), tree, q, dens, 1e-6, 1.0, 0; degree=n, tables=FM.near_tables(S, Val(3), q))
    d = DeviceBoxCode(bc, CuArray; eltype=Float32)
    fv = CuArray(Float32.(dens))
    t = FM._device_stage_times(d, fv, 0.3; passes=true)
    be = get_backend(d.F)
    d.co && FM._to_coefficients!(d.C, d, fv)
    FM._device_volume_densities!(d, d.co ? d.C : fv, be)
    U = d.co ? d.C : similar(fv)
    ng, nr = kernel_split(() -> FM._device_volume_near!(U, d, be))
    pg, pr = kernel_split(() -> FM._device_volume_passes!(d; sync=false))
    bm = d.blocks
    bm === nothing && error("no parent pairs at $name")
    mg, mr = kernel_split(() -> FM._block_m2l!(bm, d.plan, be))
    # the near: the same-level products at the stage's chunk
    k = FM._basis_rows(q, n)
    t9, t6 = ratio(3k, k, d.near_chunk, 27)
    rn = t6 / t9
    # the M2L: per chunk, an (8n)² GEMM against six of (8N)²
    nbk = size(bm.B[1], 1); N = (nbk ÷ 8 - 1) ÷ 3
    nbk == 8 * (3N + 1) || error("a block of $nbk rows")
    lens = Dict{Int,Int}()
    for ch in bm.chunks; lens[ch.len] = get(lens, ch.len, 0) + 1; end
    m9 = m6 = 0.0
    for (len, cnt) in lens
        a, b = ratio(nbk, 8N, len, 1)
        m9 += cnt * a; m6 += cnt * b
    end
    rm = m6 / m9
    est(f) = t["all"] - ng * (1 - rn) + nr * (f - 1) - mg * (1 - rm) + mr * (f - 1)
    @printf("%-12s %2d %2d %d %6d | %8.2f %8.2f %8.2f | %7.2f %7.2f (%4.1f%%) | %7.2f %7.2f (%4.1f%%) | %7.2f %7.2f (%4.1f%%) | %5.2f %5.2f | %7.2f, %7.2f (%.2fx) / %7.2f (%.2fx)\n",
            name, q, n, p, count(tree.leaf), 1e3t["all"], 1e3t["near"], 1e3t["passes"], 1e3ng, 1e3nr, 100nr / (ng + nr),
            1e3pg, 1e3pr, 100pr / (pg + pr), 1e3mg, 1e3mr, 100mr / (mg + mr), rn, rm,
            1e3t["all"], 1e3est(1.5), t["all"] / est(1.5), 1e3est(2.0), t["all"] / est(2.0))
    flush(stdout)
    d = nothing; GC.gc(); CUDA.reclaim()
end
