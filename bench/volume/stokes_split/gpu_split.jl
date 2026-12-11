# On the A6000: the device box code's stages (all, io, near, passes) for the Stokeslet and for Laplace on the same
# tree, order and degree, at p = 4, 6, 8. The four-field (Tornberg–Greengard) far field is bounded by four Laplace
# passes: estimate = all_S − passes_S + 4·passes_L.
#     julia --project=bench/cuda -t auto bench/volume/stokes_split/gpu_split.jl
using CUDA, FlexibleFMM, StaticArrays, Printf, KernelAbstractions
import Logging
const FM = FlexibleFMM
include(joinpath(@__DIR__, "..", "error_model", "problems.jl"))
quiet(g) = Logging.with_logger(g, Logging.NullLogger())
S, L = Stokeslet3D(), Laplace3D()

cal = FM._calibration_trees()
uni = cal.trees[cal.uniform]
# (name, tree or (problem, tol, refine_tol), order, degree)
function planned_tree(pname, tol, q, n)
    F = FLOWS[pname]
    rt = FM._refinement_slack(Val(3)) * tol
    bc = quiet(() -> BoxCode(CubeKernelIndependent{3}(S; p=4), F; bbox=BOX, tol=tol, order=q, degree=n, threaded=true))
    return bc.fmm.tree
end
cases = Any[("uniform", uni, 8, 10), ("uniform", uni, 10, 13)]
for (pname, tol, q, n) in (("flow", 1e-4, 9, 11), ("many", 1e-3, 7, 9), ("many", 1e-4, 8, 10))
    push!(cases, ("$pname $tol", planned_tree(pname, tol, q, n), q, n))
end
stage(K, tree, q, n, p, tables) = begin
    C = FM.ncomp(K, Val(3))
    dens = rand(C * q^3, count(tree.leaf))
    bc = FM._boxcode(CubeKernelIndependent{3}(K; p=p), tree, q, dens, 1e-6, 1.0, 0; degree=n, tables=tables)
    d = DeviceBoxCode(bc, CuArray; eltype=Float32)
    t = FM._device_stage_times(d, CuArray(Float32.(dens)), 0.3; passes=true)
    blocks = d.blocks !== nothing
    d = nothing; GC.gc(); CUDA.reclaim()
    (t, blocks)
end
for (name, tree, q, n) in cases
    tS = FM.near_tables(S, Val(3), q); tL = FM.near_tables(L, Val(3), q)
    for p in (4, 6, 8)
        (a, bS), (b, bL) = stage(S, tree, q, n, p, tS), stage(L, tree, q, n, p, tL)
        est = a["all"] - a["passes"] + 4 * b["passes"]
        @printf("%-14s q %2d n %2d p %d | leaves %6d | Stokes all %7.2f near %7.2f passes %7.2f io %5.2f%s | Laplace all %6.2f near %6.2f passes %6.2f%s | passes S/L %4.1f near S/L %4.1f | 4-field est %7.2f ms (%.2fx)\n",
                name, q, n, p, count(tree.leaf), 1e3a["all"], 1e3a["near"], 1e3a["passes"], 1e3a["io"], bS ? " B" : "",
                1e3b["all"], 1e3b["near"], 1e3b["passes"], bL ? " B" : "", a["passes"] / b["passes"], a["near"] / b["near"],
                1e3est, a["all"] / est)
        flush(stdout)
    end
    tS = nothing; tL = nothing; GC.gc()
end
