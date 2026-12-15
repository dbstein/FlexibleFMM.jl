# The cube's device box code three ways: its dense translations by parent pairs (`BlockM2L`, the default), and its
# compressed translations (`compress=true`) by sibling groups and lists (`pairs=false`) and by pairs of parents
# (`pairs=true`, `BBPairs`, as the black box's), on bench/volume/bench.jl's planned cube cases in Float32 on CUDA:
# the best times of each, interleaved, and the node errors against the host's Float64 box code over max|u|.
# Run from the package root: julia --project=bench/cuda -t 16 bench/method_comparison/cube_compressed_pairs.jl
# Environment: WISDOM= (default cuda_f32_wisdom.toml), CASES=name@tol,…, CUT= the compression's cutoff (default its
# own, 8ε in Float32). Logs: logs/cube_compressed_pairs_*.log.
using FlexibleFMM, StaticArrays, Random, Printf, LinearAlgebra, CUDA
import Logging
const BENCH = joinpath(@__DIR__, "..", "volume", "bench.jl")
let L = readlines(BENCH)
    include_string(Main, join(L[findfirst(startswith("struct Gaussians"), L):findfirst(startswith("# ---- the error"), L)-1], "\n"))
end
function steady(g, mintime=0.5)
    t = Inf; k, t0 = 0, time()
    while k < 3 || time() - t0 < mintime
        t = min(t, @elapsed g()); k += 1
    end
    return t
end
cut = parse(Float64, get(ENV, "CUT", "0"))
import_boxcode_wisdom(get(ENV, "WISDOM", "cuda_f32_wisdom.toml"))
cases = [("paper", 1e-3), ("two", 1e-3), ("two", 1e-5), ("many", 1e-3), ("many", 1e-5), ("flow", 1e-3), ("flow", 1e-4),
         ("flowmany", 1e-3)]
haskey(ENV, "CASES") && (cases = [(split(c, "@")[1], parse(Float64, split(c, "@")[2])) for c in split(ENV["CASES"], ",")])
println("# cube_compressed_pairs.jl, ", CUDA.name(CUDA.device()), ", Float32, cut ", cut == 0 ? "the default" : cut)
box = (zero(SVector{3,Float64}), 1.0)
const VARIANTS = [("dense pairs", (compress=false,)), ("compr groups", (compress=true, pairs=false)),
                  ("compr pairs", (compress=true, pairs=true))]
for (name, tol) in cases
    K, F = problem(name, Val(3))
    pl = Logging.with_logger(Logging.NullLogger()) do
        plan_boxcode(K, F; bbox=box, tol=tol, device=CuArray, eltype=Float32, methods=[:cube])
    end
    bc = BoxCode(pl)
    m = bc.fmm.method
    ws = BoxWorkspace(bc); uh = similar(bc.density); volume_potential!(uh, bc, bc.density, ws)
    S = maximum(abs, uh)
    fv = CuArray(Float32.(bc.density))
    res = Any[]
    for (lab, kw) in VARIANTS
        d = DeviceBoxCode(bc, CuArray; eltype=Float32, cut=cut, kw...)
        u = similar(fv); volume_potential!(u, d, fv); volume_potential!(u, d, fv)
        np = d.plan.blocks isa FlexibleFMM.BBCompressedM2L ? sum(p -> p === nothing ? 0 : p.np, d.plan.blocks.pairs) : 0
        push!(res, (lab=lab, d=d, u=u, t=Inf, err=maximum(abs, Array(u) .- uh) / S, np=np))
    end
    for r in 1:3, i in eachindex(res)
        x = res[i]; GC.gc(); sleep(0.2)
        res[i] = merge(x, (t=min(x.t, steady(() -> volume_potential!(x.u, x.d, fv))),))
    end
    @printf("%-8s %.0e | q %2d n %2s p %d L %d N %9d |", name, tol, bc.order, bc.degree === nothing ? "-" : string(bc.degree),
            m.p, FlexibleFMM.nlevels(bc.fmm.tree), length(bc.density) ÷ bc.ncomp)
    for x in res
        @printf(" %s %7.3f ms err %.2e%s |", x.lab, 1e3x.t, x.err, x.lab == "compr pairs" ? @sprintf(" (%d pairs)", x.np) : "")
    end
    @printf(" tol·scale %.1e\n", tol * bc.scale / S)
    flush(stdout)
end
