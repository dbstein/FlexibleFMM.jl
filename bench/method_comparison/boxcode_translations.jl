# The device box code's translations by parent pairs against the particle FMM's compressed ones
# (`DeviceBoxCode(…; compress=true)`), on bench/volume/bench.jl's planned cases in Float32 on CUDA: the best times of
# both, interleaved, and the node errors against the host's Float64 box code, relative to max|u| (`docs/boxcode.md`).
# Run from the package root: julia --project=bench/cuda -t 16 bench/method_comparison/boxcode_translations.jl
# Environment: WISDOM= the wisdom file (default cuda_f32_wisdom.toml), CASES=name@tol,… (default the bench's
# paper, two, many at 1e-3 and 1e-5 and flow at 1e-3 and 1e-4), CUT= a cutoff for the cube's compression in place of
# its default (8ε in Float32). Log: logs/boxcode_translations_a6000.log.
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
haskey(ENV, "CUT") && (@eval FlexibleFMM._device_cut(m::FlexibleFMM.CubeKernelIndependent, tol::Real, ::Type{R}) where {R} = $(parse(Float64, ENV["CUT"])))
import_boxcode_wisdom(get(ENV, "WISDOM", "cuda_f32_wisdom.toml"))
cases = [("paper", 1e-3), ("two", 1e-3), ("two", 1e-5), ("many", 1e-3), ("many", 1e-5), ("flow", 1e-3), ("flow", 1e-4)]
haskey(ENV, "CASES") && (cases = [(split(c, "@")[1], parse(Float64, split(c, "@")[2])) for c in split(ENV["CASES"], ",")])
box = (zero(SVector{3,Float64}), 1.0)
for (name, tol) in cases
    K, F = problem(name, Val(3))
    pl = Logging.with_logger(Logging.NullLogger()) do
        plan_boxcode(K, F; bbox=box, tol=tol, device=CuArray, eltype=Float32)
    end
    bc = BoxCode(pl)
    m = bc.fmm.method
    ws = BoxWorkspace(bc); uh = similar(bc.density); volume_potential!(uh, bc, bc.density, ws)
    S = maximum(abs, uh)
    fv = CuArray(Float32.(bc.density))
    res = Dict{Bool,Any}()
    for c in (false, true)
        tb = @elapsed d = DeviceBoxCode(bc, CuArray; eltype=Float32, compress=c)
        u = similar(fv); volume_potential!(u, d, fv); volume_potential!(u, d, fv)
        res[c] = (d=d, u=u, tb=tb, t=Inf, err=maximum(abs, Array(u) .- uh) / S, blocks=d.blocks !== nothing)
    end
    for r in 1:3, c in (false, true)
        x = res[c]; GC.gc(); sleep(0.2)
        t = steady(() -> volume_potential!(x.u, x.d, fv))
        res[c] = merge(x, (t=min(x.t, t),))
    end
    diff = maximum(abs, Array(res[true].u) .- Array(res[false].u)) / S
    @printf("%-6s %.0e | q %2d n %2s p %d L %d N %9d | parent pairs %-5s: %8.3f ms err %.2e (build %5.1f s) | compressed: %8.3f ms err %.2e (build %5.1f s) | ratio %.2f | diff %.1e | tol·scale %.1e\n",
            name, tol, bc.order, bc.degree === nothing ? "-" : string(bc.degree), m.p, FlexibleFMM.nlevels(bc.fmm.tree),
            length(bc.density) ÷ bc.ncomp, res[false].blocks, 1e3res[false].t, res[false].err, res[false].tb,
            1e3res[true].t, res[true].err, res[true].tb, res[false].t / res[true].t, diff, tol * bc.scale / S)
    flush(stdout)
end
