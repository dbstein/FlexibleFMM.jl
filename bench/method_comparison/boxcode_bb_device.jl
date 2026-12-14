# The device box code with the black box against the cube method on the same trees: the trees of the planner's
# plans for a device (its order, degree and refinement), the cube at the planned p and around it, the black box
# at several p. Error against the host's cube at p = 12 on that tree (Float64), in units of tol·scale; time of an
# application, best of ≥ 5 and 0.5 s.
#   julia --project=bench/cuda -t 16 bench/method_comparison/boxcode_bb_device.jl [wisdom.toml]
# DEVICE=cuda (default) or cpu (KernelAbstractions' CPU backend, Float64); T=Float32|Float64; CASES=name:tol,…;
# REFP: the reference cube's p (default 12); BPS=lo:hi, the black box's orders (default 3:7 at tol ≥ 1e-3, else 5:9);
# CPS=lo:hi, the cube's p (default the planned p and two either side); HOST=0: no host time on the CPU backend
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf, Logging
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
const DEV = get(ENV, "DEVICE", "cuda")
DEV == "cuda" && @eval using CUDA
const TO = get(ENV, "T", DEV == "cuda" ? "Float32" : "Float64") == "Float32" ? Float32 : Float64
# (`cu` makes Float32 of Float64; Float64 needs CuArray)
mover() = DEV == "cuda" ? (TO === Float32 ? CUDA.cu : CUDA.CuArray) : identity
range_env(k) = haskey(ENV, k) ? (:)(parse.(Int, split(ENV[k], ":"))...) : nothing
isempty(ARGS) || import_boxcode_wisdom(ARGS[1])
cases = [(String(a), parse(Float64, b)) for (a, b) in split.(split(get(ENV, "CASES",
         "paper:1e-3,two:1e-3,two:1e-5,many:1e-3,many:1e-5,flow:1e-3,flow:1e-4"), ","), ":")]
function timed(f)
    f(); f()
    ts = Float64[]
    while length(ts) < 5 || sum(ts) < 0.5
        push!(ts, @elapsed f())
    end
    return minimum(ts)
end
println("device ", DEV, " ", TO, DEV == "cuda" ? " " * CUDA.name(CUDA.device()) : "", ", Julia threads ", Threads.nthreads())
for (name, tol) in cases
    K, F = PROBLEMS[name]
    pl = with_logger(NullLogger()) do
        # on the CPU backend and in Float64, the host's plan (there is no wisdom of the CPU backend, nor of CUDA in
        # Float64)
        DEV == "cpu" || TO === Float64 ? plan_boxcode(K, F; bbox=box, tol=tol) :
            plan_boxcode(K, F; bbox=box, tol=tol, device=mover(), eltype=TO)
    end
    mk(m) = BoxCode(m, F; bbox=box, tol=tol, order=pl.order, degree=pl.degree, refine_tol=pl.refine_tol,
                    min_level=pl.min_level, max_level=pl.max_level)
    ref = mk(CubeKernelIndependent{3}(K; p=parse(Int, get(ENV, "REFP", "12"))))
    uref = volume_potential!(similar(ref.density), ref)
    S = ref.scale
    @printf("%s tol %.0e: planned q %d n %s p %d, %d leaves, %d values\n", name, tol, pl.order, string(pl.degree), pl.p,
            length(ref.leaves), length(ref.density))
    cps = something(range_env("CPS"), [p for p in (pl.p - 2, pl.p, pl.p + 2) if 4 <= p <= 12])
    bps = something(range_env("BPS"), tol >= 1e-3 ? (3:7) : (5:9))
    for m in [[CubeKernelIndependent{3}(K; p=p) for p in cps]; [BlackBox(K; p=p) for p in bps]]
        GC.gc()
        tb = @elapsed bc = mk(m)
        length(bc.leaves) == length(ref.leaves) || error("tree differs")
        td = @elapsed dbc = DeviceBoxCode(bc, mover(); eltype=TO)
        fv = mover()(Matrix{TO}(bc.density))
        u = similar(fv)
        t = timed(() -> volume_potential!(u, dbc, fv))
        err = maximum(abs, Float64.(Array(u)) .- uref) / (tol * S)
        # on the CPU backend, the host's application of the same box code too (HOST=0: not)
        th = DEV == "cpu" && get(ENV, "HOST", "1") == "1" ?
             timed(() -> volume_potential!(similar(bc.density), bc)) : NaN
        @printf("  %-12s p %2d  build %6.2f + device %6.2f s  run %9.3f ms  off %8.3f tol·scale%s\n",
                m isa BlackBox ? "black box" : "cube", m isa BlackBox ? FlexibleFMM.order(m) : m.p, tb, td, 1e3t, err,
                isnan(th) ? "" : @sprintf("  host %9.3f ms", 1e3th))
        flush(stdout)
        dbc = nothing; u = nothing; fv = nothing
    end
end
