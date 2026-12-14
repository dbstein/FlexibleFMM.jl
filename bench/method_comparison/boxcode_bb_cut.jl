# Best against best in the device box code: the cube by parent pairs (the default) and compressed at a cutoff of
# c·tol, the black box at p and p + 1 compressed at c·tol (and at its default). Error against the host's cube at
# p = 12 on the planner's tree, in units of tol·scale; time of an application, best of ≥ 5 and 0.5 s.
#   julia --project=bench/cuda -t 16 bench/method_comparison/boxcode_bb_cut.jl cuda_f32_wisdom.toml
# CASES=name:tol:cube p:black box p,…; T=Float32|Float64
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf, Logging, CUDA
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
const TO = get(ENV, "T", "Float32") == "Float32" ? Float32 : Float64
isempty(ARGS) || import_boxcode_wisdom(ARGS[1])
cases = [(String(s[1]), parse(Float64, s[2]), parse(Int, s[3]), parse(Int, s[4])) for s in split.(split(get(ENV, "CASES",
         "paper:1e-3:4:4,two:1e-3:4:4,two:1e-5:6:7,many:1e-3:4:4,many:1e-5:6:7,flow:1e-3:4:5,flow:1e-4:6:6"), ","), ":")]
function timed(f)
    f(); f()
    ts = Float64[]
    while length(ts) < 5 || sum(ts) < 0.5
        push!(ts, @elapsed f())
    end
    return minimum(ts)
end
println("CUDA ", TO, " ", CUDA.name(CUDA.device()))
for (name, tol, pc, pb) in cases
    K, F = PROBLEMS[name]
    pl = with_logger(NullLogger()) do
        plan_boxcode(K, F; bbox=box, tol=tol, device=CUDA.cu, eltype=TO)
    end
    mk(m) = BoxCode(m, F; bbox=box, tol=tol, order=pl.order, degree=pl.degree, refine_tol=pl.refine_tol,
                    min_level=pl.min_level, max_level=pl.max_level)
    ref = mk(CubeKernelIndependent{3}(K; p=12))
    uref = volume_potential!(similar(ref.density), ref)
    S = ref.scale
    @printf("%s tol %.0e: q %d n %s, %d leaves (planned p %d)\n", name, tol, pl.order, string(pl.degree), length(ref.leaves), pl.p)
    function run(label, bc; kw...)
        GC.gc()
        d = DeviceBoxCode(bc, CUDA.cu; eltype=TO, kw...)
        fv = CUDA.cu(Matrix{TO}(bc.density)); u = similar(fv)
        t = timed(() -> volume_potential!(u, d, fv))
        err = maximum(abs, Float64.(Array(u)) .- uref) / (tol * S)
        @printf("  %-34s run %9.3f ms  off %7.3f tol·scale\n", label, 1e3t, err)
        flush(stdout)
    end
    bc = mk(CubeKernelIndependent{3}(K; p=pc))
    run("cube p $pc, parent pairs", bc)
    for c in (0.1, 0.3, 1.0)
        run("cube p $pc, compressed at $(c)·tol", bc; compress=true, cut=c * tol)
    end
    for p in (pb, pb + 1), c in (nothing, 0.1, 0.3, 1.0)
        bb = mk(BlackBox(K; p=p, tol=c === nothing ? nothing : c * tol))
        e = bb.fmm.ops[3].extra
        run(string("black box p $p, ", c === nothing ? "default" : "$(c)·tol", " (rank ", size(e.comp.U, 2), ")"), bb)
    end
end
