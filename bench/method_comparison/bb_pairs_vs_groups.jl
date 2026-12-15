# The black box's device box code: its translations by pairs of parents (`DeviceBoxCode(…; pairs=true)`, the
# default) against the sibling groups and lists (`pairs=false`), on the planner's black box plans; an application,
# the passes and the translations (each run as an application, a CUDA graph's replay, best of ≥ 3 and 0.2 s), and
# the error off the nodes against the host's box code in Float64 (the same plan), over max|u|.
#   julia --project=bench/cuda -t 16 bench/method_comparison/bb_pairs_vs_groups.jl cuda_f32_wisdom.toml
# CASES=name:tol,… (the CUDA Float32 planner's black box plans) or name:tol:p,… (the host planner's cube tree, the
# black box at p with its cutoff from tol: tolerances below Float32's, as on an H100 in Float64); T=Float32|Float64
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf, Logging, CUDA, KernelAbstractions
using FlexibleFMM: _run_application!, _best_time, _device_volume_passes!, _block_m2l!, _m2l_finish!
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
const TO = get(ENV, "T", "Float32") == "Float32" ? Float32 : Float64
isempty(ARGS) || import_boxcode_wisdom(ARGS[1])
cases = [(String(s[1]), parse(Float64, s[2]), length(s) > 2 ? parse(Int, s[3]) : 0) for s in split.(split(get(ENV, "CASES",
         "paper:1e-4,two:1e-3,two:1e-5,many:1e-3,many:1e-4,many:1e-5,flow:1e-3,flow:1e-4,flowmany:1e-3,flowmany:1e-4"), ","), ":")]
println("CUDA ", TO, " ", CUDA.name(CUDA.device()))
for (name, tol, pb) in cases
    K, F = PROBLEMS[name]
    if pb == 0
        pl = with_logger(NullLogger()) do
            plan_boxcode(K, F; bbox=box, tol=tol, device=CUDA.cu, eltype=Float32, methods=[:bb])
        end
        bc = BoxCode(pl)
    else
        pl = with_logger(NullLogger()) do
            plan_boxcode(K, F; bbox=box, tol=tol, methods=[:cube])
        end
        bc = BoxCode(BlackBox(K; p=pb), F; bbox=box, tol=tol, order=pl.order, degree=pl.degree, refine_tol=pl.refine_tol,
                     min_level=pl.min_level, max_level=pl.max_level)
    end
    ref = volume_potential(bc)
    um = maximum(abs, ref)
    fv = CuArray(Matrix{TO}(bc.density))
    @printf("%-8s %.0e: q %d n %s bb%d cut %.1e | leaves %d\n", name, tol, pl.order, string(pl.degree), pb == 0 ? pl.p : pb,
            bc.fmm.method.floor, length(bc.leaves))
    for pairs in (true, false)
        d = DeviceBoxCode(bc, CuArray; eltype=TO, pairs=pairs)
        be = get_backend(d.F)
        sync() = KernelAbstractions.synchronize(be)
        stage(f) = (runs = Dict{Any,Any}(); () -> _run_application!(f, be, runs, ()))
        t(f) = 1e3 * _best_time(stage(f), sync, 0.2)
        u = similar(fv)
        b = d.plan.blocks
        tall = 1e3 * _best_time(() -> volume_potential!(u, d, fv), sync, 0.2)
        tpass = t(() -> _device_volume_passes!(d; sync=false))
        tm2l = t(() -> (_block_m2l!(b, d.plan, be, 3); _m2l_finish!(b, d.plan, be, 3, true)))
        volume_potential!(u, d, fv)
        e = maximum(abs, Array(u) .- ref) / um
        what = pairs ? (b.pairs[3] === nothing ? "pairs: none" : @sprintf("pairs %d", b.pairs[3].np)) :
               @sprintf("groups %d, list pairs %d", length(b.groups[3]), b.lists[3] === nothing ? 0 : b.lists[3].np)
        @printf("   %-6s all %8.3f  passes %8.3f  translations %8.3f ms | error %.2e | %s\n", pairs ? "pairs" : "groups",
                tall, tpass, tm2l, e, what)
        flush(stdout)
    end
end
