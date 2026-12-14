# The device box code's stages, the cube against the black box at the p of the same error (`boxcode_bb_device.jl`):
# each stage run as an application is (a CUDA graph's replay), best of ≥ 3 and 0.2 s.
#   julia --project=bench/cuda -t 16 bench/method_comparison/boxcode_bb_device_stages.jl cuda_f32_wisdom.toml
# CASES=name:tol:cube p:black box p,…; T=Float32|Float64
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf, Logging, CUDA, KernelAbstractions
using FlexibleFMM: _run_application!, _best_time, _device_volume_s2m!, _device_volume_near!, _device_volume_passes!,
                   _device_volume_densities!, _device_volume_far!, _device_passes!, _gemm!, _zero_gemm_outputs!
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
const TO = get(ENV, "T", "Float32") == "Float32" ? Float32 : Float64
isempty(ARGS) || import_boxcode_wisdom(ARGS[1])
cases = [(String(s[1]), parse(Float64, s[2]), parse(Int, s[3]), parse(Int, s[4])) for s in split.(split(get(ENV, "CASES",
         "paper:1e-3:4:4,two:1e-3:4:4,two:1e-5:6:7,many:1e-3:4:4,many:1e-5:6:7,flow:1e-3:4:5"), ","), ":")]
println("CUDA ", TO, " ", CUDA.name(CUDA.device()))
for (name, tol, pc, pb) in cases
    K, F = PROBLEMS[name]
    pl = with_logger(NullLogger()) do
        plan_boxcode(K, F; bbox=box, tol=tol, device=CUDA.cu, eltype=TO)
    end
    @printf("%s tol %.0e: q %d n %s\n", name, tol, pl.order, string(pl.degree))
    for m in (CubeKernelIndependent{3}(K; p=pc), BlackBox(K; p=pb))
        bc = BoxCode(m, F; bbox=box, tol=tol, order=pl.order, degree=pl.degree, refine_tol=pl.refine_tol,
                     min_level=pl.min_level, max_level=pl.max_level)
        d = DeviceBoxCode(bc, CUDA.cu; eltype=TO)
        fv = CUDA.cu(Matrix{TO}(bc.density))
        be = get_backend(d.F)
        sync() = KernelAbstractions.synchronize(be)
        stage(f) = (runs = Dict{Any,Any}(); () -> _run_application!(f, be, runs, ()))
        u = similar(fv)
        plan = d.plan
        t(f) = 1e3 * _best_time(stage(f), sync, 0.2)
        tall = 1e3 * _best_time(() -> volume_potential!(u, d, fv), sync, 0.2)
        tnear = t(() -> _device_volume_near!(d.co ? d.C : u, d, be))
        tpass = t(() -> _device_volume_passes!(d; sync=false))
        ts2m = t(() -> for l in 3:plan.nlevels
                           isempty(plan.s2m_nodes[l]) || _device_volume_s2m!(d, l, be)
                       end)
        tl2t = t(() -> for l in 3:plan.nlevels
                           isempty(plan.leaf_nodes[l]) || _gemm!(d.Uf[l], d.L2T[l], plan.pLq[l])
                       end)
        # the passes without their translations
        tnom = t(() -> _device_passes!(plan, (l, b) -> _device_volume_s2m!(d, l, b), (l, b) -> _gemm!(d.Uf[l], d.L2T[l], plan.pLq[l]);
                                       sync=false, m2l! = b -> nothing))
        @printf("  %-10s p %d | all %8.3f  near %8.3f  passes %8.3f = S2M %7.3f + L2T %7.3f + M2L %8.3f + rest %7.3f ms | %s\n",
                m isa BlackBox ? "black box" : "cube", pc * !(m isa BlackBox) + pb * (m isa BlackBox), tall, tnear, tpass,
                ts2m, tl2t, tpass - tnom, tnom - ts2m - tl2t, plan.merged ? "merged" : "per level")
        flush(stdout)
    end
end
