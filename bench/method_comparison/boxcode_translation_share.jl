# The share of the device box code's translations by parent pairs in an application, on bench/volume/bench.jl's
# planned cases in Float32 on CUDA (the calibration's stage times and `_block_m2l!` alone; `docs/boxcode.md`).
# Run from the package root: julia --project=bench/cuda -t 16 bench/method_comparison/boxcode_translation_share.jl
# Log: logs/boxcode_translations_a6000.log, its last section.
using FlexibleFMM, StaticArrays, Random, Printf, LinearAlgebra, CUDA, KernelAbstractions
import Logging
const BENCH = joinpath(@__DIR__, "..", "volume", "bench.jl")
let L = readlines(BENCH)
    include_string(Main, join(L[findfirst(startswith("struct Gaussians"), L):findfirst(startswith("# ---- the error"), L)-1], "\n"))
end
import_boxcode_wisdom(get(ENV, "WISDOM", "cuda_f32_wisdom.toml"))
box = (zero(SVector{3,Float64}), 1.0)
for (name, tol) in [("paper", 1e-3), ("two", 1e-3), ("two", 1e-5), ("many", 1e-3), ("many", 1e-5), ("flow", 1e-3), ("flow", 1e-4)]
    K, F = problem(name, Val(3))
    pl = Logging.with_logger(Logging.NullLogger()) do
        plan_boxcode(K, F; bbox=box, tol=tol, device=CuArray, eltype=Float32)
    end
    bc = BoxCode(pl)
    d = DeviceBoxCode(bc, CuArray; eltype=Float32)
    fv = CuArray(Float32.(bc.density)); u = similar(fv)
    volume_potential!(u, d, fv)
    t = FlexibleFMM._device_stage_times(d, fv, 0.5; passes=true)
    be = get_backend(fv)
    tm = FlexibleFMM._best_time(() -> FlexibleFMM._block_m2l!(d.blocks, d.plan, be), () -> KernelAbstractions.synchronize(be), 0.5)
    @printf("%-6s %.0e p %d | all %7.3f ms | near %7.3f | passes %7.3f | translations %7.3f ms = %4.1f%% of all\n",
            name, tol, bc.fmm.method.p, 1e3t["all"], 1e3t["near"], 1e3t["passes"], 1e3tm, 100tm / t["all"])
    flush(stdout)
end
