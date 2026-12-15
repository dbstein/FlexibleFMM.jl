# The device box code on CUDA (Float32) with the near field's slots as now (a strided-batched GEMM, the scatter
# summing the slots) and concatenated (`_near_concatenated`: one GEMM), the planned cases: application time and the
# difference to the host's Float64 potentials (of max|u|). The densities are random, whose potentials cancel little:
# on the problems' own densities the concatenated GEMM rounds 10 to 15 times more (src/volume/device_boxcode.jl), so
# Float32 keeps the slots.
#   julia --project=bench/cuda bench/method_comparison/cuda_near_cat.jl
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using CUDA, KernelAbstractions
using FlexibleFMM: DeviceBoxCode
best(g; mintime=1.0) = (g(); t = Inf; k = 0; t0 = time(); while k < 5 || time() - t0 < mintime; t = min(t, @elapsed g()); k += 1; end; 1e3t)
println(CUDA.name(CUDA.device()))
for (name, tol, bc) in stage_cases(isempty(ARGS) ? ["paper", "two", "many", "flow"] : ARGS)
    Random.seed!(1)
    fv = randn(size(bc.density)...)
    uh = similar(fv); volume_potential!(uh, bc, fv)
    line = @sprintf("%-6s tol %.0e |", name, tol)
    for cat in (false, true)
        @eval FlexibleFMM._near_concatenated(::CUDABackend, ::Type{Float32}) = $cat
        dbc = DeviceBoxCode(bc, cu; eltype=Float32)
        f = cu(Float32.(fv)); u = similar(f)
        t = best(() -> volume_potential!(u, dbc, f))
        e = maximum(abs, Array(u) .- uh) / maximum(abs, uh)
        line *= @sprintf(" %s %7.3f ms (%.1e) |", cat ? "concatenated" : "slots", t, e)
        dbc = nothing; GC.gc(); CUDA.reclaim()
    end
    println(line); flush(stdout)
end
