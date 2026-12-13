# The box code's S2M products ("many", KernelAbstractions' CPU backend) level by level: split over Julia threads
# (`_gemm!`) and by BLAS's threads (`mul!`), medians of 21, alone and after the level's gather.
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_cpu_s2m.jl
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using KernelAbstractions
using FlexibleFMM: DeviceBoxCode, _gemm!, _split_gemm_ok, _split_gemm_blocks, _thread_schedule
med(f; n=21) = (f(); 1e3 * sort([@elapsed(f()) for _ in 1:n])[cld(n, 2)])
println(config_line(), "; schedule ", _thread_schedule())
for (name, tol, bc) in stage_cases(["many"])
    dbc = DeviceBoxCode(bc)
    plan = dbc.plan
    for l in 3:plan.nlevels
        n = size(dbc.Fs[l], 2)
        n == 0 && continue
        C, A, B = plan.Mup[l], dbc.S2M[l], dbc.Fs[l]
        f = 2.0 * size(A, 1) * size(A, 2) * n / 1e9
        ok = _split_gemm_ok(C, A)
        @printf("level %2d: %4d × %4d × %6d (%.3f GFlop) %s split %s: _gemm! %.3f ms, mul! %.3f ms\n", l, size(A, 1), size(A, 2), n, f,
                typeof(C), ok ? string(_split_gemm_blocks(size(A, 1), size(A, 2), n, sizeof(A), Threads.nthreads())) : "no",
                med(() -> _gemm!(C, A, B)), med(() -> mul!(C, A, B)))
    end
end
