# Applications of the device box code on the CPU backend for the planned cases: best time, the allocations and GC
# time of one, with the products as the session has them (FLEXIBLEFMM_PRODUCTS: threads, blas, or unset).
# CHUNK: the box code's `chunk` (pairs of a translations' GEMM: chunk/8 parent pairs), else its default; NEAR: its
# `near_chunk` (leaves of a near-field GEMM), else its default.
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_cpu_app.jl [names...]
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using KernelAbstractions
using FlexibleFMM: DeviceBoxCode
best(g; mintime=1.0) = (g(); t = Inf; k = 0; t0 = time(); while k < 5 || time() - t0 < mintime; t = min(t, @elapsed g()); k += 1; end; 1e3t)
println(config_line(), "; FLEXIBLEFMM_PRODUCTS=", get(ENV, "FLEXIBLEFMM_PRODUCTS", ""), "; CHUNK=", get(ENV, "CHUNK", ""),
        "; NEAR=", get(ENV, "NEAR", ""))
for (name, tol, bc) in stage_cases(isempty(ARGS) ? ["paper", "two", "many", "flow"] : ARGS)
    kw = (; (!isempty(get(ENV, "CHUNK", "")) ? (; chunk=parse(Int, ENV["CHUNK"])) : (;))...,
          (!isempty(get(ENV, "NEAR", "")) ? (; near_chunk=parse(Int, ENV["NEAR"])) : (;))...)
    dbc = DeviceBoxCode(bc; kw...)
    fv = randn(dbc.nv, dbc.nleaves); u = similar(fv)
    t = best(() -> volume_potential!(u, dbc, fv))
    s = @timed volume_potential!(u, dbc, fv)
    @printf("%-6s tol %.0e | near chunk %5d | application %8.2f ms | one: %8.2f ms, %7.2f MB allocated, GC %6.2f ms\n", name, tol, dbc.near_chunk, t, 1e3s.time,
            s.bytes / 1e6, 1e3s.gctime)
    flush(stdout)
end
