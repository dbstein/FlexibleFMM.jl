# Where an application's time goes on the CPU backend that its stages, timed alone, don't show:
# the application as is; with a synchronize after each stage (timestamps); its allocations and GC.
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_app_timeline.jl [names...]
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using KernelAbstractions, Printf
using FlexibleFMM: DeviceBoxCode, _zero_gemm_outputs!, _to_coefficients!, _device_volume_densities!, _device_volume_passes!,
    _device_volume_near!, _to_values!, _device_volume_far!, _volume_stages!

function staged!(u, dbc, fv, be, ts)
    t0 = time_ns()
    _zero_gemm_outputs!(dbc); synchronize(be); ts[1] += time_ns() - t0; t0 = time_ns()
    U = dbc.co ? dbc.C : u
    dbc.co && _to_coefficients!(U, dbc, fv); synchronize(be); ts[2] += time_ns() - t0; t0 = time_ns()
    _device_volume_densities!(dbc, dbc.co ? U : fv, be); synchronize(be); ts[3] += time_ns() - t0; t0 = time_ns()
    _device_volume_passes!(dbc; sync=false); synchronize(be); ts[4] += time_ns() - t0; t0 = time_ns()
    _device_volume_far!(U, dbc, be); synchronize(be); ts[5] += time_ns() - t0; t0 = time_ns()
    _device_volume_near!(U, dbc, be); synchronize(be); ts[6] += time_ns() - t0; t0 = time_ns()
    dbc.co && _to_values!(u, dbc, U); synchronize(be); ts[7] += time_ns() - t0
    return u
end

names = isempty(ARGS) ? ["paper", "many"] : ARGS
println(config_line())
for (name, tol, bc) in stage_cases(names)
    dbc = DeviceBoxCode(bc)
    be = get_backend(dbc.F)
    fv = randn(dbc.nv, dbc.nleaves); u = similar(fv)
    for _ in 1:3; volume_potential!(u, dbc, fv); end
    # the application, each run separately: time, allocations, GC
    ta = Float64[]; al = 0; gct = 0.0
    for _ in 1:20
        s = @timed volume_potential!(u, dbc, fv)
        push!(ta, 1e3s.time); al = s.bytes; gct += s.gctime
    end
    sort!(ta)
    @printf("%-6s tol %.0e | application min %.2f med %.2f max %.2f ms | %.2f MB allocated per run, GC %.1f ms in 20 runs\n",
            name, tol, ta[1], ta[10], ta[end], al / 2^20, 1e3gct)
    # the stages back to back, a synchronize after each (best run)
    best = fill(Inf, 7); tot = Inf
    for _ in 1:20
        ts = zeros(7)
        t = @elapsed staged!(u, dbc, fv, be, ts)
        if 1e3t < tot; tot = 1e3t; best = ts ./ 1e6; end
    end
    @printf("       staged total %.2f ms: zero %.2f, to coefficients %.2f, densities %.2f, passes %.2f, far %.2f, near %.2f, to values %.2f\n",
            tot, best...)
    # the near and the passes alone, as the parts script times them
    tn = minimum(@elapsed((_device_volume_near!(dbc.co ? dbc.C : u, dbc, be); synchronize(be))) for _ in 1:20)
    tp = minimum(@elapsed(_device_volume_passes!(dbc; sync=true)) for _ in 1:20)
    @printf("       alone: near %.2f, passes %.2f ms\n", 1e3tn, 1e3tp)
    # the near right after the passes, twice
    tpn = minimum(@elapsed((_device_volume_passes!(dbc; sync=true); _device_volume_near!(dbc.co ? dbc.C : u, dbc, be); synchronize(be))) for _ in 1:20)
    @printf("       passes then near %.2f ms\n", 1e3tpn)
end
