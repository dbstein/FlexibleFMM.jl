# The device box code on KernelAbstractions' CPU backend with the host's near field in place of its own
# (`DeviceBoxCode(…; host_near=true)`): the host's threaded, cache-blocked arrangement (`_near_threads!`: each thread
# its own target leaves, class by class in blocks of 32 to 256 columns, gather, product on one BLAS thread and add in
# its own buffers) on the device box code's densities by node. The question for GhostFMM: how much of the CPU gap a
# CPU-specific near field closes, with the rest of the application (the passes, the far field) through
# KernelAbstractions.
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_near_host.jl [names...]
# Per case: an application, host (`volume_potential!` of the BoxCode); KA (the device box code, its own near
# field: on the CPU backend by threads, `NearByThreads`); KA kernels (the GPUs' near field, `near_kernels=true`); KA +
# host near (`host_near=true`); the near field alone each way; and the largest difference of the device
# applications from KA's, and of KA's from the host's, over max|u|. Best of ≥ 3 runs and 0.5 s.
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using KernelAbstractions
using FlexibleFMM: DeviceBoxCode, _device_volume_near!

function best(g; mintime=0.5)
    g(); t, k, t0 = Inf, 0, time()
    while k < 3 || time() - t0 < mintime
        t = min(t, @elapsed g()); k += 1
    end
    return 1e3t
end

names = isempty(ARGS) ? ["paper", "two", "many", "flow"] : ARGS
println(config_line())
for (name, tol, bc) in stage_cases(names)
    dbc = DeviceBoxCode(bc)
    dbk = DeviceBoxCode(bc; near_kernels=true)
    dbh = DeviceBoxCode(bc; host_near=true)
    be = get_backend(dbc.F)
    fv = randn(dbc.nv, dbc.nleaves); u = similar(fv); u2 = similar(fv); uk = similar(fv); uh = similar(fv)
    ws = BoxWorkspace(bc)
    t = Dict{String,Float64}()
    t["host"] = best(() -> volume_potential!(uh, bc, fv, ws))
    t["ka"] = best(() -> volume_potential!(u, dbc, fv))
    t["ka near"] = best(() -> (_device_volume_near!(dbc.co ? dbc.C : u, dbc, be); synchronize(be)))
    t["kak"] = best(() -> volume_potential!(uk, dbk, fv))
    t["k near"] = best(() -> (_device_volume_near!(dbk.co ? dbk.C : uk, dbk, be); synchronize(be)))
    t["ka+h"] = best(() -> volume_potential!(u2, dbh, fv))
    t["h near"] = best(() -> (_device_volume_near!(dbh.co ? dbh.C : u2, dbh, be); synchronize(be)))
    volume_potential!(u, dbc, fv); volume_potential!(uk, dbk, fv); volume_potential!(u2, dbh, fv); volume_potential!(uh, bc, fv, ws)
    S = maximum(abs, uh)
    @printf("%-6s tol %.0e | leaves %6d nq %4d | host %8.2f | KA %8.2f (near %7.2f) | KA kernels %8.2f (near %7.2f) | KA + host near %8.2f (near %7.2f) ms | KA/host %.2f, kernels %.2f, + host near %.2f | diff %.1e %.1e, vs host %.1e\n",
            name, tol, dbc.nleaves, dbc.nq, t["host"], t["ka"], t["ka near"], t["kak"], t["k near"], t["ka+h"], t["h near"],
            t["ka"] / t["host"], t["kak"] / t["host"], t["ka+h"] / t["host"], maximum(abs, uk .- u) / S, maximum(abs, u2 .- u) / S,
            maximum(abs, u .- uh) / S)
    flush(stdout)
end
