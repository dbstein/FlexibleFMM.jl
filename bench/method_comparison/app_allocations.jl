# An application's time, allocations and garbage collections, in one process: the box code's plans of
# logs/boxcode_stages_plans.txt (paper 1e-3, two, many and flow at 1e-5), host and KernelAbstractions' CPU backend, 20
# applications each, and the particle FMM (10^6 uniform points, ppl 800, up + down + self; Laplace with the black box
# of order 6, Stokes of order 4), 10 each. For comparing versions of @_threads (docs/notes/mac_handoff.md):
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/app_allocations.jl
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using KernelAbstractions
using FlexibleFMM: DeviceBoxCode, FMM, FMMState, upward_pass!, downward_pass!, evaluate_at_sources, expansion_eltype
println(config_line())
println("tree ", pkgdir(FlexibleFMM), ", schedule ", FlexibleFMM._thread_schedule())

function measure(label, g; k=20)
    g(); g(); GC.gc()
    ts = Vector{Float64}(undef, k)
    g0 = Base.gc_num()
    for i in 1:k
        t = time_ns(); g(); ts[i] = (time_ns() - t) / 1e6
    end
    d = Base.GC_Diff(Base.gc_num(), g0)
    sort!(ts)
    @printf("%-28s median %9.2f ms (min %9.2f, max %9.2f) | %10.1f KB an application | %3d GCs in %d, %7.2f ms GC in all\n",
            label, ts[(k + 1) ÷ 2], ts[1], ts[end], d.allocd / k / 1024, d.pause, k, d.total_time / 1e6)
    flush(stdout)
end

for (name, tol, bc) in stage_cases(["paper", "two", "many", "flow"])
    dbc = DeviceBoxCode(bc)
    fv = randn(MersenneTwister(1), dbc.nv, dbc.nleaves); u = similar(fv); uh = similar(fv)
    ws = BoxWorkspace(bc)
    measure("host $name $tol", () -> volume_potential!(uh, bc, fv, ws))
    measure("KA   $name $tol", () -> volume_potential!(u, dbc, fv))
end

for (kname, mname) in (("laplace", "bb:6"), ("stokes", "bb:4"))
    _, K = parse_kernel(kname, Val(3), Float64)
    _, m = parse_method(mname, K, Val(3))
    rng = MersenneTwister(2)
    pts = uniform(rng, 1_000_000, Val(3)); τ = density(rng, kernel_kind(kname), K, length(pts), Val(3))
    f = FMM(m, pts; ppl=800, bbox=(zero(SVector{3,Float64}), 1.0))
    st = FMMState(f, expansion_eltype(m, Float64, eltype(τ)), Float64, eltype(τ))
    st.sources[1] .= pts[f.tree.perm]; st.τ[1] .= τ[f.tree.perm]
    measure("particle $kname $mname", () -> (upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false); evaluate_at_sources(f, st)); k=10)
end
