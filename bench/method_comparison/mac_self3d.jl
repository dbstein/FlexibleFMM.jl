# The host's 3D self evaluation (evaluate_at_sources: L2P + near field), best of 5, with the package as loaded:
# Yukawa and Helmholtz (k = 10) black boxes p6, 10⁶ points, uniform and clustered, 200 and 800 points per leaf, and
# Σ|u|² of the output, to compare two trees' outputs (logs/mac_math_m3max.log: `exp` and `sincos` called and inlined)
# julia --project=. -t 12 bench/method_comparison/mac_self3d.jl
using FlexibleFMM, StaticArrays, Random, Printf
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype, nlevels
include(joinpath(pkgdir(FlexibleFMM), "bench", "common.jl"))
println("FlexibleFMM at ", basename(pkgdir(FlexibleFMM)), ", ", Threads.nthreads(), " threads")
for dname in ("uniform", "clustered"), kn in ("yukawa:10", "helmholtz:10"), ppl in (200, 800)
    rng = MersenneTwister(1)
    pts = GENERATORS[dname](rng, 1_000_000, Val(3))
    _, K = parse_kernel(kn, Val(3), Float64)
    mname, m = parse_method("bb:6", K, Val(3))
    τ = density(rng, kernel_kind(kn), K, 1_000_000, Val(3))
    f = FMM(m, pts; ppl=ppl, bbox=(zero(SVector{3,Float64}), 1.0))
    st = FMMState(f, expansion_eltype(m, Float64, eltype(τ)), Float64, eltype(τ))
    st.sources[1] .= pts[f.tree.perm]; st.τ[1] .= τ[f.tree.perm]
    upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false)
    u = evaluate_at_sources(f, st)
    t = minimum(_ -> @elapsed(evaluate_at_sources(f, st)), 1:5)
    @printf("%-9s %-12s %-4s ppl %4d %2d lev | %8.1f ms | Σ|u|² %.15e\n", dname, kn, mname, ppl, nlevels(f), 1e3t, sum(abs2, u))
    flush(stdout)
end
