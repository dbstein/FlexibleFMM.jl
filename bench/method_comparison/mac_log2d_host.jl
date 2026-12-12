# The 2D kernels' logarithm on the host. Variants of `Laplace2D` and `Stokeslet2D`, redefined in one process:
#   written     `log(r²)`, a call: Base does not inline `log(::Float64)` into the near field's loops (src/kernels.jl
#               did this until the logarithm was inlined there)
#   inline      `@inline(log(r²))`, inlined at the call site: generic (Float32, Dual), the same arithmetic per term
#   jlog        `Base.Math._log(r², Val(:ℯ), :log)`, the body of `log(::Float64)` called directly (Float64 only)
#   inline_one  `inline`, with Laplace2D's targets one at a time (`_four_at_once` false)
# The three variants run in rounds (written, inline, inline_one, three times), so that a drift in the machine's speed
# reaches them alike; each variant's time is its best over the rounds, each round's time printed beside it.
# Per variant: whether the near-field loops still call `log` (LLVM of `_direct_range4` for Laplace2D, `_direct_range`
# for both); best of 5 of evaluate_at_sources (L2P + near field) on 10⁶ points, black box (Laplace p12, Stokes p10);
# the output's largest difference from the first run, relative to its largest value.
# ARGS: dist=uniform,clustered ppl=200,800 variants=written,inline,inline_one rounds=3 (jlog is a fourth variant)
# variants=none times the package as loaded, without redefining anything: run it in two checkouts, alternating, to
# compare a change to the source.
# julia --project=. -t 12 bench/method_comparison/mac_log2d_host.jl; log: logs/mac_log2d_host_m3max.log
using FlexibleFMM, StaticArrays, LinearAlgebra, Random, Printf, InteractiveUtils
const F = FlexibleFMM
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype, nlevels
include(joinpath(pkgdir(FlexibleFMM), "bench", "common.jl"))
kv = Dict(String(split(a, "=")[1]) => String(split(a, "=")[2]) for a in ARGS)
dists = split(get(kv, "dist", "uniform,clustered"), ","); ppls = parse.(Int, split(get(kv, "ppl", "200,800"), ","))
N = 1_000_000
println(Threads.nthreads(), " threads, Julia ", VERSION)

function define!(v)
    lg = v === :jlog ? :(Base.Math._log(r2, Val(:ℯ), :log)) : v in (:inline, :inline_one) ? :(@inline(log(r2))) : :(log(r2))
    @eval @inline (K::F.Laplace2D)(s::SVector{2}, t::SVector{2}) = (r2 = F._sqnorm(t - s); K.c * $lg)
    @eval @inline function (K::F.Stokeslet2D)(s::SVector{2}, t::SVector{2})
        d = t - s
        r2 = F._sqnorm(d)
        a = -K.c * $lg / 2
        b = K.c / r2
        return SMatrix{2,2}(a + b * d[1] * d[1], b * d[2] * d[1], b * d[1] * d[2], a + b * d[2] * d[2])
    end
    four = v !== :inline_one
    @eval @inline F._four_at_once(K::F.Laplace2D, xs, τ, x, out) =
        $four && F.masks_self(K) && Base.promote_op(F.target_field, typeof(K), eltype(xs), typeof(x), eltype(τ), typeof(out)) <: Real
    return nothing
end

calls_log(l) = occursin(r"call [^\n]*@(j_|julia_)log_", l)
function llvm_report(KL, KS)
    xs = [SVector(rand(), rand()) for _ in 1:64]; ts = randn(64); fs = [SVector(randn(), randn()) for _ in 1:64]
    x = xs[1]
    p4(K, xs, ts, x) = F._direct_range4(K, xs, ts, (x, x, x, x), 1:length(xs), (0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0), Potential())
    p1(K, xs, ts, x, a) = F._direct_range(K, xs, ts, x, 1:length(xs), 0, a, Potential())
    l4 = sprint(io -> code_llvm(io, p4, Tuple{typeof(KL),typeof(xs),typeof(ts),typeof(x)}; debuginfo=:none))
    l1 = sprint(io -> code_llvm(io, p1, Tuple{typeof(KL),typeof(xs),typeof(ts),typeof(x),Float64}; debuginfo=:none))
    ls = sprint(io -> code_llvm(io, p1, Tuple{typeof(KS),typeof(xs),typeof(fs),typeof(x),SVector{2,Float64}}; debuginfo=:none))
    four = F._four_at_once(KL, xs, ts, x, Potential())
    return @sprintf("four at once %s | log called in loops: Laplace 4 targets %s, 1 target %s, Stokes %s", four, calls_log(l4), calls_log(l1), calls_log(ls))
end

best5(f, st) = (evaluate_at_sources(f, st); minimum(_ -> @elapsed(evaluate_at_sources(f, st)), 1:5))

cases = []
for dname in dists, (kn, ms) in (("laplace", "bb:12"), ("stokes", "bb:10")), ppl in ppls
    rng = MersenneTwister(1)
    pts = GENERATORS[dname](rng, N, Val(2))
    _, K = parse_kernel(kn, Val(2), Float64)
    mname, m = parse_method(ms, K, Val(2))
    τ = density(rng, kernel_kind(kn), K, N, Val(2))
    f = FMM(m, pts; ppl=ppl, bbox=(zero(SVector{2,Float64}), 1.0))
    st = FMMState(f, expansion_eltype(m, Float64, eltype(τ)), Float64, eltype(τ))
    st.sources[1] .= pts[f.tree.perm]; st.τ[1] .= τ[f.tree.perm]
    upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false)
    push!(cases, (name=@sprintf("%-9s %-7s %-5s ppl %4d %2d lev", dname, kn, mname, ppl, nlevels(f)), f=f, st=st, ref=Ref{Any}(nothing)))
end
times = Dict{Tuple{Int,Int},Float64}()
names = (:written, :inline, :jlog, :inline_one)
order = get(kv, "variants", "written,inline,inline_one")
if order == "none"
    println("FlexibleFMM at ", pkgdir(FlexibleFMM))
    for c in cases
        @printf("%s | %8.1f ms\n", c.name, 1e3best5(c.f, c.st))
    end
    exit()
end
variants = repeat(Symbol.(split(order, ",")), parse(Int, get(kv, "rounds", "3")))
for (r, v) in enumerate(variants)
    define!(v)
    println("== round ", cld(r, length(unique(variants))), ", ", v, ": ", Base.invokelatest(llvm_report, Laplace2D(Float64), Stokeslet2D(Float64)))
    for (ic, c) in enumerate(cases)
        t = Base.invokelatest(best5, c.f, c.st)
        u = Base.invokelatest(evaluate_at_sources, c.f, c.st)
        c.ref[] === nothing && (c.ref[] = u)
        δ = maximum(norm, u .- c.ref[]) / maximum(norm, c.ref[])
        times[(findfirst(==(v), names), ic)] = min(get(times, (findfirst(==(v), names), ic), Inf), t)
        @printf("   %s | %8.1f ms | vs first %.0e\n", c.name, 1e3t, δ)
        flush(stdout)
    end
end
println("== best over the rounds (ms), and the ratios")
for (ic, c) in enumerate(cases)
    tw, ti = times[(1, ic)], times[(2, ic)]
    to = get(times, (4, ic), NaN)
    @printf("   %s | written %8.1f inline %8.1f inline_one %8.1f | written/inline %4.2f | inline_one/inline %4.2f\n",
            c.name, 1e3tw, 1e3ti, 1e3to, tw / ti, to / ti)
end
