# The particle FMM on CUDA (3D, the device tree): the matvec, its parts, the error against Float64 direct sums
# at every 997th point, a profile by kernel.
#   julia --project=bench/cuda bench/method_comparison/matvec_profile.jl [kernel=laplace] [method=bb:6]
#         [dist=uniform] [N=1000000] [ppl=800] [precision=float32] [fast=true] [compress=true] [cut=0]
#         [profile=true] [top=14]
using CUDA, Printf
include(joinpath(@__DIR__, "..", "common.jl"))
using FlexibleFMM: _sorted_inputs, device_build_expansions!, evaluate_at_sources!, _evaluate_leaves!, _eval_items
kv = parse_kv(ARGS)
dists = String.(split(get(kv, "dist", "uniform"), ","))
methods = String.(split(get(kv, "method", "bb:6"), ","))
N = parse(Int, get(kv, "N", "1000000")); ppl = parse(Int, get(kv, "ppl", "800")); reps = 10
kern = get(kv, "kernel", "laplace")
T = get(kv, "precision", "float32") == "float64" ? Float64 : Float32
fastk = get(kv, "fast", "true") == "true"
best(f) = (f(); CUDA.synchronize(); minimum(@elapsed((f(); CUDA.synchronize())) for _ in 1:reps))
for dname in dists, mspec in methods
    rng = MersenneTwister(1)                # the same points and densities for every method
    pts = SVector{3,T}.(GENERATORS[dname](rng, N, Val(3)))
    _, K = parse_kernel(kern, Val(3), T); fastk && (K = fastmath(K))
    _, K64 = parse_kernel(kern, Val(3), Float64)
    mname, m = parse_method(mspec, K, Val(3))
    τ = map(x -> T.(x), density(rng, kernel_kind(kern), K64, N, Val(3)))
    box = (zero(eltype(pts)), one(T))
    nw = min(N, max(4000, 100 * ppl))
    fw = FMM(m, pts[1:nw]; ppl=ppl, bbox=box); cache = fw.cache
    cmp = get(kv, "compress", "true") == "true"
    pw = DevicePlan(m, CuArray(pts[1:nw]); ppl=ppl, bbox=box, cache=cache, compress=cmp, tol=parse(Float64, get(kv, "cut", "0")))
    outw = CuArray(Vector{eltype(direct(K, pts[1:2], τ[1:2], pts[1:1]))}(undef, nw))
    device_matvec!(outw, pw, (sources=CuArray(pts[1:nw]), τ=CuArray(τ[1:nw])))
    ds = (sources=CuArray(pts), τ=CuArray(τ))
    out = CuArray(Vector{eltype(outw)}(undef, N))
    DevicePlan(m, ds.sources; ppl=ppl, bbox=box, cache=cache, compress=cmp, tol=parse(Float64, get(kv, "cut", "0"))); GC.gc()
    tp = @elapsed (plan = DevicePlan(m, ds.sources; ppl=ppl, bbox=box, cache=cache, compress=cmp, tol=parse(Float64, get(kv, "cut", "0"))))
    tmv = best(() -> device_matvec!(out, plan, ds))
    dss = _sorted_inputs(plan, ds)
    tup = best(() -> device_build_expansions!(plan, dss; sorted=true))
    dsl = (locals=plan.locals, sources=dss.sources, τ=dss.τ)
    tev = best(() -> _evaluate_leaves!(out, plan.dev, _eval_items(plan, 1), dsl, 1))
    device_matvec!(out, plan, ds)
    u = Array(out); idx = 1:997:N
    P64 = [SVector{3,Float64}(p) for p in pts]; τ64 = [Float64.(t) for t in τ]
    ref = [sum(target_field(K64, P64[j], P64[i], τ64[j], Potential()) for j in 1:N if j != i) for i in idx]
    err = maximum(norm.(map(x -> Float64.(x), u[idx]) .- ref)) / maximum(norm.(ref))
    @printf("%-9s %-8s %s N %d ppl %d | %d levels | plan %.1f ms | matvec %.2f ms (%.0f kpts/s) | expansions %.2f, evaluate %.2f ms | err %.1e\n",
            dname, mname, cmp ? "comp" : "class", N, ppl, plan.nlevels, 1e3tp, 1e3tmv, N / tmv / 1e3, 1e3tup, 1e3tev, err)
    if get(kv, "profile", "true") == "true"
        prof = CUDA.@profile device_matvec!(out, plan, ds)
        k = prof.device
        g = Dict{String,Tuple{Float64,Int}}()
        for r in eachindex(k.name)
            nm = String(first(String(first(split(replace(String(k.name[r]), r"^_Z\d+" => ""), "("))), 60))
            t, c = get(g, nm, (0.0, 0)); g[nm] = (t + (k.stop[r] - k.start[r]), c + 1)
        end
        for (nm, (t, c)) in sort(collect(g); by=x -> -x[2][1])[1:min(end, parse(Int, get(kv, "top", "14")))]
            @printf("    %8.3f ms %5d  %s\n", 1e3t, c, nm)
        end
    end
end
