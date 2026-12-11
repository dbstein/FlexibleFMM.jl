# High-accuracy particle FMM on CUDA: per (dist, method, ppl) the cold build (host operators and device
# plan from an empty cache), the warm plan, the matvec (best of 5), the error against Float64 direct sums.
#   julia --project=bench/cuda bench/method_comparison/hiacc.jl [kernel=laplace] [precision=float64] [method=bb:10,cube:10,harmonics:16]
#         [dist=uniform,clustered] [N=1000000] [ppl=800] [nerr=1000] [profile=false]
using CUDA, Printf
include(joinpath(@__DIR__, "..", "common.jl"))
kv = parse_kv(ARGS)
dists = String.(split(get(kv, "dist", "uniform,clustered"), ","))
methods = String.(split(get(kv, "method", "bb:10"), ","))
ppls = parse.(Int, split(get(kv, "ppl", "800"), ","))
N = parse(Int, get(kv, "N", "1000000"))
nerr = parse(Int, get(kv, "nerr", "1000"))
kern = get(kv, "kernel", "laplace")
T = get(kv, "precision", "float64") == "float64" ? Float64 : Float32
cut = parse(Float64, get(kv, "cut", "0"))
rng = MersenneTwister(1)
best(f, r) = (f(); CUDA.synchronize(); minimum(@elapsed((f(); CUDA.synchronize())) for _ in 1:r))
println("device ", CUDA.name(CUDA.device()), ", ", T, ", kernel ", kern, ", N ", N, ", threads ", Threads.nthreads())
for dname in dists
    pts = SVector{3,T}.(GENERATORS[dname](rng, N, Val(3)))
    _, K = parse_kernel(kern, Val(3), T)
    _, K64 = parse_kernel(kern, Val(3), Float64)
    τ = map(x -> T.(x), density(rng, kernel_kind(kern), K64, N, Val(3)))
    P64 = [SVector{3,Float64}(p) for p in pts]; τ64 = [Float64.(t) for t in τ]
    idx = round.(Int, range(1, N; length=nerr))
    ref = Vector{typeof(target_field(K64, P64[2], P64[1], τ64[2], Potential()))}(undef, nerr)
    Threads.@threads for k in 1:nerr
        i = idx[k]
        ref[k] = sum(target_field(K64, P64[j], P64[i], τ64[j], Potential()) for j in 1:N if j != i)
    end
    ds = (sources=CuArray(pts), τ=CuArray(τ))
    box = (zero(eltype(pts)), one(T))
    for mspec in methods
        mname, m = parse_method(mspec, K, Val(3))
        m === nothing && continue
        # compile on a small problem (its own cache), then the operators from an empty cache once per method
        nw = 20000
        let pw = DevicePlan(m, ds.sources[1:nw]; ppl=200, bbox=box, cache=OperatorCache(m), tol=cut)
            device_matvec!(CuArray(Vector{eltype(direct(K, pts[1:2], τ[1:2], pts[1:1]))}(undef, nw)), pw,
                           (sources=ds.sources[1:nw], τ=ds.τ[1:nw]))
        end
        GC.gc()
        cache = OperatorCache(m)
        first_build = true
    for ppl in ppls
        GC.gc()
        tb = @elapsed (plan = DevicePlan(m, ds.sources; ppl=ppl, bbox=box, cache=cache, tol=cut))
        tb = first_build ? tb : NaN; first_build = false
        tp = @elapsed (plan = DevicePlan(m, ds.sources; ppl=ppl, bbox=box, cache=cache, tol=cut))
        out = CuArray(Vector{eltype(direct(K, pts[1:2], τ[1:2], pts[1:1]))}(undef, N))
        tmv = best(() -> device_matvec!(out, plan, ds), 5)
        u = Array(out)
        err = maximum(norm.(map(x -> Float64.(x), u[idx]) .- ref)) / maximum(norm.(ref))
        b = plan.blocks
        rk = b isa FlexibleFMM.BBCompressedM2L ? "rank $(size(b.Lt, 1))/$(size(plan.plocals, 1)) groups $(any(!isempty, b.groups))" : "class"
        @printf("%-9s %-12s ppl %5d | %2d levels | build %6.1f s | plan %6.1f ms | matvec %8.2f ms (%6.1f Mpts/s) | err %.1e | %s\n",
                dname, mname, ppl, plan.nlevels, tb, 1e3tp, 1e3tmv, N / tmv / 1e6, err, rk)
        flush(stdout)
        if get(kv, "profile", "false") == "true"
            prof = CUDA.@profile device_matvec!(out, plan, ds)
            k = prof.device
            g = Dict{String,Tuple{Float64,Int}}()
            for r in eachindex(k.name)
                nm = String(first(String(first(split(replace(String(k.name[r]), r"^_Z\d+" => ""), "("))), 60))
                t, c = get(g, nm, (0.0, 0)); g[nm] = (t + (k.stop[r] - k.start[r]), c + 1)
            end
            for (nm, (t, c)) in sort(collect(g); by=x -> -x[2][1])[1:min(end, 8)]
                @printf("    %8.3f ms %5d  %s\n", 1e3t, c, nm)
            end
        end
        plan = nothing; out = nothing; GC.gc(); CUDA.reclaim()
    end
        cache = nothing; GC.gc(); CUDA.reclaim()
    end
end
