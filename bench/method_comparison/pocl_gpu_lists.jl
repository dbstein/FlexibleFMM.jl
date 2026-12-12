# the compressed translations' pieces on a CUDA GPU (the A6000): groups, list gathers, batched GEMMs, list sums.
# julia --project=bench/cuda -t 16 bench/method_comparison/pocl_gpu_lists.jl
using FlexibleFMM, StaticArrays, Random, KernelAbstractions, CUDA, Printf
const F = FlexibleFMM
include(joinpath(@__DIR__, "..", "common.jl"))
TT = Float32
for (kern, p, dist, ppl) in [("laplace", 8, "clustered", 800), ("stokes", 6, "clustered", 800), ("stokes", 8, "clustered", 800),
                             ("laplace", 8, "uniform", 800), ("stokes", 8, "uniform", 800)]
    N = 1_000_000
    rng = MersenneTwister(1)
    pts64 = dist == "uniform" ? [SVector{3}(rand(rng, 3)) for _ in 1:N] : clustered(rng, N, Val(3))
    pts = [SVector{3,TT}(x) for x in pts64]
    K = kern == "stokes" ? Stokeslet3D(TT) : Laplace3D(TT)
    τ = kern == "stokes" ? [SVector{3,TT}(randn(rng, 3)) for _ in 1:N] : TT.(randn(rng, N))
    m = BlackBox{3}(K; p=p)
    box = (zero(eltype(pts)), one(TT))
    plan = DevicePlan(m, CuArray(pts); ppl=ppl, bbox=box)
    ds0 = (sources=CuArray(pts), τ=CuArray(τ)); out = CuArray(similar(τ))
    for _ in 1:2; device_matvec!(out, plan, ds0); end
    tm = minimum(CUDA.@elapsed(device_matvec!(out, plan, ds0)) for _ in 1:3)
    b = plan.blocks; be = get_backend(plan.multipoles)
    T = Dict{String,Float64}()
    tick(fn, k) = (CUDA.synchronize(); t = time_ns(); fn(); CUDA.synchronize(); T[k] = get(T, k, 0.0) + (time_ns() - t) / 1e9)
    for rep in 1:3
        rep == 3 && empty!(T)
        tick(() -> F._block_m2l!(b, plan, be, 3), "groups (+ compress)")
        for li in (b.lists[3],)
            li === nothing && continue
            rv, ru = size(b.Mt, 1), size(b.Lt, 1); lb = li.lb; st = b.stack[3]
            gv = clamp(32 * cld(rv, 32), 32, 256); gu = clamp(32 * cld(ru, 32), 32, 256)
            for (ib, b0) in enumerate(0:lb:li.lmax-1)
                k = li.kb[ib]; k == 0 && continue
                nb = b.nb
                G = reshape(view(b.G, 1:rv*nb*lb*k), rv, nb * lb, k)
                Y = reshape(view(b.Y, 1:ru*nb*lb*k), ru, nb * lb, k)
                A = reshape(view(vec(st), 1:ru*rv*k), ru, rv, k)
                tick(() -> F._bb_list_gather!(be, gv)(b.G, b.Mt, li.csrc, li.cfirst, b.order[3], Int32(b0), Int32(lb), Val(nb), plan.offs;
                                                     ndrange=gv * nb * lb * k), "list gather")
                tick(() -> F._batched_mul!(Y, A, G), "list GEMMs")
                if hasproperty(li, :etq)                 # the sums by entries (since the ka-cpu-perf branch)
                    tick(() -> F._bb_list_batch_sum!(b, li, 3, plan, be, ib), "list sum")
                else
                    tick(() -> F._bb_list_sum!(be, gu)(b.Lt, b.Y, li.tq, li.ptr, li.far, b.slab[3], li.rank, plan.dev.level, plan.m2l_scale, li.off,
                    Int32(b0), Int32(lb); ndrange=gu * length(li.tq)), "list sum")
                end
            end
        end
    end
    li = b.lists[3]
    info = li === nothing ? "no lists" : "list pairs $(li.np), targets $(hasproperty(li, :tq) ? length(li.tq) : length(li.etq)) (entries), batches $(count(>(0), li.kb)), lb $(li.lb)"
    @printf "%-8s BB%d %-9s ppl %d | %d levels | matvec %7.2f ms | groups %s | %s\n" kern p dist ppl plan.nlevels 1e3tm (b.fat[b.set[3]] |> length) > 0 info
    for (k, v) in sort(collect(T); by=last, rev=true)
        @printf "    %-22s %8.2f ms\n" k 1e3v
    end
end
