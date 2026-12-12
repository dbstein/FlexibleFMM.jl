# the pieces of the compressed translations' pair lists (gather, batched GEMMs, list sum) on the KA CPU backend,
# one matvec's worth: Stokes p = 8, 10⁶ uniform points, 200 per leaf (env N, PPL, P, KERN as pocl_stages.jl)
using FlexibleFMM, StaticArrays, Random, KernelAbstractions, Printf
const F = FlexibleFMM
N = parse(Int, get(ENV, "N", "1000000")); ppl = parse(Int, get(ENV, "PPL", "200")); p = parse(Int, get(ENV, "P", "8"))
kern = get(ENV, "KERN", "stokes")
rng = MersenneTwister(1)
pts = [SVector{3}(rand(rng, 3)) for _ in 1:N]
K = kern == "stokes" ? Stokeslet3D(Float64) : Laplace3D(Float64)
τ = kern == "stokes" ? [SVector{3}(randn(rng, 3)) for _ in 1:N] : randn(rng, N)
m = BlackBox{3}(K; p=p)
box = (zero(eltype(pts)), 1.0)
f = FMM(m, pts; ppl=ppl, bbox=box)
plan = DevicePlan(f, identity)
ds0 = (sources=pts, τ=τ)
out = similar(τ)
device_matvec!(out, plan, ds0)                       # compile
T = Dict{String,Float64}()
be = get_backend(plan.multipoles)
tick(fn, k) = (synchronize(be); t = time_ns(); fn(); synchronize(be); T[k] = get(T, k, 0.0) + (time_ns() - t) / 1e9)
b = plan.blocks
ds = F._sorted_inputs(plan, ds0)
F._device_build_expansions!(plan, ds, false)        # fills b.Mt, b.Lt (and leaves the state of a matvec)
l = 3; li = b.lists[l]
rv, ru = size(b.Mt, 1), size(b.Lt, 1); lb = li.lb; st = b.stack[l]
gv = clamp(32 * cld(rv, 32), 32, 256); gu = clamp(32 * cld(ru, 32), 32, 256)
println("nb $(b.nb) rv $rv ru $ru lb $lb lmax $(li.lmax) batches $(length(li.kb)) k $(li.kb) gv $gv gu $gu")
for (ib, b0) in enumerate(0:lb:li.lmax-1)
    k = li.kb[ib]; k == 0 && continue
    nb = b.nb
    G = reshape(view(b.G, 1:rv*nb*lb*k), rv, nb * lb, k)
    Y = reshape(view(b.Y, 1:ru*nb*lb*k), ru, nb * lb, k)
    A = reshape(view(vec(st), 1:ru*rv*k), ru, rv, k)
    tick(() -> F._bb_list_gather!(be, gv)(b.G, b.Mt, li.csrc, li.cfirst, b.order[l], Int32(b0), Int32(lb), Val(nb), plan.offs;
                                         ndrange=gv * nb * lb * k), "list gather")
    tick(() -> F._batched_mul!(Y, A, G), "batched mul")
    if hasproperty(li, :etq)                 # the sums by entries (since the ka-cpu-perf branch)
        tick(() -> F._bb_list_batch_sum!(b, li, l, plan, be, ib), "list sum")
    else
        tick(() -> F._bb_list_sum!(be, gu)(b.Lt, b.Y, li.tq, li.ptr, li.far, b.slab[l], li.rank, plan.dev.level, plan.m2l_scale, li.off,
        Int32(b0), Int32(lb); ndrange=gu * length(li.tq)), "list sum")
    end
end
println(typeof(view(reshape(view(b.G, 1:10), 2, 5, 1), :, :, 1)) <: StridedArray)
for (k, v) in sort(collect(T); by=last, rev=true)
    @printf "  %-24s %9.3f s\n" k v
end
