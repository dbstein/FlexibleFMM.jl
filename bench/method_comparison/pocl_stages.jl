# stage times of one device matvec on the KA CPU backend (POCL), synchronizing after each step.
# Env: N, PPL, P, KERN=stokes|laplace, DIST=uniform|clustered, GBYTES (the sibling groups' budget, bytes),
# STAGES=0 for the matvec time only. julia --project=. -t 16 bench/method_comparison/pocl_stages.jl
using FlexibleFMM, StaticArrays, Random, KernelAbstractions, Printf
const F = FlexibleFMM
N = parse(Int, get(ENV, "N", "1000000")); ppl = parse(Int, get(ENV, "PPL", "200")); p = parse(Int, get(ENV, "P", "8"))
kern = get(ENV, "KERN", "stokes")
rng = MersenneTwister(1)
include(joinpath(@__DIR__, "..", "common.jl"))
dist = get(ENV, "DIST", "uniform")
pts = dist == "uniform" ? [SVector{3}(rand(rng, 3)) for _ in 1:N] : clustered(rng, N, Val(3))
K = kern == "stokes" ? Stokeslet3D(Float64) : Laplace3D(Float64)
τ = kern == "stokes" ? [SVector{3}(randn(rng, 3)) for _ in 1:N] : randn(rng, N)
m = BlackBox{3}(K; p=p)
box = (zero(eltype(pts)), 1.0)
f = FMM(m, pts; ppl=ppl, bbox=box)
haskey(ENV, "GBYTES") && (F._BB_GROUP_BYTES[] = parse(Int, ENV["GBYTES"]));
plan = DevicePlan(f, identity)
ds0 = (sources=pts, τ=τ)
out = similar(τ)
device_matvec!(out, plan, ds0)                       # compile
T = Dict{String,Float64}()
be = get_backend(plan.multipoles)
tick(fn, k) = (synchronize(be); t = time_ns(); fn(); synchronize(be); T[k] = get(T, k, 0.0) + (time_ns() - t) / 1e9)
function staged(plan, ds0)
    ds = F._sorted_inputs(plan, ds0)
    fill!(plan.locals, 0)
    D = 3; L = plan.nlevels; Mp = plan.multipoles
    fill!(Mp, 0); F._zero_gemm_outputs!(plan)
    for l in L:-1:3
        nq = length(plan.s2m_nodes[l])
        if nq > 0
            tick(() -> F._device_s2m!(plan, ds, l, be), "s2m")
            tick("scatter up") do
                tl, gs, nr = F._column_tiles(plan.nm, nq, F._tile_per(be))
                F._scatter_cols!(be, gs)(Mp, plan.Mup[l], plan.s2m_nodes[l], one(eltype(Mp)), tl; ndrange=nr)
            end
        end
        l < L && tick(() -> F._m2m_level!(plan.dev.far, plan, l, be), "m2m")
    end
    Pl = plan.plocals; fill!(Pl, 0)
    length(plan.mlog) > 1 && tick(() -> F._multipole_log!(be, 256)(plan.mlog, Mp, plan.dev.level, plan.level_log; ndrange=length(plan.mlog)), "mlog")
    if plan.merged
        bl = plan.blocks
        bl === nothing || tick(() -> F._block_m2l!(bl, plan, be, 3), "m2l blocks")
        tick(() -> F._device_m2l!(plan, 3, plan.lists[3], plan.chunks[3], be), "m2l lists")
        bl === nothing || tick(() -> F._m2l_finish!(bl, plan, be, 3, false), "m2l finish")
    end
    for l in 3:L
        l > 3 && tick(() -> F._l2l_level!(plan.dev.far, plan, l, be), "l2l")
        plan.merged || tick(() -> F._device_m2l!(plan, l, be, false), "m2l (per level)")
        nq = length(plan.leaf_nodes[l])
        if nq > 0
            tick("gather + leaf locals") do
                tl, gs, nr = F._column_tiles(plan.pll, nq, F._tile_per(be))
                F._gather_cols!(be, gs)(plan.pLq[l], Pl, plan.leaf_nodes[l], tl; ndrange=nr)
                F._device_leaf_locals!(plan, l, be)
            end
        end
    end
    dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
    tick(() -> F._evaluate_leaves!(out, plan.dev, F._eval_items(plan, 1), dsl, 1), "evaluate (near + L2T)")
end
println("N=$N ppl=$ppl p=$p $kern, levels $(plan.nlevels), merged $(plan.merged), blocks $(typeof(plan.blocks).name.name), far $(typeof(plan.dev.far).name.name)")
t = minimum(@elapsed(device_matvec!(out, plan, ds0)) for _ in 1:3); @printf "%s ppl %d: device_matvec! %.3f s (best of 3)\n" dist ppl t
get(ENV, "STAGES", "1") == "1" || exit()
staged(plan, ds0)
tot = sum(values(T))
for (k, v) in sort(collect(T); by=last, rev=true)
    @printf "  %-24s %9.3f s  %5.1f%%\n" k v 100v / tot
end
