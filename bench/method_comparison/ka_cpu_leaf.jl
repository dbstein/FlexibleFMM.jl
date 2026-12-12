# The self evaluation (near field and L2T) on the KA CPU backend (POCL) by its workgroup size WG and targets per
# work-item TPT (`_evaluate_leaves_kernel!`), and by the kernel of a work-item per target without local memory
# (`evaluate_at_sources!`), against the host's `evaluate_at_sources`. Each the best of 3.
# Env: N, PPL, P, KERN=stokes|laplace, DIST=uniform|clustered.
# OPENBLAS_NUM_THREADS=24 julia --project=. -t 96 bench/method_comparison/ka_cpu_leaf.jl
using FlexibleFMM, StaticArrays, Random, KernelAbstractions, LinearAlgebra, Printf
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype
const F = FlexibleFMM
N = parse(Int, get(ENV, "N", "1000000")); ppl = parse(Int, get(ENV, "PPL", "400")); p = parse(Int, get(ENV, "P", "6"))
kern = get(ENV, "KERN", "stokes"); dist = get(ENV, "DIST", "uniform")
rng = MersenneTwister(1)
include(joinpath(@__DIR__, "..", "common.jl"))
pts = dist == "uniform" ? [SVector{3}(rand(rng, 3)) for _ in 1:N] : clustered(rng, N, Val(3))
K = kern == "stokes" ? Stokeslet3D(Float64) : Laplace3D(Float64)
τ = kern == "stokes" ? [SVector{3}(randn(rng, 3)) for _ in 1:N] : randn(rng, N)
m = BlackBox{3}(K; p=p)
f = FMM(m, pts; ppl=ppl, bbox=(zero(eltype(pts)), 1.0))
plan = DevicePlan(f, identity)
ds0 = (sources=pts, τ=τ)
out = similar(τ)
device_matvec!(out, plan, ds0)
be = get_backend(plan.multipoles)
ds = F._sorted_inputs(plan, ds0)
dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
dev = plan.dev
ref = similar(out); F._evaluate_leaves!(ref, dev, F._eval_items(plan, 1), dsl, 1)
best(fn) = (fn(); synchronize(be); minimum(@elapsed((fn(); synchronize(be))) for _ in 1:3))
@printf "N=%d ppl=%d p=%d %s %s\n" N ppl p kern dist
function items(WG, TPT)
    leaves = F._eval_leaves(plan); n = length(leaves)
    cost, nt, q1 = similar(leaves, n), similar(leaves, n), similar(leaves, n)
    F._leaf_costs!(be, 256)(cost, nt, q1, leaves, dev.colleagues, dev.gplo, dev.gphi, Int32(1); ndrange=n)
    c, t, f1, lv = Array(cost), Array(nt), Array(q1), Array(leaves)
    P = WG * TPT
    ileaf = Int32[]; iq0 = Int32[]
    for k in sortperm(c; rev=true), q0 in f1[k]:P:f1[k]+t[k]-1
        push!(ileaf, lv[k]); push!(iq0, q0)
    end
    return ileaf, iq0
end
sources = F._group_tuple(dsl.sources); τg = F._group_tuple(dsl.τ)
nc = F.ncomp(dev.kernel, Val(3))
Ku, cK = F._unit_kernel(dev.kernel, eltype(τg[1]))
o = similar(out)
for WG in (8, 16, 32, 64), TPT in (1, 2, 4, 8)
    il, iq = items(WG, TPT)
    t = best(() -> F._evaluate_leaves_kernel!(be, WG)(o, dev.gperm[1], sources[1], il, iq, dsl.locals, dev.far, dev.level, dev.centers,
                                                      dev.colleagues, dev.gplo, dev.gphi, sources, τg, Int32(1), Ku, cK, Potential(),
                                                      Val(3), Val(nc), Val(WG), Val(TPT); ndrange=WG * length(il)))
    @printf "  by leaves WG %3d TPT %d: %7.1f ms  (%.1e)\n" WG TPT 1e3t maximum(norm, o .- ref) / maximum(norm, ref)
end
for wg in (64, 256)
    t = best(() -> F.evaluate_at_sources!(o, dev, dsl, 1; workgroupsize=wg))
    @printf "  a work-item per target, workgroup %d: %7.1f ms  (%.1e)\n" wg 1e3t maximum(norm, o .- ref) / maximum(norm, ref)
end
st = FMMState(f, expansion_eltype(m, Float64, eltype(τ)), Float64, eltype(τ))
st.sources[1] .= pts[f.tree.perm]; st.τ[1] .= τ[f.tree.perm]
upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false)
@printf "  host evaluate_at_sources: %7.1f ms\n" 1e3 * minimum(@elapsed(evaluate_at_sources(f, st)) for _ in 1:3)
