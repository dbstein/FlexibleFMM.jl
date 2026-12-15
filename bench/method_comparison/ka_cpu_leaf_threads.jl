# The particle FMM's self evaluation (near field and L2T) on the CPU backend three ways: the KernelAbstractions
# kernel by leaves through POCL (`_evaluate_leaves_kernel!`, the default WG and TPT), the same items on Julia
# threads with the host's loops (each thread a whole item, four targets at a time, the far field by `_leaf_far`, the
# near field by the host's `_direct_range4`: sources in order, `@simd` with the sums reassociated), and the host's
# `evaluate_at_sources`. The question for GhostFMM: what a CPU method of the near field gains over POCL's.
# Env: N, PPL, P, KERN=stokes|laplace, DIST=uniform|clustered, the black box at p.
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t 96 bench/method_comparison/ka_cpu_leaf_threads.jl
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
items = F._eval_items(plan, 1)
best(fn) = (fn(); synchronize(be); minimum(@elapsed((fn(); synchronize(be))) for _ in 1:3))

# the items (leaf, first target) of the kernel, each on one Julia thread: W = WG·TPT targets from its first
function cpu_leaves!(out, dev::F.DeviceEvaluator{D}, items, dsl, g::Int, W::Int) where {D}
    sources = F._group_tuple(dsl.sources); τ = F._group_tuple(dsl.τ)
    ileaf, iq0 = items
    K = dev.kernel
    tg = sources[g]; oidx = dev.gperm[g]
    nc = F.ncomp(K, Val(D))
    Tz = eltype(out)
    # one item at a time from a shared counter: the items come by cost, largest first (`_eval_items`), so
    # contiguous chunks (`@threads :dynamic`) put the costliest together, 2 to 3 times slower on clustered points
    next = Threads.Atomic{Int}(1)
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn while true
            b = Threads.atomic_add!(next, 1)
            b > length(ileaf) && break
            _cpu_item!(out, dev, dsl.locals, sources, τ, tg, oidx, K, ileaf, iq0, b, g, W, Val(D), Val(nc))
        end
    end
    return out
end
function _cpu_item!(out::AbstractVector{Tz}, dev, locals, sources, τ, tg, oidx, K, ileaf, iq0, b, g, W, ::Val{D}, ::Val{nc}) where {Tz,D,nc}
    begin
        i = Int(ileaf[b]); q0 = Int(iq0[b]); hi = Int(dev.gphi[g, i])
        for qa in q0:4:min(q0 + W - 1, hi)
            qs = (qa, qa + 1, qa + 2, qa + 3)
            xs = map(q -> @inbounds(tg[min(q, hi)]), qs)
            accs = (zero(Tz), zero(Tz), zero(Tz), zero(Tz))
            accs = F._leaf_far(dev.far, locals, i, dev.level, dev.centers, xs, accs, K, Potential(), Val(D), Val(nc))
            for c in 1:3^D
                node = Int(dev.colleagues[c, i])
                node == 0 && continue
                for g2 in eachindex(sources)
                    r = Int(dev.gplo[g2, node]):Int(dev.gphi[g2, node])
                    skip = (g2 == g && node == i) ? qs : (0, 0, 0, 0)
                    accs = F._direct_range4(K, sources[g2], τ[g2], xs, r, skip, accs, Potential())
                end
            end
            for a in 1:4
                qs[a] <= hi && (out[oidx[qs[a]]] = accs[a])
            end
        end
    end
    return nothing
end

ref = similar(out); F._evaluate_leaves!(ref, dev, items, dsl, 1)
o = similar(out)
@printf "N=%d ppl=%d p=%d %s %s, %d threads\n" N ppl p kern dist Threads.nthreads()
t = best(() -> F._evaluate_leaves!(o, dev, items, dsl, 1))
@printf "  KA by leaves (POCL), WG %d TPT %d: %7.1f ms\n" F._LEAF_WG F._LEAF_TPT 1e3t
t = best(() -> cpu_leaves!(o, dev, items, dsl, 1, F._LEAF_WG * F._LEAF_TPT))
@printf "  the same items on Julia threads, the host's loops: %7.1f ms  (%.1e)\n" 1e3t maximum(norm, o .- ref) / maximum(norm, ref)
st = FMMState(f, expansion_eltype(m, Float64, eltype(τ)), Float64, eltype(τ))
st.sources[1] .= pts[f.tree.perm]; st.τ[1] .= τ[f.tree.perm]
upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false)
@printf "  host evaluate_at_sources: %7.1f ms\n" 1e3 * minimum(@elapsed(evaluate_at_sources(f, st)) for _ in 1:3)
