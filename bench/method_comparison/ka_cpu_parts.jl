# The parts of one device matvec of the black box on the KA CPU backend (POCL), each the
# best of REPS staged passes synchronized after every step, against the host's up, down
# and self (HOST=1), and the cost of launching an empty kernel.
# Env: N, PPL, P, KERN=stokes|laplace, DIST=uniform|clustered, REPS, HOST=0|1.
# OPENBLAS_NUM_THREADS=24 julia --project=. -t 96 bench/method_comparison/ka_cpu_parts.jl
using FlexibleFMM, StaticArrays, Random, KernelAbstractions, LinearAlgebra, Printf
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype
const F = FlexibleFMM
N = parse(Int, get(ENV, "N", "1000000")); ppl = parse(Int, get(ENV, "PPL", "800")); p = parse(Int, get(ENV, "P", "6"))
kern = get(ENV, "KERN", "laplace"); dist = get(ENV, "DIST", "uniform"); reps = parse(Int, get(ENV, "REPS", "3"))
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

@kernel _nop!(x) = (i = @index(Global, Linear); nothing)
xnop = KernelAbstractions.zeros(be, Float64, 8)
for gs in (64, 128), n in (64, 96 * 64, 96 * 1024)
    _nop!(be, gs)(xnop; ndrange=n); synchronize(be)
    t = minimum(@elapsed((_nop!(be, gs)(xnop; ndrange=n); synchronize(be))) for _ in 1:200)
    @printf "empty kernel, workgroup %3d, %7d work-items: %7.1f µs\n" gs n 1e6t
end
t = minimum(@elapsed(synchronize(be)) for _ in 1:200); @printf "synchronize alone: %.1f µs\n" 1e6t

T = Dict{String,Float64}(); C = Dict{String,Int}()
function tick(fn, k)
    synchronize(be); t = time_ns(); fn(); synchronize(be)
    T[k] = get(T, k, 0.0) + (time_ns() - t) / 1e9; C[k] = get(C, k, 0) + 1
end
function lists_staged!(b, li, l, plan)
    li === nothing && return
    rv, ru = size(b.Mt, 1), size(b.Lt, 1)
    lb = li.lb; st = b.stack[l]
    gv = clamp(32 * cld(rv, 32), 32, 256)
    for (ib, b0) in enumerate(0:lb:li.lmax-1)
        k = li.kb[ib]; k == 0 && continue
        nb = b.nb
        G = reshape(view(b.G, 1:rv*nb*lb*k), rv, nb * lb, k)
        Y = reshape(view(b.Y, 1:ru*nb*lb*k), ru, nb * lb, k)
        A = reshape(view(vec(st), 1:ru*rv*k), ru, rv, k)
        tick(() -> F._bb_list_gather!(be, gv)(b.G, b.Mt, li.csrc, li.cfirst, b.order[l], Int32(b0), Int32(lb), Val(nb), plan.offs;
                                               ndrange=gv * nb * lb * k), "lists: gather")
        tick(() -> F._batched_mul!(Y, A, G), "lists: batched GEMMs")
        if hasproperty(li, :etq)                 # the sums by entries (ka-cpu-perf)
            tick(() -> F._bb_list_batch_sum!(b, li, l, plan, be, ib), "lists: sum")
        else
            gu = clamp(32 * cld(ru, 32), 32, 256)
            tick(() -> F._bb_list_sum!(be, gu)(b.Lt, b.Y, li.tq, li.ptr, li.far, b.slab[l], li.rank, plan.dev.level, plan.m2l_scale,
                                                li.off, Int32(b0), Int32(lb); ndrange=gu * length(li.tq)), "lists: sum")
        end
    end
end
function blocks_staged!(b, plan)
    r = F._bb_m2l_range(b, plan, 3); r === nothing && return
    lo, hi, s = r
    n = size(plan.multipoles, 2)
    tick("blocks: compress") do
        if b.nb == 1
            F._gemm!(view(b.Mt, :, lo:hi), b.Vt[s], view(plan.multipoles, :, lo:hi)); fill!(view(b.Lt, :, lo:hi), 0)
        else
            N2 = size(b.Vt[s], 2)
            for a in 1:b.nb
                F._gemm!(view(b.Mt, :, (a-1)*n+lo:(a-1)*n+hi), b.Vt[s], view(plan.multipoles, (a-1)*N2+1:a*N2, lo:hi))
                fill!(view(b.Lt, :, (a-1)*n+lo:(a-1)*n+hi), 0)
            end
        end
    end
    grp = b.groups[3]; ng = length(grp); dev = plan.dev
    csc = F._coupling_scales(dev.far, dev.level); self = Int32(F.self_colleague_slot(Val(3)))
    for g0 in 1:b.gcap:ng
        nc = min(b.gcap, ng - g0 + 1)
        tick("blocks: group gather") do
            tl, gs, nr = F._column_tiles(8 * size(b.Mt, 1), b.nb * nc, F._tile_per(be))
            F._bb_group_gather!(be, gs)(b.Bg, b.Mt, grp, b.cf, dev.colleagues, dev.level, plan.m2l_scale, g0, self, Val(8), Val(b.nb),
                                        nc, dev.centers, csc, tl; ndrange=nr)
        end
        tick(() -> F._gemm!(view(b.Yg, :, 1:b.nb*nc), b.fat[s], view(b.Bg, :, 1:b.nb*nc)), "blocks: group GEMM")
        tick("blocks: group store") do
            tl, gs, nr = F._column_tiles(size(b.Yg, 1), b.nb * nc, F._tile_per(be))
            F._bb_group_store!(be, gs)(b.Lt, b.Yg, grp, b.cf, g0, Val(b.nb), nc, dev.centers, csc, dev.level, tl; ndrange=nr)
        end
    end
    lists_staged!(b, b.lists[3], 3, plan)
    tick("expand (U)") do
        n = size(plan.plocals, 2); N1 = size(b.U[s], 1)
        for a in 1:b.nb
            Pv = b.nb == 1 ? view(plan.plocals, :, lo:hi) : view(plan.plocals, (a-1)*N1+1:a*N1, lo:hi)
            F._gemm!(Pv, b.U[s], view(b.Lt, :, (a-1)*n+lo:(a-1)*n+hi))
        end
    end
end
function staged(plan, ds0)
    ds = F._sorted_inputs(plan, ds0)
    fill!(plan.locals, 0)
    L = plan.nlevels; Mp = plan.multipoles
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
    plan.merged || error("expected merged translations")
    blocks_staged!(plan.blocks, plan)
    for l in 4:L
        tick(() -> F._l2l_level!(plan.dev.far, plan, l, be), "l2l")
    end
    for l in 3:L
        nq = length(plan.leaf_nodes[l])
        nq > 0 && tick("gather + leaf locals") do
            tl, gs, nr = F._column_tiles(plan.pll, nq, F._tile_per(be))
            F._gather_cols!(be, gs)(plan.pLq[l], Pl, plan.leaf_nodes[l], tl; ndrange=nr)
            F._device_leaf_locals!(plan, l, be)
        end
    end
    dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
    tick(() -> F._evaluate_leaves!(out, plan.dev, F._eval_items(plan, 1), dsl, 1), "evaluate (near + L2T)")
end
b = plan.blocks
@printf "N=%d ppl=%d p=%d %s %s, levels %d, groups %d, list pairs %d in %d batches (lb %d), ranks rv %d ru %d\n" N ppl p kern dist plan.nlevels length(b.groups[3]) (b.lists[3] === nothing ? 0 : b.lists[3].np) (b.lists[3] === nothing ? 0 : count(>(0), b.lists[3].kb)) (b.lists[3] === nothing ? 0 : b.lists[3].lb) size(b.Mt, 1) size(b.Lt, 1)
t = minimum(@elapsed(device_matvec!(out, plan, ds0)) for _ in 1:3); @printf "device_matvec! %.1f ms (best of 3)\n" 1e3t
best = Dict{String,Float64}()
for r in 1:reps
    empty!(T); empty!(C); staged(plan, ds0)
    for (k, v) in T; best[k] = min(get(best, k, Inf), v); end
end
tot = sum(values(best))
for (k, v) in sort(collect(best); by=last, rev=true)
    @printf "  %-24s %8.1f ms  %5.1f%%  (%d launches)\n" k 1e3v 100v / tot C[k]
end
@printf "  %-24s %8.1f ms\n" "sum of the parts" 1e3tot
if get(ENV, "HOST", "1") == "1"
    st = FMMState(f, expansion_eltype(m, Float64, eltype(τ)), Float64, eltype(τ))
    perm = f.tree.perm; st.sources[1] .= pts[perm]; st.τ[1] .= τ[perm]
    upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false); evaluate_at_sources(f, st)
    tu = minimum(@elapsed(upward_pass!(st, f)) for _ in 1:3)
    td = minimum(@elapsed(downward_pass!(st, f; empty_leaves=false)) for _ in 1:3)
    ts = minimum(@elapsed(evaluate_at_sources(f, st)) for _ in 1:3)
    @printf "host: up %.1f, down %.1f, self %.1f, total %.1f ms\n" 1e3tu 1e3td 1e3ts 1e3(tu + td + ts)
    uh = evaluate_at_sources(f, st)          # in the input order
    device_matvec!(out, plan, ds0)
    @printf "device against host: %.2e of max|u|\n" maximum(norm, out .- uh) / maximum(norm, uh)
end
