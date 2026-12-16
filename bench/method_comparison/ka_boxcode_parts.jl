# The device box code's application on KernelAbstractions' CPU backend, piece by piece: every launch of the near
# field and of the passes timed between two synchronizes, summed by kind, for the planned cases of
# boxcode_stages_common.jl:
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_boxcode_parts.jl [names...]
# The near field is the kernels' (`near_kernels=true`; the CPU backend's own, by threads, has no such pieces).
# The pieces are copies of `_device_volume_near!` and `_device_passes!` (with the box code's leaf steps and
# translations by parent pairs) with a timer around each launch; "unsynced" is the stage as the application runs
# it. Per piece: ms (best of ≥ 3 applications and 0.5 s, summed over the application's launches), the launches, and
# for the products GFlop/s.
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using KernelAbstractions
using FlexibleFMM: DeviceBoxCode, _zero_gemm_outputs!, _to_coefficients!, _device_volume_densities!, _device_volume_passes!,
    _device_volume_near!, _near_products!, _near_concatenated, _gemm!, _near_len, _fine_len, _split_rows, _tile_per, _column_tiles,
    _stack_gather!, _near_scatter_range!, _pair_gather!, _pair_scatter!, _coarse_gather!, _coarse_scatter!,
    _gather_cols!, _scatter_cols!, _copy_range!, _add_children!, _block_gather!, _block_scatter!, _multipole_log!,
    _class_gather!, _class_scatter!, _zero!, _to_values!, _device_volume_far!

const T = Dict{String,Float64}()       # ms by piece, this application
const N = Dict{String,Int}()           # launches by piece
const FL = Dict{String,Float64}()      # flops by piece
function tm(f, k, be; flops=0.0)
    synchronize(be)
    t0 = time_ns()
    f()
    synchronize(be)
    T[k] = get(T, k, 0.0) + (time_ns() - t0) / 1e6
    N[k] = get(N, k, 0) + 1
    FL[k] = get(FL, k, 0.0) + flops
    return nothing
end
bflops(Y, A, X) = 2.0 * size(A, 1) * size(A, 2) * size(X, 2) * size(X, 3)
gflops(Y, A, X) = 2.0 * size(A, 1) * size(A, 2) * size(X, 2)

function near_parts!(u, dbc, be)
    nq = dbc.nq
    nn = Int32(nq ÷ dbc.ncomp)
    ch = dbc.near_chunk
    ncol = size(dbc.same_src, 1)
    gv = min(nq, 256)
    gu = min(Int(nn), 256)
    nrb = _split_rows(be) ? cld(Int(nn), gu) : 1
    cat = _near_concatenated(be, eltype(dbc.F))
    for a in 1:ch:dbc.nleaves
        n = min(ch, dbc.nleaves - a + 1)
        len = _near_len(ch, dbc.nleaves - a + 1)
        X, Y = dbc.X[(ncol, len)], dbc.Y[(ncol, len)]
        tm("near same gather", be) do
            _stack_gather!(be, gv)(X, dbc.F, dbc.same_src, Int32(a), Int32(n), cat; ndrange=gv * size(X, 2) * size(X, 3))
        end
        tm(() -> _near_products!(Y, dbc.same, X, cat), "near same products", be; flops=bflops(Y, dbc.same, X))
        tm("near same scatter", be) do
            _near_scatter_range!(be, gu)(u, Y, dbc.α, dbc.β, Int32(a), nn, dbc.co, Int32(nrb); ndrange=gu * nrb * n)
        end
    end
    pch = max(ch, ncol)
    for cl in eachindex(dbc.fine)
        src, perm, chunks = dbc.fine_src[cl], dbc.fine_perm[cl], dbc.fine_chunks[cl]
        for (k, (ta, ntg, pa, np)) in enumerate(chunks)
            len = _fine_len(pch, chunks, k)
            X, Y = dbc.X[(size(src, 1), len)], dbc.Y[(size(src, 1), len)]
            tm("near fine gather", be) do
                _pair_gather!(be, gv)(X, dbc.F, src, perm, dbc.nodes, dbc.sgn, Int32(pa), Int32(np), cat; ndrange=gv * size(X, 2) * size(X, 3))
            end
            tm(() -> _near_products!(Y, dbc.fine[cl], X, cat), "near fine products", be; flops=bflops(Y, dbc.fine[cl], X))
            tm("near fine scatter", be) do
                _pair_scatter!(be, gu)(u, Y, dbc.fine_tgt[cl], dbc.fine_first[cl], perm, dbc.invnodes, dbc.invsgn, dbc.α,
                                       dbc.β, Int32(ta), Int32(pa), nn, dbc.co, Int32(nrb); ndrange=gu * nrb * ntg)
            end
        end
    end
    for cl in eachindex(dbc.coarse)
        src, perm, chunks = dbc.coarse_src[cl], dbc.coarse_perm[cl], dbc.coarse_chunks[cl]
        for (k, (ra, nr, pa, np)) in enumerate(chunks)
            len = _fine_len(pch, chunks, k)
            X, Y = dbc.Xc[len], dbc.Yc[len]
            tm("near coarse gather", be) do
                _coarse_gather!(be, gv)(X, dbc.F, src, perm, dbc.nodes, dbc.sgn, Int32(pa), Int32(np); ndrange=gv * size(X, 2))
            end
            tm(() -> _gemm!(Y, dbc.coarse[cl], X), "near coarse products", be; flops=gflops(Y, dbc.coarse[cl], X))
            tm("near coarse scatter", be) do
                _coarse_scatter!(be, gu)(u, Y, dbc.coarse_tgt[cl], dbc.coarse_first[cl], dbc.coarse_block[cl], perm,
                                         dbc.invnodes, dbc.invsgn, dbc.α, dbc.β, Int32(ra), Int32(pa), nn, dbc.co;
                                         ndrange=gu * size(dbc.coarse_tgt[cl], 1) * nr)
            end
        end
    end
    return u
end

function passes_parts!(dbc, be)
    plan = dbc.plan
    D = 3
    nch = 1 << D
    L = plan.nlevels
    Nm, pll = plan.nm, plan.pll
    Mp, Pl = plan.multipoles, plan.plocals
    tp = _tile_per(be)
    tm(() -> _zero!(Mp), "up fill", be)
    for l in L:-1:3
        nq = length(plan.s2m_nodes[l])
        if nq > 0
            tl, gs, nr = _column_tiles(dbc.nq, nq, tp)
            tm(() -> _gather_cols!(be, gs)(dbc.Fs[l], dbc.F, plan.s2m_nodes[l], tl; ndrange=nr), "up S2M gather", be)
            tm(() -> _gemm!(plan.Mup[l], dbc.S2M[l], dbc.Fs[l]), "up S2M products", be; flops=gflops(plan.Mup[l], dbc.S2M[l], dbc.Fs[l]))
            tl, gs, nr = _column_tiles(Nm, nq, tp)
            tm(() -> _scatter_cols!(be, gs)(Mp, plan.Mup[l], plan.s2m_nodes[l], one(eltype(Mp)), tl; ndrange=nr), "up S2M scatter", be)
        end
        if l < L
            ng = plan.nl[l+1] ÷ nch
            B = plan.B[l]
            tm(() -> _copy_range!(be, 256)(B, Mp, 0, (plan.lo[l+1] - 1) * Nm; ndrange=nch * Nm * ng), "up M2M copy", be)
            tm(() -> _gemm!(plan.tM[l], plan.M2M[l], B), "up M2M products", be; flops=gflops(plan.tM[l], plan.M2M[l], B))
            tl, gs, nr = _column_tiles(Nm, ng, tp)
            tm(() -> _scatter_cols!(be, gs)(Mp, plan.tM[l], plan.group_parent[l+1], eltype(Mp)(plan.m2m_scale[l]), tl; ndrange=nr),
               "up M2M scatter", be)
        end
    end
    tm(() -> _zero!(Pl), "down fill", be)
    length(plan.mlog) > 1 && tm("down log", be) do
        _multipole_log!(be, 256)(plan.mlog, Mp, plan.dev.level, plan.level_log; ndrange=length(plan.mlog))
    end
    bm = dbc.blocks
    bm === nothing && class_m2l_parts!(plan, be)
    nb = bm === nothing ? 0 : size(bm.idx, 1)
    gb = min(nb, 256)
    nrb = _split_rows(be) ? cld(nb, gb) : 1
    for ch in (bm === nothing ? () : bm.chunks)
        Gc, Yc = bm.Gc[ch.len], bm.Yc[ch.len]
        tm("M2L gather", be) do
            _block_gather!(be, gb)(Gc, Mp, bm.src, bm.f, Int32(ch.a), Int32(ch.npk), bm.idx, bm.sgn; ndrange=gb * size(Gc, 2))
        end
        tm(() -> _gemm!(Yc, bm.B[ch.class], Gc), "M2L products", be; flops=gflops(Yc, bm.B[ch.class], Gc))
        tm("M2L scatter", be) do
            _block_scatter!(be, gb)(Pl, Yc, bm.rtgt, bm.rptr, bm.rscale, bm.f, Int32(ch.a), Int32(ch.npk), Int32(ch.r1),
                                    bm.inv, bm.sgn, Int32(nrb); ndrange=gb * nrb * (ch.r2 - ch.r1 + 1))
        end
    end
    for l in 3:L
        if l > 3
            ng = plan.nl[l] ÷ nch
            G = plan.G[l]
            tl, gs, nr = _column_tiles(pll, ng, tp)
            tm(() -> _gather_cols!(be, gs)(G, Pl, plan.group_parent[l], tl; ndrange=nr), "down L2L gather", be)
            tm(() -> _gemm!(plan.Y[l], plan.L2L[l-1], G), "down L2L products", be; flops=gflops(plan.Y[l], plan.L2L[l-1], G))
            tl, gs, nr = _column_tiles(pll, nch * ng, tp)
            tm(() -> _add_children!(be, gs)(Pl, plan.Y[l], pll, plan.lo[l] - 1, eltype(Pl)(plan.l2l_scale[l-1]), tl; ndrange=nr),
               "down L2L add", be)
        end
        nq = length(plan.leaf_nodes[l])
        if nq > 0
            tl, gs, nr = _column_tiles(pll, nq, tp)
            tm(() -> _gather_cols!(be, gs)(plan.pLq[l], Pl, plan.leaf_nodes[l], tl; ndrange=nr), "down L2T gather", be)
            tm(() -> _gemm!(dbc.Uf[l], dbc.L2T[l], plan.pLq[l]), "down L2T products", be; flops=gflops(dbc.Uf[l], dbc.L2T[l], plan.pLq[l]))
        end
    end
    return plan
end

# the plan's own translations, by classes (where the parent pairs are off): the lists of every level merged in slot 3
function class_m2l_parts!(plan, be)
    Mp, Pl = plan.multipoles, plan.plocals
    l = 3
    for (li, chunks) in ((plan.lists[l], plan.chunks[l]), (plan.elists[l], plan.echunks[l]))
        for ch in chunks
            Gc, Yc = plan.Gc[ch.len], plan.Yc[ch.len]
            tl, gs, nr = _column_tiles(size(Gc, 1), size(Gc, 2), _tile_per(be))
            tm("M2L gather", be) do
                _class_gather!(be, gs)(Gc, Mp, li.src, li.f, Int32(ch.a), Int32(ch.npk), plan.idx, plan.sgn, plan.mlog, Val(plan.nb), tl;
                                       ndrange=nr)
            end
            isempty(plan.M2Lb[l]) || error("low-rank translations")
            tm(() -> _gemm!(Yc, plan.M2Lc[l][ch.class], Gc), "M2L products", be; flops=gflops(Yc, plan.M2Lc[l][ch.class], Gc))
            nt = ch.r2 - ch.r1 + 1
            tl, gs, nr = _column_tiles(size(Yc, 1), plan.nb * nt, 1)
            tm("M2L scatter", be) do
                _class_scatter!(be, gs)(Pl, Yc, li.rtgt, li.rptr, li.f, Int32(ch.a), Int32(ch.npk), Int32(ch.r1), plan.inv, plan.sgn_t,
                                        plan.offs, plan.dev.level, plan.m2l_scale, plan.lo[l] - 1, Val(plan.nb), tl; ndrange=nr)
            end
        end
    end
end

function best!(g; mintime=0.5)
    g()
    bestT, k, t0 = Dict{String,Float64}(), 0, time()
    while k < 3 || time() - t0 < mintime
        empty!(T); empty!(N); empty!(FL)
        g()
        s = sum(values(T); init=0.0)
        if isempty(bestT) || s < sum(values(bestT))
            bestT = copy(T)
        end
        k += 1
    end
    return bestT
end
function best(g; mintime=0.5)
    g(); t, k, t0 = Inf, 0, time()
    while k < 3 || time() - t0 < mintime
        t = min(t, @elapsed g()); k += 1
    end
    return 1e3t
end

names = isempty(ARGS) ? ["paper", "two", "many", "flow"] : ARGS
println(config_line())
for (name, tol, bc) in stage_cases(names)
    dbc = DeviceBoxCode(bc; near_kernels=true)
    be = get_backend(dbc.F)
    fv = randn(dbc.nv, dbc.nleaves); u = similar(fv)
    U = dbc.co ? dbc.C : u
    dbc.co && _to_coefficients!(U, dbc, fv)
    _device_volume_densities!(dbc, dbc.co ? U : fv, be)
    tall = best(() -> volume_potential!(u, dbc, fv))
    tnear = best(() -> (_device_volume_near!(U, dbc, be); synchronize(be)))
    tpass = best(() -> _device_volume_passes!(dbc; sync=true))
    tn = best!(() -> near_parts!(U, dbc, be))
    nN, nFL = copy(N), copy(FL)
    tp = best!(() -> passes_parts!(dbc, be))
    @printf("%-6s tol %.0e | leaves %6d nq %4d | application %8.2f ms | near unsynced %8.2f, pieces %8.2f | passes unsynced %8.2f, pieces %8.2f\n",
            name, tol, dbc.nleaves, dbc.nq, tall, tnear, sum(values(tn)), tpass, sum(values(tp)))
    # the application's other steps, each between two synchronizes
    tz = best(() -> (_zero_gemm_outputs!(dbc); synchronize(be)))
    tc = dbc.co ? best(() -> (_to_coefficients!(U, dbc, fv); synchronize(be))) : 0.0
    td = best(() -> (_device_volume_densities!(dbc, dbc.co ? U : fv, be); synchronize(be)))
    tf = best(() -> (_device_volume_far!(U, dbc, be); synchronize(be)))
    tv = dbc.co ? best(() -> (_to_values!(u, dbc, U); synchronize(be))) : 0.0
    @printf("    other: zero outputs %.2f, to coefficients %.2f, densities %.2f, far copy %.2f, to values %.2f ms (sum %.2f; application - near - passes %.2f)\n",
            tz, tc, td, tf, tv, tz + tc + td + tf + tv, tall - tnear - tpass)
    for (t, n, fl) in ((tn, nN, nFL), (tp, N, FL))
        for k in sort(collect(keys(t)); by=k -> -t[k])
            rate = fl[k] > 0 ? @sprintf("%7.1f GFlop/s (%.2f GFlop)", fl[k] / t[k] / 1e6, fl[k] / 1e9) : ""
            @printf("    %-22s %8.2f ms %6d launches  %s\n", k, t[k], n[k], rate)
        end
    end
    flush(stdout)
end
