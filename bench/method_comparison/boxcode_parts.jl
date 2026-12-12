# The sub-steps of the host box code's downward pass and near field, for the plans of boxcode_stages.jl:
#   julia --project=. -t N boxcode_parts.jl        (CASES=many,flow; MINTIME s per timing)
# down: per level the L2L (gather, product), the M2L (`m2l_level!`, the spectral path), the partial-to-local (gather,
# product, scatter), summed over the levels. near: per class the gather, the product and the add, as `_near!` makes
# them (threaded as it is), summed over the classes and pieces.
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using FlexibleFMM: nlevels, l2l_apply!, m2l_level!, partial_to_local!, partial_local_length, _pieces,
                   _near_gather_cols!, _near_add_cols!, _near_gather_threads!, _near_add_threads!, ColumnScale
Sys.isapple() && use_accelerate()

function down_parts!(acc, state, f)
    tree, m, L, nc = f.tree, f.method, nlevels(f.tree), 8
    Mp, Lc, Pl = state.multipoles, state.locals, state.plocals
    S = eltype(Lc)
    acc[:fill] += @elapsed (fill!(Lc, zero(S)); fill!(Pl, zero(S)))
    pll = partial_local_length(m)
    for l in 3:L
        lr = tree.level_range[l]; nl = length(lr); ops = f.ops[l]
        pL = reshape(view(state.partial, 1:pll*nl), pll, nl)
        if l > 3
            ng = nl ÷ nc; gp = tree.group_parent[l]
            G = view(state.work1, 1:pll, 1:ng)
            acc[:l2l_gather] += @elapsed @inbounds for g in 1:ng, k in 1:pll
                G[k, g] = Pl[k, gp[g]]
            end
            pops = f.ops[l-1]
            acc[:l2l_mul] += @elapsed l2l_apply!(reshape(pL, nc * pll, ng), m, pops, G, pops.l2l_scale, state.work2)
        else
            fill!(pL, zero(S))
        end
        acc[:m2l] += @elapsed m2l_level!(pL, m, ops, Mp, tree.ilists[l], first(lr) - 1, state)
        acc[:copy] += @elapsed copyto!(view(Pl, :, lr), pL)
        leaves = f.leaf_nodes[l]; nq = length(leaves)
        if nq > 0
            G = view(state.work1, 1:pll, 1:nq)
            acc[:p2l_gather] += @elapsed @inbounds for (q, i) in enumerate(leaves), k in 1:pll
                G[k, q] = Pl[k, i]
            end
            Nl = size(Lc, 1)
            Tq = reshape(view(state.partial, 1:Nl*nq), Nl, nq)
            acc[:p2l_mul] += @elapsed partial_to_local!(Tq, m, ops, G, state.work2)
            acc[:p2l_scatter] += @elapsed @inbounds for (q, i) in enumerate(leaves), k in 1:Nl
                Lc[k, i] = Tq[k, q]
            end
        end
    end
end
function near_parts!(acc, u, bc, ws)
    nt = bc.tables; nq = size(ws.F, 1); T = Float64
    α = ColumnScale(bc.wcol, one(T)); CO = Val(bc.degree !== nothing)
    for cl in eachindex(bc.near)
        nl = bc.near[cl]
        β = ColumnScale(bc.lcol, nt.fine[cl] ? one(T) / 8 : nt.coarse[cl] ? T(8) : one(T))
        for ch in _pieces(length(nl.tgt), size(ws.G, 2))
            n = length(ch)
            G = view(ws.G, 1:nq, 1:n); R = view(ws.R, 1:nq, 1:n)
            src, tgt, perm = view(nl.src, ch), view(nl.tgt, ch), view(nl.perm, ch)
            nth = min(Threads.nthreads(), cld(n, 64))
            acc[:gather] += @elapsed (nth == 1 ? _near_gather_cols!(G, ws.F, src, perm, nt, length(bc.ω), 1:n, CO) :
                                                 _near_gather_threads!(G, ws.F, src, perm, nt, length(bc.ω), nth, CO))
            acc[:mul] += @elapsed mul!(R, nt.reps[cl], G)
            acc[:add] += @elapsed (nth == 1 ? _near_add_cols!(u, R, G, tgt, perm, nt, bc.ω, α, β, 1:n, CO) :
                                              _near_add_threads!(u, R, G, tgt, perm, nt, bc.ω, α, β, nth, CO))
            acc[:pieces] += 1
        end
    end
end
# the best of ≥ 3 runs and MINTIME s of each part's sum over a run
function bestparts(g, mintime)
    best = Dict{Symbol,Float64}()
    k, t0 = 0, time()
    while k < 4 || time() - t0 < mintime
        acc = Dict{Symbol,Float64}(); sizehint!(acc, 16)
        acc = DefaultDict(acc)
        g(acc)
        k > 0 && for (s, v) in acc.d
            best[s] = min(get(best, s, Inf), v)
        end
        k += 1
    end
    return best
end
struct DefaultDict; d::Dict{Symbol,Float64}; end
Base.getindex(a::DefaultDict, s::Symbol) = get(a.d, s, 0.0)
Base.setindex!(a::DefaultDict, v, s::Symbol) = (a.d[s] = v)

mintime = parse(Float64, get(ENV, "MINTIME", "1"))
println(config_line())
for (name, tol, bc) in stage_cases(split(get(ENV, "CASES", "many,flow"), ","))
    ws = BoxWorkspace(bc)
    u = bc.degree === nothing ? similar(bc.density) : ws.U
    volume_potential!(similar(bc.density), bc, bc.density, ws)
    d = bestparts(acc -> down_parts!(acc, ws.state, bc.fmm), mintime)
    n = bestparts(acc -> near_parts!(acc, u, bc, ws), mintime)
    ms(x) = @sprintf("%7.2f", 1e3x)
    println(rpad(name, 6), " down: fill ", ms(d[:fill]), " l2l gather ", ms(d[:l2l_gather]), " mul ", ms(d[:l2l_mul]),
            " | m2l ", ms(d[:m2l]), " | copy ", ms(d[:copy]), " | p2l gather ", ms(d[:p2l_gather]), " mul ", ms(d[:p2l_mul]),
            " scatter ", ms(d[:p2l_scatter]))
    println(rpad(name, 6), " near: gather ", ms(n[:gather]), " mul ", ms(n[:mul]), " add ", ms(n[:add]),
            " (", Int(n[:pieces]), " pieces of ≤ ", size(ws.G, 2), ")")
    flush(stdout)
end
