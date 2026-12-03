# The box code on a device. Every stage of an application is a gather, a GEMM and a
# scatter around the passes of the device plan (`device_passes.jl`), whose leaf step
# is here a GEMM on the densities of a level's childless nodes:
#
#   densities   the leaves' into their nodes' columns; the ghosts' by one GEMM with
#               the prolongation on the ghosted leaves of all levels
#   upward      per level: multipoles = S2M · densities of the childless nodes, with
#               the plan's pseudo-inverse folded into S2M in the safe order of
#               docs/kifmm.md; then the plan's own passes
#   far         per level: potentials = L2T · the leaves' partial locals, folded likewise
#   near        the scaling law makes the unit tables serve all levels, so the
#               leaves of all levels go through one stacked matrix
#               [T̂₁ … T̂₉; ω … ω] in chunks of leaves, each a gather of the nine
#               colleagues' densities (zero where a colleague is missing or refined)
#               and one GEMM; the last row carries ωᵀf for the log term, and the
#               result is added to the leaves' columns scaled by their own width.
#               The children of refined colleagues: per colleague slot, the pairs
#               (leaf, refined colleague) through [T̂ₖ₁ … T̂ₖ₄; ω/4 …].
#
# Measured on Metal (docs/boxcode.md): the near field of 4·10⁶ nodes takes 6 ms; the
# plan's passes take the rest, and are bound by their number of launches (hence the
# translations of all levels as one list, `merge_levels`).

"""
    DeviceBoxCode(bc::BoxCode, to=identity; eltype, chunk=32768, merge_levels=true, near_chunk)

The data of `bc` on a device (`to` moves arrays: `MtlArray`, `CuArray`; `identity`
runs on KernelAbstractions' CPU backend): a `DevicePlan` of its tree and method (a
kernel-independent one), the leaf operators, the near tables and their lists, and
the buffers of one application, so one per concurrent application. `eltype` is the
element type of the densities and potentials (the operators' by default; complex
needs the device's GEMM to be, as for `DevicePlan`), `chunk` and `merge_levels`
the plan's (the default chunk is the fastest measured for the short expansions of
two dimensions), and `near_chunk` the leaves per GEMM of the near field (by default
about 4·10⁶ gathered values).

    volume_potential!(u, dbc, fv)

`u` and `fv` are device matrices of `eltype`, `order^D × nleaves`, as on the host.
"""
struct DeviceBoxCode{PL,M,VI,MI,V}
    plan::PL
    nq::Int                               # nodes per leaf
    nleaves::Int
    level_columns::Vector{UnitRange{Int}}
    F::M                                  # densities by node: the leaves' and the ghosts'
    leaves::VI                            # the node of each leaf column
    ghosted::VI                           # the leaves with ghost children, all levels
    ghost_child::VI                       # their first children
    P::M; Gg::M; Rg::M                    # prolongation, its input and output
    S2M::Vector{M}; L2T::Vector{M}        # per level
    Fs::Vector{M}; Uf::Vector{M}          # per level: densities of the childless nodes, far potentials of the leaves
    same::M                               # (nq + 1) × 3^D·nq: the colleague tables side by side, and ω
    same_src::MI                          # 3^D × nleaves: the node whose density each slot takes, or 0
    fine::Vector{M}                       # per slot with pairs: (nq + 1) × 2^D·nq
    fine_tgt::Vector{VI}                  # per slot: the leaf column of each pair
    fine_src::Vector{MI}                  # per slot: 2^D × npairs, the children of the refined colleague
    α::V; β::V                            # per leaf: w^D and C·log(w)
    near_chunk::Int
    X::Dict{Tuple{Int,Int},M}             # per (slots, chunk length): gathered densities
    Y::Dict{Int,M}                        # per chunk length: products
end

function DeviceBoxCode(bc::BoxCode{D,T}, to=identity; eltype::Type=operator_eltype(bc.fmm.method), chunk::Integer=32768,
                       merge_levels::Bool=true,
                       near_chunk::Integer=clamp(nextpow(2, (1 << 22) ÷ (3^D * length(bc.xhat))), 256, 1 << 15)) where {D,T}
    near_chunk >= 1 || throw(ArgumentError("near_chunk must be positive"))
    f = bc.fmm
    tree = f.tree
    TO = eltype
    plan = DevicePlan(f, to; eltype=TO, chunk=chunk, merge_levels=merge_levels)
    plan.pinv || throw(ArgumentError("the device box code is written for the kernel-independent methods"))
    L = nlevels(tree)
    nq = length(bc.xhat)
    nleaves = length(bc.leaves)
    nc = 1 << D
    ncol = 3^D
    M = typeof(plan.multipoles)
    mk(r, c) = fill!(similar(plan.multipoles, r, c), zero(TO))
    up(A) = to(Matrix{TO}(A))
    gh = reduce(vcat, bc.ghosted)
    ng = length(gh)
    # the near lists: a colleague with a density of its own on the leaf's level (a leaf
    # or a ghost) in the stack, a refined one as a pair of its slot
    same_src = zeros(Int32, ncol, nleaves)
    ft = [Int32[] for _ in 1:ncol]
    fs = [Int32[] for _ in 1:ncol]
    for (c, B) in enumerate(bc.leaves), k in 1:ncol
        C = tree.colleagues[k, B]
        C == 0 && continue
        if tree.leaf[C] || tree.ghost[C]
            same_src[k, c] = C
        else
            push!(ft[k], c); push!(fs[k], tree.child_first[C])
        end
    end
    ωr = reshape(bc.ω, 1, :)
    same = vcat(reduce(hcat, bc.tables[1:ncol]), repeat(ωr, 1, ncol))
    slots = [k for k in 1:ncol if !isempty(ft[k])]
    fine = [up(vcat(reduce(hcat, [bc.tables[ncol+(j-1)*ncol+k] for j in 1:nc]), repeat(ωr ./ nc, 1, nc))) for k in slots]
    fine_tgt = [to(ft[k]) for k in slots]
    fine_src = [to(Int32[fs[k][p] + j - 1 for j in 1:nc, p in eachindex(fs[k])]) for k in slots]
    w = [width(tree, tree.level[i]) for i in bc.leaves]
    # the buffers of the chunks of each list: full chunks, and its padded remainder
    X = Dict{Tuple{Int,Int},M}()
    Y = Dict{Int,M}()
    for (ns, n) in vcat((ncol, nleaves), [(nc, length(t)) for t in fine_tgt]), a in 1:near_chunk:n
        len = _near_len(near_chunk, n - a + 1)
        get!(() -> mk(nq + 1, len), Y, len)
        get!(() -> mk(ns * nq, len), X, (ns, len))
    end
    idx(v) = to(Int32.(v))
    return DeviceBoxCode{typeof(plan),M,typeof(idx(Int[])),typeof(to(same_src)),typeof(to(T[]))}(
        plan, nq, nleaves, bc.level_columns, mk(nq, nnodes(tree)), idx(bc.leaves), idx(gh), idx(tree.child_first[gh]),
        up(bc.P), mk(nq, _pad_cols(max(1, ng))), mk(nc * nq, _pad_cols(max(1, ng))),
        [l >= 3 ? up(_fold_s2m(f.ops[l].extra, bc.S2M[l])) : mk(1, 1) for l in 1:L],
        [l >= 3 ? up(_fold_l2t(f.ops[l].extra, bc.L2T[l])) : mk(1, 1) for l in 1:L],
        [mk(nq, size(plan.pM[l], 2)) for l in 1:L], [mk(nq, size(plan.pLq[l], 2)) for l in 1:L],
        up(same), to(same_src), fine, fine_tgt, fine_src, to(T.(w .^ D)), to(T.(bc.clog .* log.(w))),
        Int(near_chunk), X, Y)
end
# The leaf matrices with the pseudo-inverses of a level folded in, in the order of
# its M2M and L2L (docs/kifmm.md): the check matrix is projected on the singular
# vectors before the inverse singular values scale it, so nothing cancels.
_fold_s2m(e, S2M) = e.pinv_scale .* (e.P_up.V * (e.P_up.invS .* (e.P_up.Uh * S2M)))
_fold_l2t(e, L2T) = e.pinv_scale .* (((L2T * e.P_down.V) .* e.P_down.invS') * e.P_down.Uh)
# the columns of the GEMM of a chunk with `n` entries left in its list (padded as the plan's buffers are)
_near_len(chunk::Int, n::Int) = min(chunk, _pad_cols(n))

Base.show(io::IO, dbc::DeviceBoxCode) = print(io, "DeviceBoxCode(", dbc.nq, " nodes × ", dbc.nleaves, " leaves, ",
                                              nameof(typeof(dbc.F)), "{", eltype(dbc.F), "})")

# X[(k−1)·nq + j, c] = F[j, src[k, a+c−1]]: the densities of the sources of entry a+c−1,
# stacked; zero for a missing source and for the padding columns c > n
@kernel function _stack_gather!(X, @Const(F), @Const(src), a::Int32, n::Int32, nq::Int32)
    g = @index(Global, Linear)
    @inbounds begin
        r = size(X, 1)
        c = (g - 1) ÷ r + 1
        i = (g - 1) % r + 1
        k = (i - 1) ÷ nq + 1
        j = (i - 1) % nq + 1
        v = zero(eltype(X))
        if c <= n
            s = src[k, a+c-1]
            if s != 0
                v = F[j, s]
            end
        end
        X[i, c] = v
    end
end
# u[:, t] += α[t]·(Y[1:nq, c] + β[t]·Y[nq+1, c]) for the leaf t of column c: tgt[a+c−1], or
# a+c−1 itself without a list. A leaf occurs once in a list, so no two work-items of a
# launch write the same entry.
@kernel function _near_scatter!(u, @Const(Y), @Const(tgt), @Const(α), @Const(β), a::Int32)
    g = @index(Global, Linear)
    @inbounds begin
        nq = size(u, 1)
        c = (g - 1) ÷ nq + 1
        i = (g - 1) % nq + 1
        t = Int(tgt[a+c-1])
        u[i, t] += α[t] * (Y[i, c] + β[t] * Y[nq+1, c])
    end
end
@kernel function _near_scatter_range!(u, @Const(Y), @Const(α), @Const(β), a::Int32)
    g = @index(Global, Linear)
    @inbounds begin
        nq = size(u, 1)
        c = (g - 1) ÷ nq + 1
        i = (g - 1) % nq + 1
        t = Int(a) + c - 1
        u[i, t] += α[t] * (Y[i, c] + β[t] * Y[nq+1, c])
    end
end
# the stacked children's densities of the ghosted leaves into the children's columns
@kernel function _ghost_scatter!(F, @Const(R), @Const(child), nq::Int32)
    g = @index(Global, Linear)
    @inbounds begin
        r = size(R, 1)
        c = (g - 1) ÷ r + 1
        i = (g - 1) % r + 1
        F[(i-1)%nq+1, Int(child[c])+(i-1)÷nq] = R[i, c]
    end
end

# the GEMM outputs of the box code, zeroed like the plan's (`_zero_gemm_outputs!`)
function _zero_gemm_outputs!(dbc::DeviceBoxCode)
    fill!(dbc.Rg, zero(eltype(dbc.Rg)))
    for l in eachindex(dbc.Uf)
        isempty(dbc.level_columns[l]) || fill!(dbc.Uf[l], zero(eltype(dbc.Uf[l])))
    end
    for A in values(dbc.Y)
        fill!(A, zero(eltype(A)))
    end
    return dbc
end

function _device_volume_densities!(dbc::DeviceBoxCode, fv, backend)
    nq = dbc.nq
    _scatter_cols!(backend, 256)(dbc.F, fv, dbc.leaves, one(eltype(dbc.F)); ndrange=nq * dbc.nleaves)
    ng = length(dbc.ghosted)
    if ng > 0
        _gather_cols!(backend, 256)(dbc.Gg, dbc.F, dbc.ghosted; ndrange=nq * ng)
        mul!(dbc.Rg, dbc.P, dbc.Gg)
        _ghost_scatter!(backend, 256)(dbc.F, dbc.Rg, dbc.ghost_child, Int32(nq); ndrange=size(dbc.Rg, 1) * ng)
    end
    return dbc
end
# the leaf step of the plan's upward pass
function _device_volume_s2m!(dbc::DeviceBoxCode, l::Int, backend)
    plan = dbc.plan
    _gather_cols!(backend, 256)(dbc.Fs[l], dbc.F, plan.s2m_nodes[l]; ndrange=dbc.nq * length(plan.s2m_nodes[l]))
    fill!(plan.Mup[l], zero(eltype(plan.Mup[l])))
    mul!(plan.Mup[l], dbc.S2M[l], dbc.Fs[l])
    return plan
end
function _device_volume_far!(u, dbc::DeviceBoxCode, backend)
    plan = dbc.plan
    nq = dbc.nq
    fill!(u, zero(eltype(u)))                # the leaves of levels 1 and 2 have no far field
    for l in 3:plan.nlevels
        cols = dbc.level_columns[l]
        isempty(cols) && continue
        _copy_range!(backend, 256)(u, dbc.Uf[l], (first(cols) - 1) * nq, 0; ndrange=nq * length(cols))
    end
    return u
end
function _device_volume_near!(u, dbc::DeviceBoxCode, backend)
    nq = dbc.nq
    ch = dbc.near_chunk
    ncol = size(dbc.same_src, 1)
    for a in 1:ch:dbc.nleaves
        n = min(ch, dbc.nleaves - a + 1)
        len = _near_len(ch, dbc.nleaves - a + 1)
        X, Y = dbc.X[(ncol, len)], dbc.Y[len]
        _stack_gather!(backend, 256)(X, dbc.F, dbc.same_src, Int32(a), Int32(n), Int32(nq); ndrange=length(X))
        mul!(Y, dbc.same, X)
        _near_scatter_range!(backend, 256)(u, Y, dbc.α, dbc.β, Int32(a); ndrange=nq * n)
    end
    for k in eachindex(dbc.fine)
        src = dbc.fine_src[k]
        np = size(src, 2)
        for a in 1:ch:np
            n = min(ch, np - a + 1)
            len = _near_len(ch, np - a + 1)
            X, Y = dbc.X[(size(src, 1), len)], dbc.Y[len]
            _stack_gather!(backend, 256)(X, dbc.F, src, Int32(a), Int32(n), Int32(nq); ndrange=length(X))
            mul!(Y, dbc.fine[k], X)
            _near_scatter!(backend, 256)(u, Y, dbc.fine_tgt[k], dbc.α, dbc.β, Int32(a); ndrange=nq * n)
        end
    end
    return u
end

function volume_potential!(u::AbstractMatrix, dbc::DeviceBoxCode, fv::AbstractMatrix)
    sz = (dbc.nq, dbc.nleaves)
    size(u) == sz == size(fv) || throw(DimensionMismatch("expected $(sz[1]) × $(sz[2]) densities and potentials"))
    eltype(u) == eltype(dbc.F) == eltype(fv) ||
        throw(ArgumentError("the densities and potentials of this DeviceBoxCode are $(eltype(dbc.F))"))
    backend = get_backend(dbc.F)
    _zero_gemm_outputs!(dbc)
    _device_volume_densities!(dbc, fv, backend)
    _device_passes!(dbc.plan, (l, be) -> _device_volume_s2m!(dbc, l, be), (l, be) -> mul!(dbc.Uf[l], dbc.L2T[l], dbc.plan.pLq[l]))
    _device_volume_far!(u, dbc, backend)
    _device_volume_near!(u, dbc, backend)
    synchronize(backend)
    return u
end
