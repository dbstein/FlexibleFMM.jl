# The driver: a tree plus the operators of its levels, and the expansion state of one
# right-hand side. See docs/framework.md.
#
# Upward pass, levels L..3: the partial multipoles of a level are the `s2m!` of its
# childless nodes with sources and, for the others, M2M of their children (one GEMM
# on the reshaped child-level block); the method then turns the whole level block
# into multipoles. Downward pass, levels 3..L: partial locals are L2L of the parents
# (one GEMM, gathered by group) plus, per far offset, M2L of the listed sources
# (gather → GEMM → scatter-add); the method then turns the block into locals.
# Levels 1 and 2 have neither far field nor multipoles.
#
# Threaded bodies live in their own functions: a variable assigned both inside a
# `Threads.@threads` body and in the enclosing function is shared between the tasks.

struct FMM{D,T,M<:AbstractMethod,O}
    method::M
    tree::Tree{D,T}
    cache::OperatorCache{M,O}
    ops::Vector{O}                   # operators of each level
    s2m_nodes::Vector{Vector{Int}}   # childless nodes with sources, per level
    leaf_nodes::Vector{Vector{Int}}  # real leaves per level: the only nodes whose locals the evaluation reads
end

"""
    FMM(method, sources; ppl=50, bbox=nothing, cache=OperatorCache(method), max_levels=30)

Build the tree of `sources` (a vector of `SVector{2}` or a `2 × N` matrix) and fetch
the operators of its levels from `cache`. The root box is `bbox = (origin, width)`
(or the points' own square box), snapped to a width the cache knows.
"""
function FMM(method::AbstractMethod, sources; ppl::Integer=50, bbox=nothing,
             cache::OperatorCache=OperatorCache(method), max_levels::Integer=30)
    cache.method === method || throw(ArgumentError("the cache was built for a different method"))
    groups = sources isa Tuple ? sources : (sources,)       # groups of points: one FMM, one density type per group
    isempty(groups) && throw(ArgumentError("no sources"))
    D = point_dimension(groups[1])
    D == dimension(method) || throw(ArgumentError("$(D)-dimensional points with a $(dimension(method))-dimensional method"))
    gpts = [as_svectors(Val(D), g) for g in groups]
    pts = length(gpts) == 1 ? gpts[1] : vcat(gpts...)
    origin, W0, e0 = fit_box!(cache, pts, bbox)
    tree = Tree(pts; ppl=ppl, bbox=(origin, W0), max_levels=max_levels)
    length(gpts) == 1 || (tree = _with_groups(tree, [length(g) for g in gpts]))
    L = nlevels(tree)
    ops = [get_operators!(cache, e0 + 1 - l) for l in 1:L]
    s2m_nodes = [[i for i in tree.level_range[l] if !has_children(tree, i) && tree.has_source[i]]
                 for l in 1:L]
    leaf_nodes = [[i for i in tree.level_range[l] if tree.leaf[i]] for l in 1:nlevels(tree)]
    return FMM(method, tree, cache, ops, s2m_nodes, leaf_nodes)
end

nlevels(f::FMM) = nlevels(f.tree)
expansion_length(f::FMM) = expansion_length(f.method)

function Base.show(io::IO, f::FMM)
    print(io, "FMM(", typeof(f.method).name.name, ", ", f.tree, ")")
end

"""
    FMMState

Expansions of one right-hand side: `multipoles` and `locals` (one column per node),
the sources and densities in tree order, and workspaces.
"""
struct FMMState{S,P<:SVector,TT<:Tuple}
    multipoles::Matrix{S}
    locals::Matrix{S}
    plocals::Matrix{S}     # partial locals (check data) of every node: what L2L consumes
    sources::Vector{Vector{P}}   # per group, in the group's sorted numbering
    τ::TT                        # per group its densities (a vector, or `nothing` for a target-only group)
    partial::Vector{S}     # partial expansions of the level being processed, addressed as
                           # flat storage (reshape of a linear-range view): the sibling-group
                           # reshape of a two-range view is not a StridedMatrix and would
                           # send the M2M/L2L products to the generic matmul. A vector: a
                           # linear view of a matrix allocates a vector at every use
    work1::Matrix{S}
    work2::Matrix{S}
    scratch::Dict{Any,Any} # method-specific workspaces (spectral translation)
end

FMMState(f::FMM, ::Type{S}, ::Type{Tp}, ::Type{Tτ}) where {S,Tp,Tτ} = FMMState(f, S, Tp, (Tτ,))
function FMMState(f::FMM{D,T}, ::Type{S}, ::Type{Tp}, Tτs::Tuple) where {D,T,S,Tp}
    m = f.method
    rows = max(multipole_length(m), local_length(m), partial_multipole_length(m), partial_local_length(m))
    tree = f.tree
    n = nnodes(tree)
    sizes = tree.group_sizes
    length(Tτs) == length(sizes) || throw(ArgumentError("one density type per group of the tree"))
    nc = maximum(length, tree.level_range)
    τ = ntuple(g -> Tτs[g] === Nothing ? nothing : Vector{Tτs[g]}(undef, sizes[g]), length(sizes))
    return FMMState{S,SVector{D,Tp},typeof(τ)}(zeros(S, multipole_length(m), n), zeros(S, local_length(m), n),
                                              zeros(S, partial_local_length(m), n),
                                              [Vector{SVector{D,Tp}}(undef, sz) for sz in sizes], τ,
                                              Vector{S}(undef, rows * nc), Matrix{S}(undef, rows, nc),
                                              Matrix{S}(undef, rows, nc), Dict{Any,Any}())
end
ngroups(st::FMMState) = length(st.sources)

# Default level-wise M2L: per far offset, gather the source multipoles, one GEMM,
# scatter-add into the targets (a target appears at most once per offset). Low-rank
# operators get their intermediate product from a workspace kept in the state.
function m2l_level!(pL::AbstractMatrix, m::AbstractMethod, ops::LevelOperators, Mp::AbstractMatrix,
                    il::InteractionList, off::Int, state::FMMState)
    Nm = size(Mp, 1)
    pll = size(pL, 1)
    rmax = maximum(workspace_rows, ops.M2L)
    work = rmax == 0 ? nothing : _lowrank_workspace(state, rmax, size(state.work1, 2))
    for fidx in 1:length(ops.M2L)
        pr = pair_range(il, fidx)
        n = length(pr)
        n == 0 && continue
        G = view(state.work1, 1:Nm, 1:n)
        Rw = view(state.work2, 1:pll, 1:n)
        @inbounds for (q, idx) in enumerate(pr)
            s = il.src[idx]
            for k in 1:Nm
                G[k, q] = Mp[k, s]
            end
        end
        apply!(Rw, ops.M2L[fidx], G, ops.m2l_scale, work)
        @inbounds for (q, idx) in enumerate(pr)
            t = il.tgt[idx] - off
            for k in 1:pll
                pL[k, t] += Rw[k, q]
            end
        end
    end
    return pL
end

function _lowrank_workspace(state::FMMState{S}, r::Int, n::Int) where {S}
    w = get(state.scratch, :lowrank, nothing)
    if w === nothing || size(w, 1) < r || size(w, 2) < n
        w = Matrix{S}(undef, r, n)
        state.scratch[:lowrank] = w
    end
    return w::Matrix{S}
end

# contiguous chunks of 1:n for threading
function _chunks(n::Int, nchunks::Int)
    nchunks = max(1, min(nchunks, n))
    return [((c - 1) * n ÷ nchunks + 1):(c * n ÷ nchunks) for c in 1:nchunks]
end

# S2M of the listed nodes into the columns of `pM`, one per node in the list's order
function _s2m_level!(pM::AbstractMatrix, m::AbstractMethod, ops, nodes::Vector{Int}, tree::Tree, sources::Vector, τ::Tuple)
    chunks = _chunks(length(nodes), 4 * Threads.nthreads())
    @_threads for ch in chunks
        @inbounds for q in ch
            node = nodes[q]
            col = view(pM, :, q)
            fill!(col, zero(eltype(col)))
            _s2m_groups!(col, m, ops, tree, node, center(tree, node), sources, τ, 1)
        end
    end
    return pM
end
# the groups of a node, each with its own density type (a recursion over the tuple
# keeps every group's loop the typed, vectorised one); `nothing` densities: no sources
@inline function _s2m_groups!(col, m, ops, tree, node, c, sources, τ::Tuple, g::Int)
    τg = first(τ)
    if τg !== nothing
        r = tree.gpoints[g][node]
        isempty(r) || s2m_accumulate!(col, m, ops, view(sources[g], r), view(τg, r), c)
    end
    return _s2m_groups!(col, m, ops, tree, node, c, sources, Base.tail(τ), g + 1)
end
@inline _s2m_groups!(col, m, ops, tree, node, c, sources, ::Tuple{}, g::Int) = col

# the partial multipoles of level `l`'s childless nodes with sources from the state's point sources
_s2m_sources!(pM::AbstractMatrix, state::FMMState, f::FMM, l::Int) =
    _s2m_level!(pM, f.method, f.ops[l], f.s2m_nodes[l], f.tree, state.sources, state.τ)

# `leaf_multipoles!(pM, state, f, l)` fills the partial multipoles of level `l`'s
# childless nodes with sources, one column per node of `f.s2m_nodes[l]` (zeroed
# beforehand): from the state's point sources by default. One for which
# `writes_multipoles` is true fills their multipoles instead (columns local to the
# level), the check-to-multipole map folded into its own (the box code's leaves: a
# fixed matrix per level).
writes_multipoles(::Any) = false
upward_pass!(state::FMMState, f::FMM, leaf_multipoles!::LM=_s2m_sources!) where {LM} =
    @_blas_scope _passes_held(() -> _upward_pass!(state, f, leaf_multipoles!))
function _upward_pass!(state::FMMState{S}, f::FMM{D}, leaf_multipoles!::LM) where {S,D,LM}
    tree = f.tree
    m = f.method
    L = nlevels(tree)
    Nm = multipole_length(m)
    nc = 1 << D
    Mp = state.multipoles
    fill!(Mp, zero(S))
    pml = partial_multipole_length(m)
    for l in L:-1:3
        lr = tree.level_range[l]
        ops = f.ops[l]
        if writes_multipoles(leaf_multipoles!)
            leaf_multipoles!(view(Mp, :, lr), state, f, l)
        else
            # check data → multipoles of the childless nodes with sources alone: every other
            # column of the level is zero (the parents get theirs from M2M below), and the
            # map on the whole level took 4 to 7 times as long on trees with empty leaves
            # (bench's points on a sphere and clustered, 10⁶ points at 800 per leaf)
            nodes = f.s2m_nodes[l]
            ns = length(nodes)
            if ns > 0
                pM = reshape(view(state.partial, 1:pml*ns), pml, ns)
                fill!(pM, zero(S))
                leaf_multipoles!(pM, state, f, l)
                Mq = view(state.work1, 1:Nm, 1:ns)
                partial_to_multipole!(Mq, m, ops, pM, state.work2)
                @inbounds for (q, i) in enumerate(nodes), k in 1:Nm
                    Mp[k, i] = Mq[k, q]
                end
            end
        end
        if l < L
            # M2M: the children's multipoles to the parent's, in group order
            cr = tree.level_range[l+1]
            ng = length(cr) ÷ nc
            B = reshape(view(Mp, :, cr), nc * Nm, ng)
            tmp = view(state.work1, 1:Nm, 1:ng)
            m2m_apply!(tmp, m, ops, B, ops.m2m_scale, state.work2)
            gp = tree.group_parent[l+1]
            @inbounds for g in 1:ng
                p = gp[g]
                for k in 1:Nm
                    Mp[k, p] = tmp[k, g]
                end
            end
        end
    end
    return state
end

# The pairs of `il` whose target `keep` holds, in the same layout and order (`il` itself when it is all of them)
function _restrict_targets(il::InteractionList, keep::AbstractVector{Bool})
    sel = keep[il.tgt]
    all(sel) && return il
    nf = length(il.offset_ptr) - 1
    offset_ptr = Vector{Int}(undef, nf + 1)
    offset_ptr[1] = 1
    for fi in 1:nf
        offset_ptr[fi+1] = offset_ptr[fi] + count(view(sel, pair_range(il, fi)))
    end
    tk = keep[il.torder]
    tptr = Vector{Int}(undef, count(tk) + 1)
    tptr[1] = 1
    tsel = falses(length(il.tsrc))
    q = 0
    for k in eachindex(il.torder)
        tk[k] || continue
        q += 1
        r = il.tptr[k]:il.tptr[k+1]-1
        tsel[r] .= true
        tptr[q+1] = tptr[q] + length(r)
    end
    return InteractionList(offset_ptr, il.tgt[sel], il.src[sel], il.torder[tk], tptr, il.tsrc[tsel], il.tfar[tsel])
end
# For `empty_leaves=false`: per level the interaction list of the targets with points (of any group) and the real
# leaves with points, and the leaves without points of levels 3 and below, whose translations are skipped; built
# once per state and tree, kept in the state's scratch
function _point_lists(state::FMMState, f::FMM)
    tree = f.tree
    return get!(state.scratch, (:point_lists, objectid(tree))) do
        haspts = [any(g -> !isempty(tree.gpoints[g][i]), eachindex(tree.gpoints)) for i in 1:nnodes(tree)]
        lists = [_restrict_targets(il, haspts) for il in tree.ilists]
        leaves = [filter(i -> haspts[i], ls) for ls in f.leaf_nodes]
        nopts = [i for l in 3:nlevels(tree) for i in f.leaf_nodes[l] if !haspts[i]]
        (lists, leaves, nopts)
    end::Tuple{Vector{InteractionList},Vector{Vector{Int}},Vector{Int}}
end

const _NO_NODES = Int[]                 # never written (an `Int[]` at every pass allocates)
# `empty_leaves=false`: no translations to the leaves without points, whose locals get a NaN (`build_expansions!`)
downward_pass!(state::FMMState, f::FMM; empty_leaves::Bool=true) =
    @_blas_scope _passes_held(() -> _downward_pass!(state, f, empty_leaves))
function _downward_pass!(state::FMMState{S}, f::FMM{D}, empty_leaves::Bool) where {S,D}
    tree = f.tree
    m = f.method
    L = nlevels(tree)
    nc = 1 << D
    Mp = state.multipoles
    Lc = state.locals
    Pl = state.plocals
    fill!(Lc, zero(S))
    fill!(Pl, zero(S))
    pll = partial_local_length(m)
    lists, leaf_nodes, nopts = empty_leaves ? (tree.ilists, f.leaf_nodes, _NO_NODES) : _point_lists(state, f)
    for l in 3:L
        lr = tree.level_range[l]
        nl = length(lr)
        ops = f.ops[l]
        pL = reshape(view(state.partial, 1:pll*nl), pll, nl)
        if l > 3
            # L2L: the parents' partial locals (level l-1) to the whole level block, in group order
            ng = nl ÷ nc
            gp = tree.group_parent[l]
            G = view(state.work1, 1:pll, 1:ng)
            @inbounds for g in 1:ng
                p = gp[g]
                for k in 1:pll
                    G[k, g] = Pl[k, p]
                end
            end
            pops = f.ops[l-1]
            l2l_apply!(reshape(pL, nc * pll, ng), m, pops, G, pops.l2l_scale, state.work2)
        else
            fill!(pL, zero(S))
        end
        # M2L for the whole level (its targets with points alone with `empty_leaves=false`)
        m2l_level!(pL, m, ops, Mp, lists[l], first(lr) - 1, state)
        copyto!(view(Pl, :, lr), pL)
        # the densities the evaluation reads: those of the level's real leaves only (the
        # propagation runs on the partial locals), gathered from the stored partials,
        # transformed in the level buffer (free once the partials are stored) and
        # scattered into the leaf columns; the other columns of `locals` stay zero
        leaves = leaf_nodes[l]
        nq = length(leaves)
        if nq > 0
            G = view(state.work1, 1:pll, 1:nq)
            @inbounds for (q, i) in enumerate(leaves), k in 1:pll
                G[k, q] = Pl[k, i]
            end
            Nl = size(Lc, 1)
            Tq = reshape(view(state.partial, 1:Nl*nq), Nl, nq)
            partial_to_local!(Tq, m, ops, G, state.work2)
            @inbounds for (q, i) in enumerate(leaves), k in 1:Nl
                Lc[k, i] = Tq[k, q]
            end
        end
    end
    for i in nopts
        fill!(view(Lc, :, i), S(NaN))
    end
    return state
end

"""
    build_expansions!(state, fmm, sources, τ; empty_leaves=true)

Form all multipole and local expansions for the sources (in the order the tree was
built from, any eltype) and densities `τ`. `empty_leaves=false` skips the translations
to the leaves without points, which an evaluation at the points alone
(`evaluate_at_sources!`, a matvec) never reads: their locals then hold a NaN, which an
evaluation there (`evaluate!` at other targets) returns.
"""
build_expansions!(state::FMMState, f::FMM, sources, τ::AbstractVector; kw...) = build_expansions!(state, f, (sources,), (τ,); kw...)
function build_expansions!(state::FMMState, f::FMM{D}, sources::Tuple, τs::Tuple; empty_leaves::Bool=true) where {D}
    tree = f.tree
    G = ngroups(tree)
    length(sources) == G == length(τs) == ngroups(state) || throw(DimensionMismatch("expected $G groups of sources and densities"))
    for g in 1:G
        pts = as_svectors(Val(D), sources[g])
        n = tree.group_sizes[g]
        length(pts) == n || throw(DimensionMismatch("expected $n sources in group $g"))
        τ = τs[g]
        gp = tree.gperm[g]
        sg = state.sources[g]
        @inbounds for k in 1:n
            sg[k] = pts[gp[k]]
        end
        τ === nothing && (state.τ[g] === nothing || throw(ArgumentError("group $g was given densities before")); continue)
        state.τ[g] === nothing && throw(ArgumentError("group $g is a target-only group of this state"))
        length(τ) == n || throw(DimensionMismatch("expected $n densities in group $g"))
        supports_density(f.method, eltype(τ)) ||
            throw(ArgumentError("densities of type $(eltype(τ)) are not supported by $(typeof(f.method).name.name)"))
        tg = state.τ[g]
        @inbounds for k in 1:n
            tg[k] = τ[gp[k]]
        end
    end
    upward_pass!(state, f)
    downward_pass!(state, f; empty_leaves=empty_leaves)
    return state
end

"""
    build_expansions(fmm, sources, τ; empty_leaves=true) -> FMMState

Allocating version of `build_expansions!`; the expansion eltype is promoted from the
operators, the kernel's output on the source eltype, and `eltype(τ)`.
"""
build_expansions(f::FMM, sources, τ::AbstractVector; kw...) = build_expansions(f, (sources,), (τ,); kw...)
function build_expansions(f::FMM{D}, sources::Tuple, τs::Tuple; empty_leaves::Bool=true) where {D}
    pts = map(g -> as_svectors(Val(D), g), sources)
    Tp = eltype(eltype(pts[1]))
    Tτs = map(τ -> τ === nothing ? Nothing : eltype(τ), τs)
    S = expansion_eltype(f.method, Tp, Tτs)
    state = FMMState(f, S, Tp, Tτs)
    return build_expansions!(state, f, pts, τs; empty_leaves=empty_leaves)
end
