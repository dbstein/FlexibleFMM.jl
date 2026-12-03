# The box code: the volume potential u(x) = ∫_Ω K(y, x) f(y) dy of a density on a
# square or a cube Ω, on the ghost-cell tree and with the package's translation passes. See
# docs/boxcode.md.
#
# A real leaf carries the values of f at its q^D first-kind Chebyshev tensor nodes;
# a ghost carries the exact restriction of its parent's polynomial. Every operation
# on a leaf is then a fixed matrix applied to a column of q^D values:
#   S2M      the method's own point `s2m_accumulate!` integrated against the basis
#            functions by a Gauss–Legendre rule of the box, once per width
#   L2T      the method's own `l2t` at the nodes, once per width
#   near     a table per relative position of the source box (tables.jl): the 3^D
#            colleague slots for a source with a density on the target's level (a
#            leaf or a ghost), and the 2^D children of each refined colleague; in
#            three dimensions one table per symmetry class of positions, applied
#            through the node permutation of each pair
# and M2M, M2L and L2L are the passes of fmm.jl, unchanged.

struct NearList
    tgt::Vector{Int}     # columns of the target leaves
    src::Vector{Int}     # source nodes
    perm::Vector{Int}    # the node permutation of each pair, a column of the tables' `nodes`
end

"""
    BoxCode(kernel, f; bbox, tol=1e-6, method=KernelIndependent, order, min_level=3, max_level=20, threaded=false)
    BoxCode(method::AbstractMethod, f; bbox, order, tol, min_level=3, max_level=20, threaded=false)

A box code for the volume potential `u(x) = ∫_Ω K(y, x) f(y) dy` on the square or
cube `Ω = bbox = (origin, width)`, of the callable density `f(x, y)` or
`f(x, y, z)`. The tree is refined on `f`; a leaf holds `f` on a tensor Chebyshev
grid of `order` points per direction. The kernel is scalar with a scaling law:
`log_scaling` in two dimensions (`Laplace2D`), homogeneous of degree -1 in three
(`Laplace3D`). `method` defaults to `KernelIndependent` in two dimensions and to
`CubeKernelIndependent{3}` in three.

`tol` is the accuracy asked of `u`: the error is aimed at `tol·scale`, with `scale`
(a field of the result) an a priori size of the potential, `ĝ·m`, `ĝ` the potential
of a unit density on the unit box and `m = ∫_Ω |f|` in two dimensions, the largest
`∫_B |f| / w_B` over the boxes `B` of the tree in three (the potential of a mass at
its own distance). From `tol` follow the order (`default_order`), the parameters of
a `method` given as a type (`method_for_tolerance`: `KernelIndependent`,
`SquareKernelIndependent` or `BlackBox`, `CubeKernelIndependent{3}`), and the
refinement: a box of width `w` is split while `δ·w² > tol·m`, `δ` the larger of the
tail of its Chebyshev coefficients and the error of its interpolant at its
children's nodes (so a narrow feature may be resolved less finely in `f` than a
broad one of the same weight in `u`). Given a method instance instead, `tol`
defaults to what that method delivers (`method_tolerance`), and `order` to the
order for that `tol`.

`min_level`: boxes above that level are always split; a feature of `f` that falls
between the nodes of every box examined is not seen by any tolerance, and this is
the guard against it. At `max_level` refinement stops; `unresolved` counts the
leaves left above the tolerance there. `threaded` evaluates `f` on Julia threads.

    x = box_nodes(bc)                    # order^D × nleaves nodes
    u = volume_potential(bc)             # the potential at those nodes
    volume_potential!(u, bc, fv, ws)     # another density on the same tree, in place
    evaluate(bc, u, targets)             # the leaf interpolant of u at any points of the box
"""
struct BoxCode{D,T,Tf,O,FM<:FMM{D,T}}
    order::Int
    tol::Float64
    scale::T
    unresolved::Int
    fmm::FM
    xhat::Vector{SVector{D,T}}            # the nodes of the reference box [-1, 1]^D
    VI::Matrix{T}                         # nodal values → Chebyshev coefficients, 1D
    leaves::Vector{Int}                   # the real leaves in node order (so by level)
    leaf_column::Vector{Int}              # node → its column, 0 for the others
    level_columns::Vector{UnitRange{Int}} # the columns of each level's leaves
    density::Matrix{Tf}                   # f at the leaves' nodes, as sampled by the refinement
    S2M::Vector{Matrix{O}}                # per level: nodal density → partial multipole
    L2T::Vector{Matrix{O}}                # per level: local expansion → nodal potential
    P::Matrix{T}                          # a leaf's values → its 2^D ghosts' values, stacked
    ghosted::Vector{Vector{Int}}          # per level: the leaves with ghost children
    tables::NearTables{T}                 # unit width: in full in two dimensions, by class in three
    ω::Vector{T}                          # ∫ ℓ_j over the unit box
    wpow::Int                             # the table of width w: w^wpow·(T̂ + clog·log(w)·1ωᵀ) (`table_scaling`)
    clog::T
    near::Vector{Vector{NearList}}        # per level, per class of tables
end

Base.show(io::IO, bc::BoxCode) = print(io, "BoxCode(order ", bc.order, ", tol ", bc.tol, ", ", length(bc.leaves),
                                       " leaves, ", bc.fmm, ")")

# ---- what a tolerance asks of the order and of the method ----

"""
    default_order(tol)
    default_order(tol, Val(D))

The leaf order for a tolerance: `2·⌈(2/3)·log₁₀(1/tol)⌉` within 4:16 (4, 8, 12, 16
at `1e-3`, `1e-6`, `1e-9`, `1e-12`). Any order reaches any tolerance by refining;
this is the one that does it with the least work for smooth densities (near
`½·ln(1/tol)`, where the near field's `q^{2D}` per leaf balances the `tol^{-D/q}`
leaves), rounded towards fewer unknowns (`docs/boxcode.md`). In three dimensions
at least 6, where the translations cost so much more per leaf than 4³ nodes that
fewer leaves pay (twice to three times faster at `1e-2` and `1e-3`), and at most
12: the 13 tables of order 16 are 1.7 GB, and by that count the near field at
`1e-12` is the same work at 12 and at 16.
"""
default_order(tol::Real) = clamp(2 * ceil(Int, 2 * log10(1 / tol) / 3 - 1e-9), 4, 16)
default_order(tol::Real, ::Val{D}) where {D} = D == 3 ? clamp(default_order(tol), 6, 12) : default_order(tol)

"""
    method_for_tolerance(M, kernel, tol) -> method
    method_tolerance(method) -> tol

The method of type `M` whose translation error on a volume density is below `tol`,
and the tolerance a given method delivers. Calibrated on the box code itself (the
far field alone, on a tree far finer than needed, against an exact solution;
`docs/boxcode.md`) and asserted in `test/test_boxcode.jl`: the error is at most
`10^(-0.55 - 0.2025·nequiv)` for `KernelIndependent`, `10^(-0.1 - 0.87·p)` for
`SquareKernelIndependent`, `10^(-0.05 - 0.755·p)` for `BlackBox` and
`10^(0.1 - 0.85·p)` for `CubeKernelIndependent{3}`.
"""
function method_for_tolerance(::Type{KernelIndependent}, K, tol::Real)
    n = 4 * cld(ceil(Int, (log10(1 / tol) - 0.55) / 0.2025 - 1e-9), 4)
    return KernelIndependent(K; nequiv=clamp(n, 8, 64))
end
function method_for_tolerance(::Type{CubeKernelIndependent{2}}, K, tol::Real)
    p = 2 * cld(ceil(Int, (log10(1 / tol) - 0.1) / 0.87 - 1e-9), 2)
    return CubeKernelIndependent{2}(K; p=clamp(p, 4, 16))
end
function method_for_tolerance(::Type{CubeKernelIndependent{3}}, K, tol::Real)
    p = 2 * cld(ceil(Int, (log10(1 / tol) + 0.1) / 0.85 - 1e-9), 2)
    return CubeKernelIndependent{3}(K; p=clamp(p, 4, 16))
end
function method_for_tolerance(::Type{BlackBox}, K, tol::Real)
    p = ceil(Int, (log10(1 / tol) - 0.05) / 0.755 - 1e-9)
    return BlackBox(K; p=clamp(p, 4, 18))
end
method_for_tolerance(M, K, tol::Real) =
    throw(ArgumentError("no tolerance calibration for $M: pass a method instance and `tol`"))
method_tolerance(m::KernelIndependent) = exp10(-0.55 - 0.2025 * m.nequiv)
method_tolerance(m::CubeKernelIndependent{2}) = exp10(-0.1 - 0.87 * m.p)
method_tolerance(m::CubeKernelIndependent{3}) = exp10(0.1 - 0.85 * m.p)
method_tolerance(m::BlackBox) = exp10(-0.05 - 0.755 * order(m))
method_tolerance(m::AbstractMethod) =
    throw(ArgumentError("no tolerance calibration for $(typeof(m).name.name): pass `tol`"))

# ---- refinement on the density ----

# the nodes of a box, f at them, and the level-wise refinement rule of `Tree(refine, …)`
@inline _box_center(origin::SVector{D,T}, W0::T, l::Int, cell::SVector{D,Int}) where {D,T} = _center(origin, cell, level_width(W0, l))
function _sample!(v::AbstractVector, f::Fn, xhat::Vector{SVector{D,T}}, c::SVector{D,T}, w::T) where {Fn,D,T}
    h = w / 2
    @inbounds for j in eachindex(xhat)
        v[j] = f(Tuple(c + h * xhat[j])...)
    end
    return v
end

# `Y = A·X` along dimension `d` of the q^D tensor `X` (coordinate 1 fastest): the tensor
# operators of the rule (values → coefficients, values → a child's values) cost
# D·q^(D+1) this way instead of q^(2D)
function _mode_apply!(Y::AbstractVector, A::AbstractMatrix, X::AbstractVector, q::Int, d::Int)
    s = q^(d - 1)
    block = s * q
    @inbounds for b in 0:block:length(X)-block, i in 1:q, j in 1:s
        acc = zero(eltype(Y))
        for k in 1:q
            acc += A[i, k] * X[b+(k-1)*s+j]
        end
        Y[b+(i-1)*s+j] = acc
    end
    return Y
end
# out = (A_D ⊗ … ⊗ A_1)·v, with `tmp` as scratch; `v` is left unchanged
function _tensor_apply!(out::AbstractVector, As::NTuple{D,<:AbstractMatrix}, v::AbstractVector, tmp::AbstractVector, q::Int) where {D}
    src = v
    for d in 1:D
        dst = isodd(D - d) ? tmp : out               # the last product lands in `out`
        _mode_apply!(dst, As[d], src, q, d)
        src = dst
    end
    return out
end

# The refinement rule of `Tree(refine, …)` for a density, in two passes over the same
# samples. A box is split while δ·w^D > tol·m, δ the larger of the tail of its
# Chebyshev coefficients (the last two shells) and the error of its interpolant at
# its children's nodes, and m = ∫_Ω |f|. The first pass has no m: it takes, on each
# level, the boxes accepted so far plus the level's boxes, each integrated on its
# children's nodes, and its last value, on boxes all accepted, is m. The second pass
# (`fixed`) repeats the decisions against that number, so that none of them rests on
# the integral of an unresolved box (a node on a narrow peak overestimates a coarse
# box's integral by the ratio of the areas, which would loosen the tolerance for
# everything accepted on that level).
#
# For a kernel homogeneous of degree a (`a` below; 0 for a log kernel) a unit density
# on a box of width w has a potential ∝ w^(D+a), and a mass μ within a box of width w
# one of size w^a·μ. So the box is split while δ·w^(D+a) > tol·m with
# m = max_B w_B^a ∫_B |f| over the boxes of the tree, the root included; for a = 0
# that is ∫_Ω |f|. The first pass takes the boxes accepted so far, the level's boxes
# and the root; its accepted boxes, summed into their ancestors, give m.
mutable struct DensityRule{D,T,Tf,Fn}
    const f::Fn
    const origin::SVector{D,T}
    const W0::T
    const q::Int
    const a::Int
    const tol::Float64
    const min_level::Int
    const max_level::Int
    const threaded::Bool
    const xhat::Vector{SVector{D,T}}
    const VI::Matrix{T}                   # nodal values → Chebyshev coefficients, 1D
    const A::Vector{Matrix{T}}            # 1D: a box's values → those at the nodes of its lower and upper half
    const tail::Vector{Bool}              # the coefficients of the last two shells
    const ω::Vector{T}
    const samples::Dict{Tuple{Int,SVector{D,Int}},Vector{Tf}}
    const err::Dict{Tuple{Int,SVector{D,Int}},T}      # δ of the boxes examined
    const done::Vector{Tuple{Int,SVector{D,Int},T}}   # first pass, a ≠ 0: the boxes accepted and their ∫|f|
    fixed::Bool
    mass::T
    accepted::T                           # first pass: ∫|f| over the boxes accepted so far
    peak::T                               # first pass: the largest w^a·∫_B|f| of those boxes
    unresolved::Int
end

function DensityRule(f::Fn, ::Type{Tf}, origin::SVector{D,T}, W0::T, q::Int, a::Int, tol::Float64,
                     min_level::Int, max_level::Int, threaded::Bool) where {Fn,Tf,D,T}
    VI = Matrix(chebyshev_vandermonde_inverse(q, T))
    x = chebyshev_points(q, T)
    A = [chebyshev_vandermonde(x ./ 2 .+ (b - T(0.5)), q) * VI for b in 0:1]
    tail = vec([any(>=(q - 1), Tuple(I)) for I in CartesianIndices(ntuple(_ -> q, Val(D)))])
    K = Tuple{Int,SVector{D,Int}}
    return DensityRule{D,T,Tf,Fn}(f, origin, W0, q, a, tol, min_level, max_level, threaded,
                                  chebyshev_tensor_nodes(Val(D), q, T), VI, A, tail, basis_integrals(Val(D), q, T),
                                  Dict{K,Vector{Tf}}(), Dict{K,T}(), Tuple{Int,SVector{D,Int},T}[], false, zero(T), zero(T),
                                  zero(T), 0)
end
# m of the first pass's accepted boxes (see above)
function _potential_mass(r::DensityRule{D,T}) where {D,T}
    r.a == 0 && return r.accepted
    box = Dict{Tuple{Int,SVector{D,Int}},T}()
    for (l, cell, μ) in r.done, k in 0:l-1
        key = (l - k, cell .>> k)
        box[key] = get(box, key, zero(T)) + μ
    end
    m = zero(T)
    for ((l, _), μ) in box
        m = max(m, level_width(r.W0, l)^r.a * μ)
    end
    return m
end

# f at the nodes of the listed boxes of level l and of their children, where not yet sampled
function _ensure_samples!(r::DensityRule{D,T,Tf}, l::Int, cells::Vector{SVector{D,Int}}) where {D,T,Tf}
    missing_keys = Tuple{Int,SVector{D,Int}}[]
    for c in cells
        haskey(r.samples, (l, c)) || push!(missing_keys, (l, c))
        for δ in child_offsets(Val(D))
            haskey(r.samples, (l + 1, 2 * c + δ)) || push!(missing_keys, (l + 1, 2 * c + δ))
        end
    end
    vals = Vector{Vector{Tf}}(undef, length(missing_keys))
    if r.threaded && length(missing_keys) > 1
        Threads.@threads :dynamic for ch in _chunks(length(missing_keys), 4 * Threads.nthreads())
            _sample_boxes!(vals, r, missing_keys, ch)
        end
    else
        _sample_boxes!(vals, r, missing_keys, eachindex(missing_keys))
    end
    for (k, v) in zip(missing_keys, vals)
        r.samples[k] = v
    end
    return nothing
end
function _sample_boxes!(vals, r::DensityRule{D,T,Tf}, keys, which) where {D,T,Tf}
    for i in which
        l, cell = keys[i]
        vals[i] = _sample!(Vector{Tf}(undef, length(r.xhat)), r.f, r.xhat, _box_center(r.origin, r.W0, l, cell),
                           level_width(r.W0, l))
    end
    return nothing
end

function (r::DensityRule{D,T,Tf})(l::Int, cells::Vector{SVector{D,Int}}) where {D,T,Tf}
    n = length(cells)
    nq = length(r.xhat)
    offs = child_offsets(Val(D))
    wD = level_width(r.W0, l)^D
    wa = level_width(r.W0, l)^r.a
    _ensure_samples!(r, l, cells)
    m = Vector{T}(undef, n)                  # ∫_B |f| of each box, on its children's nodes
    for c in 1:n
        s = zero(T)
        for δ in offs
            s += _abs_mean(r.ω, r.samples[(l + 1, 2 * cells[c] + δ)])
        end
        m[c] = s * wD / (1 << D)
    end
    mass = r.fixed ? r.mass : max(r.peak, wa * maximum(m), r.W0^r.a * (r.accepted + sum(m)))
    which = Int[]
    out = Vector{Tf}(undef, nq)
    tmp = Vector{Tf}(undef, nq)
    for c in 1:n
        split = l < r.min_level
        if !split
            δ = get!(r.err, (l, cells[c])) do
                V = r.samples[(l, cells[c])]
                e = zero(T)
                _tensor_apply!(out, ntuple(_ -> r.VI, Val(D)), V, tmp, r.q)
                @inbounds for j in 1:nq
                    r.tail[j] && (e = max(e, abs(out[j])))
                end
                for δk in offs
                    Vc = r.samples[(l + 1, 2 * cells[c] + δk)]
                    _tensor_apply!(out, ntuple(d -> r.A[δk[d]+1], Val(D)), V, tmp, r.q)
                    @inbounds for j in 1:nq
                        e = max(e, abs(out[j] - Vc[j]))
                    end
                end
                e
            end
            split = !(δ * wD * wa <= r.tol * mass)       # a NaN in f splits, down to max_level
            if split && l >= r.max_level
                r.unresolved += 1
                split = false
            end
        end
        if split
            push!(which, c)
        elseif !r.fixed
            r.accepted += m[c]
            r.peak = max(r.peak, wa * m[c])
            r.a == 0 || push!(r.done, (l, cells[c], m[c]))
        end
    end
    r.fixed || (r.mass = mass)
    return which
end
@inline function _abs_mean(ω::AbstractVector, v::AbstractVector)
    s = zero(eltype(ω))
    @inbounds for j in eachindex(ω, v)
        s += ω[j] * abs(v[j])
    end
    return s
end

# ---- the plan ----

function BoxCode(K, f; bbox, tol::Real=1e-6, method=length(bbox[1]) == 3 ? CubeKernelIndependent{3} : KernelIndependent,
                 kwargs...)
    return BoxCode(method_for_tolerance(method, K, tol), f; bbox=bbox, tol=tol, kwargs...)
end
function BoxCode(m::AbstractMethod, f; bbox, tol::Real=method_tolerance(m),
                 order::Integer=default_order(tol, Val(dimension(m))),
                 min_level::Integer=3, max_level::Integer=20, threaded::Bool=false)
    D = dimension(m)
    K = near_kernel(m)
    T = floattype(K)
    wpow, _ = table_scaling(K, Val(D))       # throws for a kernel without tables, before any evaluation of f
    500 * eps(T) <= tol < 1 || throw(ArgumentError("tol must lie in [$(500 * eps(T)), 1) for $T kernels"))
    1 <= min_level <= max_level || throw(ArgumentError("expected 1 ≤ min_level ≤ max_level"))
    origin, W = SVector{D,T}(bbox[1]), T(bbox[2])
    W > 0 || throw(ArgumentError("box width must be positive"))
    Tf = promote_type(T, typeof(f(Tuple(origin .+ W / 2)...)))
    Tf <: Number || throw(ArgumentError("the density must be scalar valued"))
    rule = DensityRule(f, Tf, origin, W, Int(order), wpow - D, Float64(tol), Int(min_level), Int(max_level), threaded)
    # first pass: the levels of the rule alone, for ∫|f|; second pass: the tree, against it
    cells = [zero(SVector{D,Int})]
    l = 1
    while true
        which = rule(l, cells)
        isempty(which) && break
        cells = [2 * cells[c] + δ for c in which for δ in child_offsets(Val(D))]
        l += 1
    end
    rule.mass = _potential_mass(rule)
    rule.fixed = true
    rule.unresolved = 0
    tree = Tree(rule, origin, W; max_levels=max_level)
    # the leaves the rule did not sample are the children of restriction splits
    lv = [i for i in 1:nnodes(tree) if tree.leaf[i]]
    density = Matrix{Tf}(undef, length(rule.xhat), length(lv))
    for (c, i) in enumerate(lv)
        l = tree.level[i]
        v = get(rule.samples, (l, tree.cell[i]), nothing)
        if v === nothing
            _sample!(view(density, :, c), f, rule.xhat, center(tree, i), width(tree, l))
        else
            density[:, c] .= v
        end
    end
    rule.unresolved > 0 &&
        @warn "BoxCode: $(rule.unresolved) boxes at max_level = $max_level do not meet the tolerance"
    return _boxcode(m, tree, Int(order), density, Float64(tol), rule.mass, rule.unresolved)
end

# the plan of a given tree (built by `Tree(refine, origin, W0)`) and the densities of its leaves
function _boxcode(m::AbstractMethod, tree::Tree{D,T}, q::Int, density::Matrix{Tf}, tol::Float64, mass::Real,
                  unresolved::Int) where {D,T,Tf}
    D == dimension(m) || throw(ArgumentError("a $(D)-dimensional tree with a $(dimension(m))-dimensional method"))
    all(tree.has_source) || throw(ArgumentError("the tree of a box code is built by `Tree(refine, origin, W0)`"))
    K = near_kernel(m)
    L = nlevels(tree)
    nc = 1 << D
    ncol = 3^D
    cache = OperatorCache(m)
    _, _, e0 = fit_box!(cache, tree.origin, tree.origin .+ tree.W0, (tree.origin, tree.W0))
    ops = [get_operators!(cache, e0 + 1 - l) for l in 1:L]
    s2m_nodes = [[i for i in tree.level_range[l] if !has_children(tree, i)] for l in 1:L]
    leaf_nodes = [[i for i in tree.level_range[l] if tree.leaf[i]] for l in 1:L]
    fmm = FMM(m, tree, cache, ops, s2m_nodes, leaf_nodes)
    leaves = reduce(vcat, leaf_nodes)
    size(density) == (q^D, length(leaves)) || throw(DimensionMismatch("expected $(q^D) × $(length(leaves)) densities"))
    leaf_column = zeros(Int, nnodes(tree))
    leaf_column[leaves] .= 1:length(leaves)
    ends = cumsum(length.(leaf_nodes))
    level_columns = [ends[l]-length(leaf_nodes[l])+1:ends[l] for l in 1:L]
    xhat = chebyshev_tensor_nodes(Val(D), q, T)
    O = operator_eltype(m)
    # the S2M of level 3 serves the finer levels where it scales with the width (_s2m_degree)
    a = _s2m_degree(m)
    S2M = [l == 3 || (l > 3 && a === nothing) ? _volume_s2m(m, ops[l], q, width(tree, l), Val(D)) : Matrix{O}(undef, 0, 0) for l in 1:L]
    if a !== nothing
        for l in 4:L
            S2M[l] = (width(tree, l) / width(tree, 3))^(D + a) .* S2M[3]
        end
    end
    L2T = [l >= 3 ? _volume_l2t(m, ops[l], xhat, width(tree, l)) : Matrix{O}(undef, 0, 0) for l in 1:L]
    P = reduce(vcat, [prolongation(Val(D), q, k, T) for k in 1:nc])
    ghosted = [[i for i in leaf_nodes[l] if has_children(tree, i)] for l in 1:L]
    wpow, clog = table_scaling(K, Val(D))
    nt = near_tables(K, Val(D), q)
    # In two dimensions every table in full: the gather and the add are then loops over
    # whole columns, half the cost of the permuted ones, and with the product of q² × q²
    # tables they are what the near field takes (by class it was up to 40% slower from
    # order 4 to 16); the 41 tables of order 16 are 22 MB. In three the 13 classes: 235
    # tables do not fit, and the product is all there is.
    D == 2 && (nt = expand_tables(nt))
    # the potential of the unit density on the unit box
    ghat = maximum(abs, sum(nt.reps[nt.class[self_colleague_slot(Val(D))]]; dims=2))
    near = Vector{Vector{NearList}}(undef, L)
    for l in 1:L
        lists = [NearList(Int[], Int[], Int[]) for _ in nt.reps]
        for B in leaf_nodes[l], k in 1:ncol
            C = tree.colleagues[k, B]
            C == 0 && continue
            if tree.leaf[C] || tree.ghost[C]             # a density of its own on this level
                _push_pair!(lists, nt, k, leaf_column[B], C)
            else                                         # refined: its children are leaves (2:1 balance on colleagues)
                cf = tree.child_first[C]
                for j in 1:nc
                    tree.leaf[cf+j-1] || error("a child of a leaf's colleague is not a leaf")
                    _push_pair!(lists, nt, ncol + (j - 1) * ncol + k, leaf_column[B], cf + j - 1)
                end
            end
        end
        near[l] = lists
    end
    return BoxCode{D,T,Tf,O,typeof(fmm)}(q, tol, T(ghat * mass), unresolved, fmm, xhat,
                                         Matrix(chebyshev_vandermonde_inverse(q, T)), leaves, leaf_column, level_columns,
                                         density, S2M, L2T, P, ghosted, NearTables{T}(nt), basis_integrals(Val(D), q, T),
                                         wpow, T(clog), near)
end
function _push_pair!(lists::Vector{NearList}, nt::NearTables, t::Int, tgt::Int, src::Int)
    nl = lists[nt.class[t]]
    push!(nl.tgt, tgt); push!(nl.src, src); push!(nl.perm, nt.perm[t])
    return nothing
end

# The degree `a` of the kernel when the volume S2M of every width is a multiple of that
# of one, as `w^(D+a)`; `nothing` when it is not. A kernel-independent method's partial
# multipole is the kernel from the source to the check surface, and the surface scales
# with the box (`rescale`): for a homogeneous kernel every entry is as `w^a`, and the
# volume element as `w^D`. Other methods' multipoles scale otherwise, and theirs are
# computed per width.
_s2m_degree(m::AbstractKernelIndependent) = homogeneity(m.kernel)
_s2m_degree(m::AbstractMethod) = nothing

# The volume S2M of one width: the method's point S2M of a Gauss–Legendre rule on
# the box against each basis function. The integrand (a polynomial times the field
# on the check surface, at least 0.4 widths away for every method) is smooth and the
# rule, with 24 points more than the order per direction, exact to rounding. S2M is
# linear in the densities, so it is taken once per quadrature node with a unit
# charge and multiplied by the weighted basis values, one direction at a time.
function _volume_s2m(m::AbstractMethod, ops, q::Int, w::T, ::Val{D}) where {T,D}
    ng = q + 24
    gx, gw = _gauss_legendre01(ng)
    t = T.(2 .* gx .- 1)
    Lb = Diagonal(T.(gw)) * (chebyshev_vandermonde(t, q) * chebyshev_vandermonde_inverse(q, T))   # weight·ℓ_j(t_g)
    ys = vec([SVector{D,T}(ntuple(d -> w / 2 * t[I[d]], Val(D))) for I in CartesianIndices(ntuple(_ -> ng, Val(D)))])
    E = zeros(operator_eltype(m), partial_multipole_length(m), ng^D)
    unit = [one(T)]
    for g in eachindex(ys)
        s2m_accumulate!(view(E, :, g), m, ops, view(ys, g:g), unit, zero(SVector{D,T}))
    end
    # the columns of E are a tensor over the rule's points, coordinate 1 fastest: the last
    # direction is contracted and moved to the front, D times
    Lb = Matrix{eltype(E)}(Lb)
    for _ in 1:D
        n = size(E, 2) ÷ ng
        A = reshape(reshape(E, :, ng) * Lb, size(E, 1), n, q)
        E = reshape(permutedims(A, (1, 3, 2)), size(E, 1), q * n)
    end
    return w^D .* E
end
# the volume L2T of one width: the method's `l2t` of each basis vector of the local expansion at the nodes
function _volume_l2t(m::AbstractMethod, ops, xhat::Vector{SVector{D,T}}, w::T) where {D,T}
    O = operator_eltype(m)
    nl = local_length(m)
    A = Matrix{O}(undef, length(xhat), nl)
    e = zeros(O, nl)
    for k in 1:nl
        e[k] = one(O)
        for i in eachindex(xhat)
            A[i, k] = l2t(m, ops, e, xhat[i] * (w / 2), Potential())
        end
        e[k] = zero(O)
    end
    return A
end
# A kernel-independent method's local expansion is a density on the equivalent surface:
# the column of point `k` and component `b` is the kernel from that point, column `b`,
# without the sum over the surface that `l2t` takes for each unit vector.
function _volume_l2t(m::AbstractKernelIndependent, ops, xhat::Vector{SVector{D,T}}, w::T) where {D,T}
    K = m.kernel
    ys = ops.extra.ysoa
    N = size(ys, 1)
    C = ncomp(K, Val(D))
    n = length(xhat)
    A = Matrix{operator_eltype(m)}(undef, C * n, C * N)
    for k in 1:N, i in eachindex(xhat)
        v = K(_row(ys, k, Val(D)), xhat[i] * (w / 2))
        for b in 1:C, a in 1:C
            A[(a-1)*n+i, (b-1)*N+k] = v[a, b]
        end
    end
    return A
end

"""
    box_nodes(bc) -> order^D × nleaves Matrix{SVector}

The nodes of the leaves: column `c` belongs to node `bc.leaves[c]`.
"""
function box_nodes(bc::BoxCode{D,T}) where {D,T}
    tree = bc.fmm.tree
    X = Matrix{SVector{D,T}}(undef, length(bc.xhat), length(bc.leaves))
    for (c, i) in enumerate(bc.leaves)
        ctr = center(tree, i)
        h = width(tree, tree.level[i]) / 2
        for j in eachindex(bc.xhat)
            X[j, c] = ctr + h * bc.xhat[j]
        end
    end
    return X
end

# ---- the application ----

"""
    BoxWorkspace(bc, S=eltype(bc.density))

The expansions and buffers of one application of `bc` to densities of eltype `S`
(real, complex or dual numbers). One per concurrent application.
"""
struct BoxWorkspace{S,ST}
    state::ST
    F::Matrix{S}         # densities by node: the leaves' and the ghosts'
    G::Matrix{S}         # gathered columns: the boxes of one product
    R::Matrix{S}         # products
end
# The boxes per product. The near field's products are read back at once, by loops
# that cost as much as the products themselves in two dimensions: 2^20 numbers a
# product (8 MB of Float64) keeps them in cache, and at least 8 boxes per node keeps
# the products long enough for BLAS (measured: within 5% of the best from order 4
# to 16 in 2D, 15% better than 1024 boxes at order 8 in 3D). `rows` is the longest
# column of the buffers, which stay within 2^24 numbers.
_box_chunk(nq::Int, rows::Int, n::Int) = max(1, min(n, max((1 << 20) ÷ nq, 8nq), max(64, (1 << 24) ÷ rows)))
function BoxWorkspace(bc::BoxCode{D,T}, ::Type{Tf}=eltype(bc.density)) where {D,T,Tf}
    f = bc.fmm
    m = f.method
    S = promote_type(operator_eltype(m), T, Tf)
    state = FMMState(f, S, T, (Tf,))
    nq = length(bc.xhat)
    rows = max(nq << D, partial_multipole_length(m))
    longest = max(maximum(length, f.tree.level_range), maximum(nl -> length(nl.tgt), Iterators.flatten(bc.near)))
    ncols = _box_chunk(nq, rows, longest)
    return BoxWorkspace{S,typeof(state)}(state, Matrix{S}(undef, nq, nnodes(f.tree)),
                                         Matrix{S}(undef, max(nq, local_length(m)), ncols),
                                         Matrix{S}(undef, rows, ncols))
end

function _gather_columns!(G::AbstractMatrix, A::AbstractMatrix, cols::AbstractVector{Int})
    nr = size(G, 1)
    @inbounds for (c, i) in enumerate(cols)
        @simd for k in 1:nr
            G[k, c] = A[k, i]
        end
    end
    return G
end
# the pieces of 1:n of at most nb
@inline _pieces(n::Int, nb::Int) = (lo:min(lo + nb - 1, n) for lo in 1:nb:n)

# the densities by node: the leaves' as given, the ghosts' by restriction of their parent's
function _set_densities!(ws::BoxWorkspace, bc::BoxCode{D}, fv::AbstractMatrix) where {D}
    F = ws.F
    nq = size(F, 1)
    nc = 1 << D
    tree = bc.fmm.tree
    @inbounds for (c, i) in enumerate(bc.leaves)
        @simd for k in 1:nq
            F[k, i] = fv[k, c]
        end
    end
    for xl in bc.ghosted, ch in _pieces(length(xl), size(ws.G, 2))
        n = length(ch)
        G = _gather_columns!(view(ws.G, 1:nq, 1:n), F, view(xl, ch))
        R = view(ws.R, 1:nc*nq, 1:n)
        mul!(R, bc.P, G)
        @inbounds for (c, i) in enumerate(view(xl, ch))
            cf = tree.child_first[i]
            for k in 0:nc-1
                @simd for j in 1:nq
                    F[j, cf+k] = R[k*nq+j, c]
                end
            end
        end
    end
    return F
end

# the leaf step of the upward pass: the partial multipoles of a level's childless nodes, one product
struct VolumeS2M{B,W}
    bc::B
    ws::W
end
function (v::VolumeS2M)(pM::AbstractMatrix, state::FMMState, f::FMM, l::Int)
    nodes = f.s2m_nodes[l]
    ws = v.ws
    pml = size(pM, 1)
    off = first(f.tree.level_range[l]) - 1
    for ch in _pieces(length(nodes), size(ws.G, 2))
        n = length(ch)
        G = _gather_columns!(view(ws.G, 1:size(ws.F, 1), 1:n), ws.F, view(nodes, ch))
        R = view(ws.R, 1:pml, 1:n)
        mul!(R, v.bc.S2M[l], G)
        @inbounds for (c, i) in enumerate(view(nodes, ch))
            @simd for k in 1:pml
                pM[k, i-off] = R[k, c]
            end
        end
    end
    return pM
end

# the far field at the leaves' nodes (the leaves of levels 1 and 2 have none)
function _far!(u::AbstractMatrix, bc::BoxCode, ws::BoxWorkspace)
    f = bc.fmm
    Lc = ws.state.locals
    Nl = size(Lc, 1)
    for l in 1:nlevels(f)
        cols = bc.level_columns[l]
        n = length(cols)
        n == 0 && continue
        if l < 3
            fill!(view(u, :, cols), zero(eltype(u)))
            continue
        end
        for ch in _pieces(n, size(ws.G, 2))
            G = _gather_columns!(view(ws.G, 1:Nl, 1:length(ch)), Lc, view(f.leaf_nodes[l], ch))
            mul!(view(u, :, cols[ch]), bc.L2T[l], G)
        end
    end
    return u
end

# The near field: per level and class of tables, gather the sources' densities, one
# product, add to the targets. With tables by symmetry class (`NearTables`) the
# densities are gathered through the pairs' node permutations and the products added
# through the same permutations, read through their inverses, so that both loops
# store in order. The table of width w is w^p·(T̂ + C·log(w)·1ωᵀ) for the unit table
# T̂ (`table_scaling`), ω the integrals of the source box's basis, which the
# permutations leave as they are: the second term is a number per column.
function _near!(u::AbstractMatrix, bc::BoxCode{D,T}, ws::BoxWorkspace) where {D,T}
    tree = bc.fmm.tree
    nt = bc.tables
    nq = size(ws.F, 1)
    for l in 1:nlevels(tree)
        w = width(tree, l)
        α = w^bc.wpow
        lw = bc.clog * log(w)
        lists = bc.near[l]
        for cl in eachindex(lists)
            nl = lists[cl]
            β = nt.fine[cl] ? lw / (1 << D) : lw         # the source box's volume in units of the target's
            for ch in _pieces(length(nl.tgt), size(ws.G, 2))
                n = length(ch)
                G = view(ws.G, 1:nq, 1:n)
                R = view(ws.R, 1:nq, 1:n)
                if nt.permuted
                    _near_gather!(G, ws.F, view(nl.src, ch), nt.nodes, view(nl.perm, ch))
                    mul!(R, nt.reps[cl], G)
                    _near_add!(u, R, G, view(nl.tgt, ch), nt.invnodes, view(nl.perm, ch), bc.ω, α, β)
                else
                    _gather_columns!(G, ws.F, view(nl.src, ch))
                    mul!(R, nt.reps[cl], G)
                    _near_add!(u, R, G, view(nl.tgt, ch), bc.ω, α, β)
                end
            end
        end
    end
    return u
end
function _near_gather!(G::AbstractMatrix, F::AbstractMatrix, src::AbstractVector{Int}, nodes::Matrix{Int},
                       perm::AbstractVector{Int})
    nq = size(G, 1)
    @inbounds for (c, i) in enumerate(src)
        p = perm[c]
        @simd for k in 1:nq
            G[k, c] = F[nodes[k, p], i]
        end
    end
    return G
end
function _near_add!(u::AbstractMatrix, R::AbstractMatrix, G::AbstractMatrix, tgt::AbstractVector{Int}, ω::Vector, α, β)
    nq = size(R, 1)
    @inbounds for (c, j) in enumerate(tgt)
        s = zero(eltype(G))
        if !iszero(β)
            @simd for k in 1:nq
                s += ω[k] * G[k, c]
            end
            s *= β
        end
        @simd for k in 1:nq
            u[k, j] += α * (R[k, c] + s)
        end
    end
    return u
end
function _near_add!(u::AbstractMatrix, R::AbstractMatrix, G::AbstractMatrix, tgt::AbstractVector{Int}, invnodes::Matrix{Int},
                    perm::AbstractVector{Int}, ω::Vector, α, β)
    nq = size(R, 1)
    @inbounds for (c, j) in enumerate(tgt)
        p = perm[c]
        s = zero(eltype(G))
        if !iszero(β)
            @simd for k in 1:nq
                s += ω[k] * G[k, c]
            end
            s *= β
        end
        @simd for k in 1:nq
            u[k, j] += α * (R[invnodes[k, p], c] + s)
        end
    end
    return u
end

"""
    volume_potential!(u, bc, fv=bc.density, ws=BoxWorkspace(bc, eltype(fv)))

`u[j, c]` = the volume potential at node `j` of leaf `c` (`box_nodes`) of the
density with values `fv` at those nodes. With a workspace, allocation free.
"""
function volume_potential!(u::AbstractMatrix, bc::BoxCode, fv::AbstractMatrix=bc.density,
                           ws::BoxWorkspace=BoxWorkspace(bc, eltype(fv)))
    sz = (length(bc.xhat), length(bc.leaves))
    size(u) == sz == size(fv) || throw(DimensionMismatch("expected $(sz[1]) × $(sz[2]) densities and potentials"))
    _set_densities!(ws, bc, fv)
    upward_pass!(ws.state, bc.fmm, VolumeS2M(bc, ws))
    downward_pass!(ws.state, bc.fmm)
    _far!(u, bc, ws)
    _near!(u, bc, ws)
    return u
end

"""
    volume_potential(bc, fv=bc.density) -> order^D × nleaves matrix
"""
function volume_potential(bc::BoxCode, fv::AbstractMatrix=bc.density)
    ws = BoxWorkspace(bc, eltype(fv))
    u = Matrix{eltype(ws.F)}(undef, length(bc.xhat), length(bc.leaves))
    return volume_potential!(u, bc, fv, ws)
end

# ---- the leaf interpolant ----

"""
    evaluate!(out, bc::BoxCode, u, targets)
    evaluate(bc::BoxCode, u, targets)

The values at `targets` (anywhere in the box) of the piecewise polynomial with the
nodal values `u` (`order^D × nleaves`, as `volume_potential` returns): the tensor
Chebyshev interpolant of the leaf holding each target. For a potential this is
accurate to the order of the leaves, not to rounding.
"""
function evaluate!(out::AbstractVector, bc::BoxCode{D}, u::AbstractMatrix, targets) where {D}
    ts = as_svectors(Val(D), targets)
    length(out) == length(ts) || throw(DimensionMismatch("out and targets differ in length"))
    size(u) == (length(bc.xhat), length(bc.leaves)) || throw(DimensionMismatch("u is not a field on the leaves' nodes"))
    nodes = locate(bc.fmm.tree, ts)
    Threads.@threads :dynamic for ch in _chunks(length(ts), 4 * Threads.nthreads())
        _interpolate!(out, bc, u, ts, nodes, ch)
    end
    return out
end
function evaluate(bc::BoxCode{D,T}, u::AbstractMatrix, targets) where {D,T}
    ts = as_svectors(Val(D), targets)
    out = Vector{promote_type(eltype(u), T, eltype(eltype(ts)))}(undef, length(ts))
    return evaluate!(out, bc, u, ts)
end
function _interpolate!(out, bc::BoxCode{D,T}, u, ts::AbstractVector{SVector{D,Tx}}, nodes, ch) where {D,T,Tx}
    q = bc.order
    tree = bc.fmm.tree
    tv = Vector{promote_type(T, Tx)}(undef, q)
    B = Matrix{promote_type(T, Tx)}(undef, q, D)        # the 1D Lagrange bases at the target
    @inbounds for j in ch
        i = nodes[j]
        xr = (ts[j] - center(tree, i)) * (2 / width(tree, tree.level[i]))
        for d in 1:D
            tv[1] = one(eltype(tv))
            q >= 2 && (tv[2] = xr[d])
            for n in 3:q
                tv[n] = 2 * xr[d] * tv[n-1] - tv[n-2]
            end
            for k in 1:q
                s = zero(eltype(tv))
                for a in 1:q
                    s += bc.VI[a, k] * tv[a]
                end
                B[k, d] = s
            end
        end
        c = bc.leaf_column[i]
        acc = zero(promote_type(eltype(u), eltype(B)))
        for (k, I) in enumerate(CartesianIndices(ntuple(_ -> q, Val(D))))
            acc += u[k, c] * prod(ntuple(d -> B[I[d], d], Val(D)))
        end
        out[j] = acc
    end
    return nothing
end
