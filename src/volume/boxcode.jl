# The box code: the volume potential u(x) = ∫_Ω K(y, x) f(y) dy of a density on a
# square or a cube Ω, on the tree of a refinement rule without ghosts and with the
# package's translation passes. See docs/boxcode.md.
#
# A leaf carries the values of f at its q^D tensor nodes, Gauss–Legendre or
# first-kind Chebyshev (`leaf_points`). Every operation
# on a leaf is then a fixed matrix applied to a column of q^D values (C·q^D for a
# kernel of C components, the Stokeslet: component major, as the tables):
#   S2M      the method's own point `s2m_accumulate!` integrated against the basis
#            functions by a Gauss–Legendre rule of the box, once per width, with
#            the level's check-to-multipole map folded in: nodal values → multipole
#   L2T      the method's own `l2t` at the nodes, once per width
#   near     a table per relative position of the source box (tables.jl): the 3^D
#            colleague slots for a leaf on the target's level, the 2^D children of
#            each refined colleague, and the leaves among the colleagues of the
#            target's parent (twice its width); in three dimensions one table per
#            symmetry class of positions, applied through the node permutation of
#            each pair
# and M2M, M2L and L2L are the passes of fmm.jl, unchanged.
#
# With `degree = n` a box's density and its potential are instead its Chebyshev
# coefficients of total degree ≤ n (`coefficient_set`): the leaves' values in by one
# product (`A`), every operator above multiplied by `A` on its output and by `V` on
# its input (tables.jl), and the potentials out by one product (`V`). The near
# field's products shrink from q^D to |S| on both sides.

struct NearList
    tgt::Vector{Int}     # columns of the target leaves
    src::Vector{Int}     # source nodes
    perm::Vector{Int}    # the node permutation of each pair, a column of the tables' `nodes`
end

"""
    BoxCode(kernel, f; bbox, tol=1e-6, method=KernelIndependent, order, nodes=:legendre, degree=nothing, refine_tol, min_level=3, max_level=20, threaded=false)
    BoxCode(method::AbstractMethod, f; bbox, order, nodes=:legendre, degree=nothing, tol, refine_tol, min_level=3, max_level=20, threaded=false)
    BoxCode(kernel, f; bbox, tol=1e-6, plan, ...)
    BoxCode(plan::BoxPlan)

A box code for the volume potential `u(x) = ∫_Ω K(y, x) f(y) dy` on the square or
cube `Ω = bbox = (origin, width)`, of the callable density `f(x, y)` or
`f(x, y, z)`. The tree is refined on `f`; a leaf holds `f` on a tensor grid of
`order` points per direction, Gauss–Legendre points (`nodes = :legendre`, the
default) or first-kind Chebyshev points (`:chebyshev`). The kernel has a scaling
law: `log_scaling` in two dimensions (`Laplace2D`, `Stokeslet2D`), homogeneous of
degree -1 in three (`Laplace3D`, `Stokeslet3D`). For a Stokeslet `f` returns the
`D` components of the force density (an `SVector` or a tuple) and `u` is the
velocity; the densities and potentials of a leaf are then columns of `D·order^D`
numbers, component major (rows `1:order^D` the first component at the leaf's
nodes). `method` defaults to `KernelIndependent` in two dimensions and to
`CubeKernelIndependent{3}` in three.

`tol` is the accuracy asked of `u`: the error is aimed at `tol·scale`, with `scale`
(a field of the result) an a priori size of the potential, `ĝ·m`, `ĝ` the potential
of a unit density on the unit box and `m = ∫_Ω |f|` in two dimensions, the largest
`∫_B |f| / w_B` over the boxes `B` of the tree in three (the potential of a mass at
its own distance). From `tol` follow the order (`default_order`), the parameters of
a `method` given as a type (`method_for_tolerance`: `KernelIndependent`,
`SquareKernelIndependent` or `BlackBox`, `CubeKernelIndependent{3}`), and the
refinement: a box of width `w` is split while `δ·w² > c·tol·m`, `δ` the larger of
the tail of its Chebyshev coefficients and the error of its interpolant at its
children's nodes (so a narrow feature may be resolved less finely in `f` than a
broad one of the same weight in `u`); `c = √10` in two dimensions and 10 in three,
the room the tree's error leaves below that bound (`_refinement_slack`). Given a
method instance instead, `tol` defaults to what that method delivers
(`method_tolerance`), and `order` to the order for that `tol`. `refine_tol` sets
`c·tol` directly: the tree of another tolerance, with this one's `tol`, order and
method.

`nodes`: with Gauss–Legendre nodes the moments of a leaf's interpolant are Gauss sums
of `f`, which the far field sees, so the potential is more accurate on the same tree
(up to 2.3 times in 3D and 15 on a single smooth Gaussian, more on uniform 2D trees:
`docs/notes/volume_benchmarks.md`) at the same cost; the tables, the refinement and the coefficients are the same Chebyshev ones
either way.

`degree`: with an integer `n`, the near field and the translations' leaf operators
work on each leaf's Chebyshev coefficients of total degree ≤ `n` (and `<
order` in each variable) instead of its `order^D` values: the density is projected
onto those polynomials on the way in and the potential on the way out, so the
result is that projection of the tensor box code's on the projected density. The
near field's products shrink from `order^D` to that many coefficients on both sides.
`nothing`, the default, keeps the tensor basis. The interface is the same either way:
values at the nodes in and out.

`plan`: `:rule` (the default) takes the order, the method and the refinement from
`tol` as above; `:estimate` lets `plan_boxcode` choose them, with its other keywords
(`Laplace3D()` alone), and a `BoxPlan` of this kernel, `f`, `bbox` and `tol` is
built as planned (`BoxCode(plan)`). A planned box code takes no `method`, `order`,
`degree`, `refine_tol` or `nodes`.

`min_level`: boxes above that level are always split; a feature of `f` that falls
between the nodes of every box examined is not seen by any tolerance, and this is
the guard against it. At `max_level` refinement stops; `unresolved` counts the
leaves left above the tolerance there. `threaded` evaluates `f` on Julia threads.

    x = box_nodes(bc)                    # order^D × nleaves nodes
    u = volume_potential(bc)             # the potential at those nodes: ncomp·order^D × nleaves
    volume_potential!(u, bc, fv, ws)     # another density on the same tree, in place
    evaluate(bc, u, targets)             # the leaf interpolant of u at any points of the box
"""
struct BoxCode{D,T,Tf,O,FM<:FMM{D,T}}
    order::Int
    ncomp::Int                            # components of the density and of the potential
    tol::Float64
    scale::T
    unresolved::Int
    fmm::FM
    nodes::Symbol                         # the leaves' nodes, :legendre or :chebyshev (`leaf_points`)
    xhat::Vector{SVector{D,T}}            # the nodes of the reference box [-1, 1]^D
    VI::Matrix{T}                         # nodal values → Chebyshev coefficients, 1D
    leaves::Vector{Int}                   # the real leaves in node order (so by level)
    leaf_column::Vector{Int}              # node → its column, 0 for the others
    level_columns::Vector{UnitRange{Int}} # the columns of each level's leaves
    density::Matrix{Tf}                   # f at the leaves' nodes, as sampled by the refinement
    S2M::Vector{Matrix{O}}                # per level: nodal density → multipole
    L2T::Vector{Matrix{O}}                # per level: local expansion → nodal potential
    tables::NearTables{T}                 # unit width: in full in two dimensions, by class in three
    ω::Vector{T}                          # ∫ ℓ_j over the unit box
    wpow::Int                             # the table of width w: w^wpow·(T̂ + clog·log(w)·1ωᵀ) (`table_scaling`)
    clog::T
    wcol::Vector{T}                       # per leaf column: w^wpow
    lcol::Vector{T}                       # per leaf column: clog·log(w)
    near::Vector{NearList}                # per class of tables, the leaves of all levels
    degree::Union{Nothing,Int}            # the coefficients of total degree ≤ degree, or the values (nothing)
    A::Matrix{T}                          # with a degree: the values → the coefficients, per component (else 0 × 0)
    V::Matrix{T}                          # the coefficients → the values
end

Base.show(io::IO, bc::BoxCode) = print(io, "BoxCode(order ", bc.order, bc.nodes === :legendre ? "" : ", $(bc.nodes) nodes",
                                       bc.degree === nothing ? "" : ", degree $(bc.degree)",
                                       ", tol ", bc.tol, ", ", length(bc.leaves), " leaves, ", bc.fmm, ")")

# ---- what a tolerance asks of the order and of the method ----

"""
    default_order(tol)
    default_order(tol, Val(D))

The leaf order for a tolerance. Any order reaches any tolerance by refining; this is
the one that does it with the least work, measured (`docs/boxcode.md`,
`docs/notes/volume_benchmarks.md`). With `s = 2·⌈(2/3)·log₁₀(1/tol)⌉`:

- two dimensions (`default_order(tol)`): `s + 4` within 8:16 (8, 12, 16, 16 at `1e-3`,
  `1e-6`, `1e-9`, `1e-12`), above the fewest unknowns (near `s`): twice as fast as
  `s` from `1e-2` to `1e-6`, the same to 1.3 times beyond.
- three dimensions: `s` within 6:12. At least 6, where the translations cost so much
  more per leaf than 4³ nodes that fewer leaves pay (twice to three times faster at
  `1e-2` and `1e-3`), and at most 12: the 13 tables of order 16 are 1.7 GB, and by
  that count the near field at `1e-12` is the same work at 12 and at 16.
"""
default_order(tol::Real) = default_order(tol, Val(2))
default_order(tol::Real, ::Val{D}) where {D} = D == 3 ? clamp(_order_steps(tol), 6, 12) : clamp(_order_steps(tol) + 4, 8, 16)
_order_steps(tol::Real) = 2 * ceil(Int, 2 * log10(1 / tol) / 3 - 1e-9)

# The refinement's tolerance is c·tol, c the room the tree's error leaves below the
# criterion's bound (`docs/notes/volume_benchmarks.md`). In three dimensions it is
# wide: over the calibration problems (six densities, Laplace and Stokeslet, tol 1e-2
# … 1e-8, orders 5 … 12) the largest error from the tree alone was 0.1 of the rule's
# tolerance, so the far field's floor at the calibrated p sets the error, and no plan
# went over tol with c up to 31.6 (some did at 100); c = 10 keeps the tree's share at
# most tol in the worst case seen. In two dimensions it is narrow: over the same kind
# of problems (tol 1e-2 … 1e-12, orders 4 … 16, both circle and square methods) no
# plan went over tol at c = √10, and the sixty Gaussians did at 10 (by 1.5, at 1e-2
# to 1e-3, the tree's error: a larger p does not lower it).
_refinement_slack(::Val{D}) where {D} = D == 3 ? 10.0 : sqrt(10.0)
# the least compression cutoff of a black box box code, times its tol (`_boxcode`)
const _BB_CUT = 0.3

"""
    method_for_tolerance(M, kernel, tol) -> method
    method_tolerance(method) -> tol

The method of type `M` whose translation error on a volume density is below `tol`,
and the tolerance a given method delivers. Calibrated on the box code itself (the
far field alone: one tree and one density, the method's parameter varied against a
large one; `docs/boxcode.md`) and asserted in `test/test_boxcode.jl`. The error is
at most `10^(-c - s·n)` in the method's parameter `n`, with `(c, s)`:

| method | parameter | Laplace | Stokeslet |
|---|---|---|---|
| `KernelIndependent` | `nequiv` | 0.55, 0.2025 | 0.1, 0.18 |
| `SquareKernelIndependent` | `p` | 0.1, 0.87 | 0.6, 0.744 |
| `BlackBox` | `p` | 0.05, 0.755 | 0.4, 0.70 |
| `CubeKernelIndependent{3}` | `p` | -0.1, 0.85 | -0.5, 0.815 |

Another kernel takes the Laplace column. (The circles of `KernelIndependent` fail
for the 2D Stokeslet at `nequiv = 16`, for points as well: 20 is taken instead.)
"""
function method_for_tolerance(::Type{KernelIndependent}, K, tol::Real)
    n = clamp(4 * cld(_calibrated(KernelIndependent, K, tol), 4), 8, K isa Stokeslet2D ? 72 : 64)
    K isa Stokeslet2D && n == 16 && (n = 20)
    return KernelIndependent(K; nequiv=n)
end
method_for_tolerance(::Type{CubeKernelIndependent{D}}, K, tol::Real) where {D} =
    CubeKernelIndependent{D}(K; p=clamp(2 * cld(_calibrated(CubeKernelIndependent{D}, K, tol), 2), 4, 16))
method_for_tolerance(::Type{BlackBox}, K, tol::Real) = BlackBox(K; p=clamp(_calibrated(BlackBox, K, tol), 4, 18))
method_for_tolerance(M, K, tol::Real) =
    throw(ArgumentError("no tolerance calibration for $M: pass a method instance and `tol`"))
method_tolerance(m::KernelIndependent) = _delivered(KernelIndependent, near_kernel(m), m.nequiv)
method_tolerance(m::CubeKernelIndependent{D}) where {D} = _delivered(CubeKernelIndependent{D}, near_kernel(m), m.p)
method_tolerance(m::BlackBox) = _delivered(BlackBox, near_kernel(m), order(m))
method_tolerance(m::AbstractMethod) =
    throw(ArgumentError("no tolerance calibration for $(typeof(m).name.name): pass `tol`"))
_calibration(::Type{KernelIndependent}, K) = (0.55, 0.2025)
_calibration(::Type{KernelIndependent}, ::Stokeslet2D) = (0.1, 0.18)
_calibration(::Type{CubeKernelIndependent{2}}, K) = (0.1, 0.87)
_calibration(::Type{CubeKernelIndependent{2}}, ::Stokeslet2D) = (0.6, 0.744)
_calibration(::Type{BlackBox}, K) = (0.05, 0.755)
_calibration(::Type{BlackBox}, ::Stokeslet2D) = (0.4, 0.70)
_calibration(::Type{CubeKernelIndependent{3}}, K) = (-0.1, 0.85)
_calibration(::Type{CubeKernelIndependent{3}}, ::Stokeslet3D) = (-0.5, 0.815)
_calibration(M, K) = throw(ArgumentError("no tolerance calibration for $M: pass a method instance and `tol`"))
# the smallest parameter for a tolerance, and the tolerance of a parameter
_calibrated(M, K, tol::Real) = ((c, s) = _calibration(M, K); ceil(Int, (log10(1 / tol) - c) / s - 1e-9))
_delivered(M, K, n::Integer) = ((c, s) = _calibration(M, K); exp10(-c - s * n))

# ---- refinement on the density ----

# the nodes of a box, f at them, and the level-wise refinement rule of `Tree(refine, …)`
@inline _box_center(origin::SVector{D,T}, W0::T, l::Int, cell::SVector{D,Int}) where {D,T} = _center(origin, cell, level_width(W0, l))
function _sample!(v::AbstractVector, f::Fn, xhat::Vector{SVector{D,T}}, c::SVector{D,T}, w::T, C::Int=1) where {Fn,D,T}
    h = w / 2
    n = length(xhat)
    @inbounds for j in eachindex(xhat)
        y = f(Tuple(c + h * xhat[j])...)
        for a in 1:C
            v[(a-1)*n+j] = y[a]
        end
    end
    return v
end

# `Y = A·X` along dimension `d` of the q^D tensor `X` (coordinate 1 fastest): the tensor
# operators of the rule (values → coefficients, values → a child's values) cost
# D·q^(D+1) this way instead of q^(2D). Each entry sums over k in order, without fused
# multiply-adds; the loop within runs over contiguous entries (a column of A along the first
# dimension), so it vectorizes: 1.4–4.9 times the speed of a sum over k innermost, the same
# bits.
function _mode_apply!(Y::AbstractVector, A::AbstractMatrix, X::AbstractVector, q::Int, d::Int)
    s = q^(d - 1)
    block = s * q
    if s == 1
        @inbounds for b in 0:q:length(X)-q
            for i in 1:q
                Y[b+i] = zero(eltype(Y))
            end
            for k in 1:q
                x = X[b+k]
                @simd for i in 1:q
                    Y[b+i] += A[i, k] * x
                end
            end
        end
    else
        @inbounds for b in 0:block:length(X)-block, i in 1:q
            yo = b + (i - 1) * s
            for j in 1:s
                Y[yo+j] = zero(eltype(Y))
            end
            for k in 1:q
                a = A[i, k]
                xo = b + (k - 1) * s
                @simd for j in 1:s
                    Y[yo+j] += a * X[xo+j]
                end
            end
        end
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
#
# A density of several components: δ is the largest over the components, |f| the
# Euclidean norm.
mutable struct DensityRule{D,T,Tf,Fn}
    const f::Fn
    const origin::SVector{D,T}
    const W0::T
    const q::Int
    const ncomp::Int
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
    const inS::Vector{Bool}               # the coefficients kept (all, for the tensor basis)
    const H::Vector{Matrix{T}}            # 1D: coefficients → values at the nodes of the lower and upper half
    const absint::Dict{Tuple{Int,SVector{D,Int}},T}  # Σ over a box's children of ω·|f| at their nodes (∫_B|f| ∝ it)
end

# `samples` and `absint` may be another rule's of the same order and nodes, `err` also of the same basis (`_ladder`)
function DensityRule(f::Fn, ::Type{Tf}, origin::SVector{D,T}, W0::T, q::Int, a::Int, tol::Float64,
                     min_level::Int, max_level::Int, threaded::Bool, ncomp::Int=1;
                     degree::Union{Nothing,Int}=nothing, nodes::Symbol=:legendre,
                     samples::Dict{Tuple{Int,SVector{D,Int}},Vector{Tf}}=Dict{Tuple{Int,SVector{D,Int}},Vector{Tf}}(),
                     err::Dict{Tuple{Int,SVector{D,Int}},T}=Dict{Tuple{Int,SVector{D,Int}},T}(),
                     absint::Dict{Tuple{Int,SVector{D,Int}},T}=Dict{Tuple{Int,SVector{D,Int}},T}()) where {Fn,Tf,D,T}
    VI = leaf_vandermonde_inverse(q, T; nodes=nodes)
    x = leaf_points(q, T; nodes=nodes)
    H = [chebyshev_vandermonde(x ./ 2 .+ (b - T(0.5)), q) for b in 0:1]
    A = [h * VI for h in H]
    ks = [Tuple(I) .- 1 for I in vec(CartesianIndices(ntuple(_ -> q, Val(D))))]
    if degree === nothing
        tail = [any(>=(q - 2), k) for k in ks]           # the last two shells
        inS = fill(true, length(ks))
    else
        inS = [sum(k) <= degree for k in ks]
        tail = [sum(k) >= degree - 1 || any(>=(q - 2), k) for k in ks]   # S's last two shells, all outside S, and the last two per axis
    end
    return DensityRule{D,T,Tf,Fn}(f, origin, W0, q, ncomp, a, tol, min_level, max_level, threaded,
                                  leaf_tensor_nodes(Val(D), q, T; nodes=nodes), VI, A, tail, basis_integrals(Val(D), q, T; nodes=nodes),
                                  samples, err, Tuple{Int,SVector{D,Int},T}[], false, zero(T), zero(T),
                                  zero(T), 0, inS, H, absint)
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
        _balanced(i -> _sample_boxes!(vals, r, missing_keys, i:i), length(missing_keys))   # uneven: f's features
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
        vals[i] = _sample!(Vector{Tf}(undef, r.ncomp * length(r.xhat)), r.f, r.xhat, _box_center(r.origin, r.W0, l, cell),
                           level_width(r.W0, l), r.ncomp)
    end
    return nothing
end

function (r::DensityRule{D,T,Tf})(l::Int, cells::Vector{SVector{D,Int}}) where {D,T,Tf}
    n = length(cells)
    wD = level_width(r.W0, l)^D
    wa = level_width(r.W0, l)^r.a
    _ensure_samples!(r, l, cells)
    _ensure_estimates!(r, l, cells)
    m = Vector{T}(undef, n)                  # ∫_B |f| of each box, on its children's nodes
    for c in 1:n
        m[c] = r.absint[(l, cells[c])] * wD / (1 << D)
    end
    mass = r.fixed ? r.mass : max(r.peak, wa * maximum(m), r.W0^r.a * (r.accepted + sum(m)))
    which = Int[]
    for c in 1:n
        split = l < r.min_level
        if !split
            δ = r.err[(l, cells[c])]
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
# Of the listed boxes of level l, where not yet known: Σ over the children of ω·|f| (`absint`, of the samples alone,
# so shared by every basis and rung of the order) and, from min_level, δ (`err`, of the basis). Threaded with
# `threaded`: they read the samples and write their own entries of a vector, entered in the caches after.
function _ensure_estimates!(r::DensityRule{D,T,Tf}, l::Int, cells::Vector{SVector{D,Int}}) where {D,T,Tf}
    needm = [c for c in cells if !haskey(r.absint, (l, c))]
    neede = l < r.min_level ? SVector{D,Int}[] : [c for c in cells if !haskey(r.err, (l, c))]
    nm, ne = length(needm), length(neede)
    nm + ne == 0 && return nothing
    ms = Vector{T}(undef, nm)
    es = Vector{T}(undef, ne)
    nq = length(r.xhat)
    nb = r.threaded ? Threads.nthreads() : 1
    outs = [Vector{Tf}(undef, nq) for _ in 1:nb]
    tmps = [Vector{Tf}(undef, nq) for _ in 1:nb]
    function work(i, t)
        if i <= nm
            ms[i] = _box_absint(r, l, needm[i])
        else
            es[i-nm] = _box_estimate(r, l, neede[i-nm], outs[t], tmps[t])
        end
    end
    if r.threaded && nm + ne > 1
        _balanced_task(work, nm + ne)
    else
        foreach(i -> work(i, 1), 1:nm+ne)
    end
    for i in 1:nm
        r.absint[(l, needm[i])] = ms[i]
    end
    for i in 1:ne
        r.err[(l, neede[i])] = es[i]
    end
    return nothing
end
function _box_absint(r::DensityRule{D,T}, l::Int, cell::SVector{D,Int}) where {D,T}
    s = zero(T)
    for δ in child_offsets(Val(D))
        s += _abs_mean(r.ω, r.samples[(l + 1, 2 * cell + δ)], r.ncomp)
    end
    return s
end
# δ of a box: the largest of its last two shells of coefficients (with a degree, those of S's last two and outside S)
# and of the misfit of its interpolant (with a degree, of the projection onto S) at its children's nodes
function _box_estimate(r::DensityRule{D,T,Tf}, l::Int, cell::SVector{D,Int}, out::Vector{Tf}, tmp::Vector{Tf}) where {D,T,Tf}
    nq = length(r.xhat)
    offs = child_offsets(Val(D))
    e = zero(T)
    for a in 0:nq:(r.ncomp-1)*nq
        V = view(r.samples[(l, cell)], a+1:a+nq)
        _tensor_apply!(out, ntuple(_ -> r.VI, Val(D)), V, tmp, r.q)
        @inbounds for j in 1:nq
            r.tail[j] && (e = max(e, abs(out[j])))
        end
        full = all(r.inS)
        cS = full ? out : out .* r.inS       # the projection onto S, as coefficients
        for δk in offs
            Vc = r.samples[(l + 1, 2 * cell + δk)]
            if full
                _tensor_apply!(out, ntuple(d -> r.A[δk[d]+1], Val(D)), V, tmp, r.q)
            else
                _tensor_apply!(out, ntuple(d -> r.H[δk[d]+1], Val(D)), cS, tmp, r.q)
            end
            @inbounds for j in 1:nq
                e = max(e, abs(out[j] - Vc[a+j]))
            end
        end
    end
    return e
end
@inline function _abs_mean(ω::AbstractVector, v::AbstractVector, C::Int=1)
    s = zero(eltype(ω))
    n = length(ω)
    if C == 1
        @inbounds for j in 1:n
            s += ω[j] * abs(v[j])
        end
    else
        @inbounds for j in 1:n
            t = zero(eltype(ω))
            for a in 0:n:(C-1)*n
                t += abs2(v[a+j])
            end
            s += ω[j] * sqrt(t)
        end
    end
    return s
end

# The tree of a rule: the first pass for m, the second for the tree (`Tree(refine, …)`, level restricted), and η, the
# largest δ·w^(D+a)/m over the leaves the second pass accepted: where below its tolerance the tree lands (the children
# of restriction splits, finer than it asked and not examined, are left out). `nothing` once the first pass would
# examine more than `max_boxes` boxes (the planner's bound on a tree it would not take), before it samples them.
# `lists = false` leaves the tree's interaction lists out (`Tree(refine, …)`): the planner counts its trees' work,
# it does not run them.
function _refine(rule::DensityRule{D,T}; max_boxes::Int=typemax(Int), lists::Bool=true) where {D,T}
    cells = [zero(SVector{D,Int})]
    l = 1
    examined = 0
    while true
        examined += length(cells)
        examined > max_boxes && return nothing
        which = rule(l, cells)
        isempty(which) && break
        cells = [2 * cells[c] + δ for c in which for δ in child_offsets(Val(D))]
        l += 1
    end
    rule.mass = _potential_mass(rule)
    rule.fixed = true
    rule.unresolved = 0
    kept = Dict{Tuple{Int,SVector{D,Int}},T}()
    tree = Tree(rule.origin, rule.W0; max_levels=rule.max_level, ghosts=false, lists=lists) do l, cells
        which = rule(l, cells)
        w = level_width(rule.W0, l)^(D + rule.a)
        j = 1
        for c in eachindex(cells)
            if j <= length(which) && which[j] == c
                j += 1
            else
                δ = rule.err[(l, cells[c])]
                kept[(l, cells[c])] = iszero(δ) ? zero(T) : δ * w / rule.mass
            end
        end
        return which
    end
    η = zero(T)
    for i in 1:nnodes(tree)
        tree.leaf[i] && (η = max(η, get(kept, (tree.level[i], tree.cell[i]), zero(T))))
    end
    return tree, η
end

# The trees of order q at several refinement tolerances and in several bases (`nothing` the tensor one, else a total
# degree), on one sampling of f: the rules share the samples (every basis samples f at the same nodes) and, within a
# basis, the estimates δ (functions of the samples alone), so each box is sampled and estimated once and each tree is
# the one BoxCode builds at that `refine_tol`. Tightest first: it examines the most boxes. The rules run one at a
# time: they write to the shared caches (the sampling within each is threaded with `threaded`).
function _ladder(f, ::Type{Tf}, origin::SVector{D,T}, W0::T, q::Int, a::Int, tols, degrees; min_level::Int=3,
                 max_level::Int=20, threaded::Bool=false, ncomp::Int=1, nodes::Symbol=:legendre) where {Tf,D,T}
    samples = Dict{Tuple{Int,SVector{D,Int}},Vector{Tf}}()
    absint = Dict{Tuple{Int,SVector{D,Int}},T}()
    rungs = @NamedTuple{degree::Union{Nothing,Int}, refine_tol::Float64, tree::Tree{D,T}, η::T, mass::T, unresolved::Int}[]
    for n in degrees
        err = Dict{Tuple{Int,SVector{D,Int}},T}()
        for t in sort!(collect(Float64, tols))
            rule = DensityRule(f, Tf, origin, W0, q, a, t, min_level, max_level, threaded, ncomp;
                               degree=n, nodes=nodes, samples=samples, err=err, absint=absint)
            tree, η = _refine(rule)
            push!(rungs, (; degree=n, refine_tol=t, tree, η, mass=rule.mass, unresolved=rule.unresolved))
        end
    end
    return (; rungs, samples)
end

# ---- the plan ----

function BoxCode(K, f; bbox, tol::Union{Nothing,Real}=nothing, method=nothing, plan=:rule, kwargs...)
    if plan === :rule
        method === nothing && (method = length(bbox[1]) == 3 ? CubeKernelIndependent{3} : KernelIndependent)
        tol = something(tol, 1e-6)
        return BoxCode(method_for_tolerance(method, K, tol), f; bbox=bbox, tol=tol, kwargs...)
    end
    owned = [k for k in (:method, :order, :degree, :refine_tol, :nodes, :device, :eltype)
             if haskey(kwargs, k) || (k === :method && method !== nothing)]
    isempty(owned) || throw(ArgumentError("a planned box code: $(join(owned, ", ")) not taken (the plan's own, or a device's: DeviceBoxCode(plan))"))
    plan === :estimate && return BoxCode(plan_boxcode(K, f; bbox=bbox, tol=something(tol, 1e-6), kwargs...))
    plan isa BoxPlan || throw(ArgumentError("plan must be :rule, :estimate or a BoxPlan"))
    isempty(kwargs) || throw(ArgumentError("a box code of a plan: $(join(keys(kwargs), ", ")) are the plan's"))
    (K == plan.kernel && f === plan.f && length(bbox[1]) == 3 && (SVector{3,Float64}(bbox[1]), Float64(bbox[2])) == plan.bbox &&
     (tol === nothing || tol == plan.tol)) || throw(ArgumentError("the plan is of another kernel, density, box or tol"))
    return BoxCode(plan)
end
function BoxCode(m::AbstractMethod, f; bbox, tol::Real=method_tolerance(m),
                 order::Integer=default_order(tol, Val(dimension(m))), nodes::Symbol=:legendre,
                 degree::Union{Nothing,Integer}=nothing, refine_tol::Real=_refinement_slack(Val(dimension(m))) * Float64(tol),
                 min_level::Integer=3, max_level::Integer=20, threaded::Bool=false)
    D = dimension(m)
    K = near_kernel(m)
    T = floattype(K)
    wpow, _ = table_scaling(K, Val(D))       # throws for a kernel without tables, before any evaluation of f
    500 * eps(T) <= tol < 1 || throw(ArgumentError("tol must lie in [$(500 * eps(T)), 1) for $T kernels"))
    refine_tol > 0 || throw(ArgumentError("refine_tol must be positive"))
    1 <= min_level <= max_level || throw(ArgumentError("expected 1 ≤ min_level ≤ max_level"))
    degree === nothing || degree >= 0 || throw(ArgumentError("degree must be nonnegative"))
    _check_nodes(nodes)
    origin, W = SVector{D,T}(bbox[1]), T(bbox[2])
    W > 0 || throw(ArgumentError("box width must be positive"))
    C = ncomp(K, Val(D))
    f0 = f(Tuple(origin .+ W / 2)...)
    length(f0) == C || throw(ArgumentError("the density must have $C component" * (C == 1 ? "" : "s")))
    Tf = promote_type(T, eltype(f0))
    Tf <: Number || throw(ArgumentError("the density must be a number, or $C of them"))
    rule = DensityRule(f, Tf, origin, W, Int(order), wpow - D, Float64(refine_tol), Int(min_level), Int(max_level), threaded, C;
                       degree=degree === nothing ? nothing : Int(degree), nodes=nodes)
    tree, _ = _refine(rule)
    # the leaves the rule did not sample are the children of restriction splits
    lv = [i for i in 1:nnodes(tree) if tree.leaf[i]]
    density = Matrix{Tf}(undef, C * length(rule.xhat), length(lv))
    for (c, i) in enumerate(lv)
        l = tree.level[i]
        v = get(rule.samples, (l, tree.cell[i]), nothing)
        if v === nothing
            _sample!(view(density, :, c), f, rule.xhat, center(tree, i), width(tree, l), C)
        else
            density[:, c] .= v
        end
    end
    rule.unresolved > 0 &&
        @warn "BoxCode: $(rule.unresolved) boxes at max_level = $max_level do not meet the tolerance"
    return _boxcode(m, tree, Int(order), density, Float64(tol), rule.mass, rule.unresolved;
                    degree=degree === nothing ? nothing : Int(degree), nodes=nodes)
end

# the plan of a given tree (built by `Tree(refine, origin, W0; ghosts=false)`) and the densities of its leaves;
# `tables`, the near kernel's `near_tables` of order q on these nodes, are shared by the box codes of one order
function _boxcode(m::AbstractMethod, tree::Tree{D,T}, q::Int, density::Matrix{Tf}, tol::Float64, mass::Real,
                  unresolved::Int; degree::Union{Nothing,Int}=nothing, nodes::Symbol=:legendre,
                  tables::Union{Nothing,NearTables{Float64}}=nothing, cache::Union{Nothing,OperatorCache}=nothing) where {D,T,Tf}
    D == dimension(m) || throw(ArgumentError("a $(D)-dimensional tree with a $(dimension(m))-dimensional method"))
    (all(tree.has_source) && !any(tree.ghost)) ||
        throw(ArgumentError("the tree of a box code is built by `Tree(refine, origin, W0; ghosts=false)`"))
    # the black box's compression at its default cutoff no finer than 0.3·tol: on an RTX A6000 in Float32, over
    # seven planned cases (Laplace and the Stokeslet, 1e-3 to 1e-5), every error at the fastest p within tol stayed
    # below 0.83·tol·scale and the applications took 0.88 to 0.97 of their time at the method's own cutoff, where
    # 1·tol went over (to 1.47·tol·scale); errors held so on a Blackwell (Float32) and an H100 (Float64, to 1e-9)
    # (`docs/boxcode.md`, "The black box in 3D"); a floor already set (the planner's: `_plan_method`) is kept
    m isa BlackBox && isnan(m.tol) && m.floor == 0 && (m = _bb_with_floor(m, _BB_CUT * tol))
    K = near_kernel(m)
    L = nlevels(tree)
    nc = 1 << D
    ncol = 3^D
    # a cache given (the calibration's, its operators shared by the box codes of one method) is of this method
    cache === nothing ? (cache = OperatorCache(m)) : cache.method == m ||
        throw(ArgumentError("the operator cache is of another method"))
    _, _, e0 = fit_box!(cache, tree.origin, tree.origin .+ tree.W0, (tree.origin, tree.W0))
    ops = [get_operators!(cache, e0 + 1 - l) for l in 1:L]
    s2m_nodes = [[i for i in tree.level_range[l] if !has_children(tree, i)] for l in 1:L]
    leaf_nodes = [[i for i in tree.level_range[l] if tree.leaf[i]] for l in 1:L]
    fmm = FMM(m, tree, cache, ops, s2m_nodes, leaf_nodes)
    leaves = reduce(vcat, leaf_nodes)
    nk = ncomp(K, Val(D))
    nq = q^D
    size(density) == (nk * nq, length(leaves)) || throw(DimensionMismatch("expected $(nk * nq) × $(length(leaves)) densities"))
    leaf_column = zeros(Int, nnodes(tree))
    leaf_column[leaves] .= 1:length(leaves)
    ends = cumsum(length.(leaf_nodes))
    level_columns = [ends[l]-length(leaf_nodes[l])+1:ends[l] for l in 1:L]
    xhat = leaf_tensor_nodes(Val(D), q, T; nodes=nodes)
    O = operator_eltype(m)
    # the S2M of level 3 serves the finer levels where it scales with the width (_s2m_degree)
    a = _s2m_degree(m)
    S2M = [l == 3 || (l > 3 && a === nothing) ? _volume_s2m(m, ops[l], q, width(tree, l), Val(D); nodes=nodes) : Matrix{O}(undef, 0, 0) for l in 1:L]
    if a !== nothing
        for l in 4:L
            S2M[l] = (width(tree, l) / width(tree, 3))^(D + a) .* S2M[3]
        end
    end
    for l in 3:L
        S2M[l] = _fold_s2m(m, ops[l], S2M[l])
    end
    L2T = [l >= 3 ? _volume_l2t(m, ops[l], xhat, width(tree, l)) : Matrix{O}(undef, 0, 0) for l in 1:L]
    wpow, clog = table_scaling(K, Val(D))
    tables === nothing || (tables.q == q && tables.ncomp == nk && tables.permuted == covariant(K)) ||
        throw(ArgumentError("the tables are not those of this kernel at order $q"))
    # the tables the box code holds, those of its basis, kept for the session while a box code holds them (`near_tables`:
    # a box code of the kernel, order and basis built while another is alive takes them), and ghat, the potential of the
    # unit density on the unit box (of a component, in its own direction), of the order's tables
    key = (K, D, q, nodes, degree, T)
    ntT = tables === nothing ? _weak_get(key) : nothing
    ghat = ntT === nothing ? nothing : lock(() -> get(_GHAT, key, nothing), _TABLES_LOCK)
    if ntT === nothing || ghat === nothing
        nt = tables === nothing ? near_tables(K, Val(D), q; nodes=nodes) : tables
        Ts = nt.reps[nt.class[self_colleague_slot(Val(D))]]
        ghat = maximum(maximum(abs, sum(view(Ts, a+1:a+nq, a+1:a+nq); dims=2)) for a in 0:nq:(nk-1)*nq)
        degree === nothing || (nt = coefficient_tables(nt, coefficient_maps(Val(D), q, degree; nodes=nodes)...))
        # In two dimensions every table in full: the gather and the add are then loops over
        # whole columns, half the cost of the permuted ones, and with the product of q² × q²
        # tables they are what the near field takes (by class it was up to 40% slower from
        # order 4 to 16); the 73 tables of order 16 are 38 MB, 153 MB for two components. In
        # three the 22 classes: 443 tables do not fit, and the product is all there is.
        D == 2 && (nt = expand_tables(nt))
        ntT = NearTables{T}(nt)
        if tables === nothing
            _weak_put!(key, ntT)
            lock(() -> (_GHAT[key] = ghat), _TABLES_LOCK)
        end
    end
    nt = ntT
    ω = basis_integrals(Val(D), q, T; nodes=nodes)
    A = V = Matrix{T}(undef, 0, 0)
    if degree !== nothing
        # every operator on the coefficients of total degree ≤ degree (the file header)
        A1, V1 = coefficient_maps(Val(D), q, degree; nodes=nodes)
        Ik = Matrix(1.0I, nk, nk)
        A64, V64 = kron(Ik, A1), kron(Ik, V1)
        S2M = [isempty(M) ? M : Matrix{O}(M * V64) for M in S2M]
        L2T = [isempty(M) ? M : Matrix{O}(A64 * M) for M in L2T]
        ω = T.(transpose(V1) * Float64.(ω))
        A, V = Matrix{T}(A64), Matrix{T}(V64)
    end
    # A leaf's sources nearby (2:1 balance on colleagues): its colleagues, the children of
    # the refined ones, and the leaves among its parent's colleagues, each of which has the
    # parent as a refined colleague (the second kind reversed; a leaf further away is a
    # far source of the parent's level, which the translations take). The pairs of a
    # target are consecutive in each list. The tables are those of the unit box for every
    # level, so a class has one list for the leaves of all levels, which the widths enter
    # as two numbers per target column: in two dimensions, with the tables in full, a
    # level's lists of the fine and coarse sources were 70 to 190 columns long, and their
    # products ran at half the rate of the colleagues' or less.
    self = self_colleague_slot(Val(D))
    near = [NearList(Int[], Int[], Int[]) for _ in nt.reps]
    for l in 1:L, B in leaf_nodes[l]
        for k in 1:ncol
            C = tree.colleagues[k, B]
            C == 0 && continue
            if tree.leaf[C]
                _push_pair!(near, nt, k, leaf_column[B], C)
            else                                         # refined: its children are leaves
                cf = tree.child_first[C]
                for j in 1:nc
                    tree.leaf[cf+j-1] || error("a child of a leaf's colleague is not a leaf")
                    _push_pair!(near, nt, ncol + (j - 1) * ncol + k, leaf_column[B], cf + j - 1)
                end
            end
        end
        p = tree.parent[B]
        p == 0 && continue
        j = B - tree.child_first[p] + 1
        for k in 1:ncol
            C = tree.colleagues[k, p]
            (k == self || C == 0 || !tree.leaf[C]) && continue
            _push_pair!(near, nt, ncol * (1 + nc) + (j - 1) * ncol + k, leaf_column[B], C)
        end
    end
    w = [width(tree, tree.level[i]) for i in leaves]
    return BoxCode{D,T,Tf,O,typeof(fmm)}(q, nk, tol, T(ghat * mass), unresolved, fmm, nodes, xhat,
                                         leaf_vandermonde_inverse(q, T; nodes=nodes), leaves, leaf_column, level_columns,
                                         density, S2M, L2T, nt, ω,
                                         wpow, T(clog), w .^ wpow, T(clog) .* log.(w), near, degree, A, V)
end
function _push_pair!(lists::Vector{NearList}, nt::NearTables, t::Int, tgt::Int, src::Int)
    nl = lists[nt.class[t]]
    push!(nl.tgt, tgt); push!(nl.src, src); push!(nl.perm, nt.perm[t])
    return nothing
end

# A level's volume S2M (nodal values → check data) with its check-to-multipole map
# folded in, applied to the columns as `upward_pass!` applies it to the check data
# (linear). For the kernel-independent methods a multipole is shorter than the check
# data (152 against 728 at p = 6), so the leaves' products shrink with it, and the
# map no longer runs over the level's boxes.
function _fold_s2m(m::AbstractMethod, ops, S2M::Matrix{O}) where {O}
    M = Matrix{O}(undef, multipole_length(m), size(S2M, 2))
    return partial_to_multipole!(M, m, ops, S2M, similar(S2M))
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
# charge and multiplied by the weighted basis values, one direction at a time (for a
# kernel of several components, a unit charge in each).
function _volume_s2m(m::AbstractMethod, ops, q::Int, w::T, ::Val{D}; nodes::Symbol=:legendre) where {T,D}
    ng = q + 24
    gx, gw = _gauss_legendre01(ng)
    t = T.(2 .* gx .- 1)
    Lb = Diagonal(T.(gw)) * (chebyshev_vandermonde(t, q) * leaf_vandermonde_inverse(q, T; nodes=nodes))   # weight·ℓ_j(t_g)
    ys = vec([SVector{D,T}(ntuple(d -> w / 2 * t[I[d]], Val(D))) for I in CartesianIndices(ntuple(_ -> ng, Val(D)))])
    C = ncomp(near_kernel(m), Val(D))
    Lb = Matrix{operator_eltype(m)}(Lb)
    blocks = map(1:C) do b
        E = zeros(operator_eltype(m), partial_multipole_length(m), ng^D)
        unit = C == 1 ? [one(T)] : [SVector{C,T}(ntuple(k -> T(k == b), C))]
        for g in eachindex(ys)
            s2m_accumulate!(view(E, :, g), m, ops, view(ys, g:g), unit, zero(SVector{D,T}))
        end
        # the columns of E are a tensor over the rule's points, coordinate 1 fastest: the last
        # direction is contracted and moved to the front, D times
        for _ in 1:D
            n = size(E, 2) ÷ ng
            A = reshape(reshape(E, :, ng) * Lb, size(E, 1), n, q)
            E = reshape(permutedims(A, (1, 3, 2)), size(E, 1), q * n)
        end
        E
    end
    return w^D .* reduce(hcat, blocks)
end
# the volume L2T of one width: the method's `l2t` of each basis vector of the local expansion at the nodes
function _volume_l2t(m::AbstractMethod, ops, xhat::Vector{SVector{D,T}}, w::T) where {D,T}
    O = operator_eltype(m)
    nl = local_length(m)
    C = ncomp(near_kernel(m), Val(D))
    n = length(xhat)
    A = Matrix{O}(undef, C * n, nl)
    e = zeros(O, nl)
    for k in 1:nl
        e[k] = one(O)
        for i in eachindex(xhat)
            v = l2t(m, ops, e, xhat[i] * (w / 2), Potential())
            for a in 1:C
                A[(a-1)*n+i, k] = v[a]
            end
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
    F::Matrix{S}         # densities by node: the leaves' (values, or coefficients with a degree)
    G::Matrix{S}         # gathered columns: the boxes of one product
    R::Matrix{S}         # products
    U::Matrix{S}         # with a degree: the leaves' potentials as coefficients (else 0 × 0)
    H::Matrix{S}         # the products by threads: a gather and a product block of `nbt` columns per thread
    nbt::Int
    tcols::Vector{Int}   # the near field by threads: thread t's targets are the leaf columns tcols[t]:tcols[t+1]-1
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
    nv = bc.ncomp * length(bc.xhat)
    nq = bc.degree === nothing ? nv : size(bc.A, 1)          # the rows of a box's data
    rows = max(nq << D, multipole_length(m))     # S2M writes multipoles (`_fold_s2m`)
    longest = max(maximum(length, f.tree.level_range), maximum(nl -> length(nl.tgt), bc.near))
    ncols = _box_chunk(nq, rows, longest)
    U = bc.degree === nothing ? Matrix{S}(undef, 0, 0) : Matrix{S}(undef, nq, length(bc.leaves))
    nth = Threads.nthreads()
    tcols = nth > 1 ? _near_thread_columns(bc, nth) : [1, length(bc.leaves) + 1]
    nbt = _near_thread_chunk(nq)
    H = Matrix{S}(undef, max(nq, multipole_length(m), local_length(m)), nth > 1 ? 2nbt * nth : 0)
    return BoxWorkspace{S,typeof(state)}(state, Matrix{S}(undef, nq, nnodes(f.tree)),
                                         Matrix{S}(undef, max(nq, local_length(m)), ncols),
                                         Matrix{S}(undef, rows, ncols), U, H, nbt, tcols)
end
# The products by threads (`_near_threads!`, `_by_threads`): the columns of a thread's products, its gather and
# product blocks of the near field within 4 MiB of Float64 (measured on 96 threads of a Genoa node, 64 of an Icelake one: 128 to 256 columns run at
# 2.5 to 5 TFlop/s together, against 1 to 2 for BLAS's threads on a product of all the columns).
_near_thread_chunk(nq::Int) = clamp(prevpow(2, max(1, (1 << 18) ÷ nq)), 32, 256)
# The threads' target leaves: ranges of leaf columns about equal in pairs (a pair's work is one column of a product of
# the same size in every class), as many as keep 8 pairs per class and thread on average, at most `nth`. The pairs of
# every list are in the order of their targets' columns (`_boxcode` pushes them by leaf, the leaves' order).
function _near_thread_columns(bc::BoxCode, nth::Int)
    n = length(bc.leaves)
    cnt = zeros(Int, n)
    for nl in bc.near
        issorted(nl.tgt) || error("a near list's targets are not in leaf order")
        for j in nl.tgt
            cnt[j] += 1
        end
    end
    total = sum(cnt)
    nt = clamp(total ÷ (8 * max(1, length(bc.near))), 1, nth)
    tcols = Vector{Int}(undef, nt + 1)
    tcols[1] = 1
    s, j = 0, 1
    for t in 1:nt-1
        goal = total * t ÷ nt
        while j <= n && s + cnt[j] <= goal
            s += cnt[j]
            j += 1
        end
        tcols[t+1] = j
    end
    tcols[nt+1] = n + 1
    return tcols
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
# the pieces of 1:n (of a range r) of at most nb
@inline _pieces(n::Int, nb::Int) = (lo:min(lo + nb - 1, n) for lo in 1:nb:n)
@inline _pieces(r::UnitRange{Int}, nb::Int) = (lo:min(lo + nb - 1, last(r)) for lo in first(r):nb:last(r))

# The box code's products by columns over Julia threads, BLAS on one thread, as the near field by threads
# (`_near_threads!`): f(t, r) for thread t's range r of the columns 1:n, in one region, as many threads as give each
# 2^21 flops or more of the products (`flops` a column's, as `column_blocks`). `_threads_ok(n)`: with more than one
# thread, BLAS other than Accelerate (`_host_by_threads`) and at least 4 leaves a thread (below, the thread regions
# cost more than they save: 120 leaves on 96 cores of a Genoa node, 4.7 ms on BLAS's threads, 6.4 on Julia's);
# otherwise the callers keep their products on BLAS's threads.
_threads_ok(n::Int) = Threads.nthreads() > 1 && n >= 4 * Threads.nthreads() && _host_by_threads(:auto)
function _by_threads(f, n::Int, flops::Real)
    nt = clamp(floor(Int, n * flops / (1 << 21)), 1, min(n, Threads.nthreads()))
    nblas = _blas_hold()
    try
        @_threads for t in 1:nt
            f(t, _thread_columns(n, nt, t))
        end
    finally
        _blas_release(nblas)
    end
    return nothing
end
# thread t's block k (1: gather, 2: product) of the products by threads, its first `rows` rows
@inline _thread_block(ws, t::Int, k::Int, rows::Int) = view(ws.H, 1:rows, (2t + k - 3) * ws.nbt + 1:(2t + k - 2) * ws.nbt)

# the densities by node: the leaves' as given
function _set_densities!(ws::BoxWorkspace, bc::BoxCode{D}, fv::AbstractMatrix) where {D}
    F = ws.F
    nq = size(F, 1)
    if bc.degree === nothing
        @inbounds for (c, i) in enumerate(bc.leaves)
            @simd for k in 1:nq
                F[k, i] = fv[k, c]
            end
        end
    elseif _threads_ok(length(bc.leaves))
        _by_threads(length(bc.leaves), 2 * length(bc.A) / bc.ncomp) do t, r
            Rt = _thread_block(ws, t, 2, nq)
            for ch in _pieces(r, ws.nbt)
                R = view(Rt, :, 1:length(ch))
                _by_component!(R, bc.A, view(fv, :, ch), bc.ncomp)
                @inbounds for (c, i) in enumerate(view(bc.leaves, ch))
                    @simd for k in 1:nq
                        F[k, i] = R[k, c]
                    end
                end
            end
        end
    else
        # the coefficients of the leaves, a product per piece of consecutive leaves (and component: A is block diagonal)
        for ch in _pieces(length(bc.leaves), size(ws.R, 2))
            R = view(ws.R, 1:nq, 1:length(ch))
            _by_component!(R, bc.A, view(fv, :, ch), bc.ncomp)
            @inbounds for (c, i) in enumerate(view(bc.leaves, ch))
                @simd for k in 1:nq
                    F[k, i] = R[k, c]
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
writes_multipoles(::VolumeS2M) = true
# the multipoles `M` of level l's childless nodes (columns local to the level)
function (v::VolumeS2M)(M::AbstractMatrix, state::FMMState, f::FMM, l::Int)
    nodes = f.s2m_nodes[l]
    ws = v.ws
    Nm = size(M, 1)
    off = first(f.tree.level_range[l]) - 1
    if _threads_ok(length(v.bc.leaves))       # as the application decides (BLAS on one thread for it)
        nq = size(ws.F, 1)
        _by_threads(length(nodes), 2 * length(v.bc.S2M[l])) do t, r
            Gt, Rt = _thread_block(ws, t, 1, nq), _thread_block(ws, t, 2, Nm)
            for ch in _pieces(r, ws.nbt)
                n = length(ch)
                G = _gather_columns!(view(Gt, :, 1:n), ws.F, view(nodes, ch))
                R = view(Rt, :, 1:n)
                mul!(R, v.bc.S2M[l], G)
                @inbounds for (c, i) in enumerate(view(nodes, ch))
                    @simd for k in 1:Nm
                        M[k, i-off] = R[k, c]
                    end
                end
            end
        end
        return M
    end
    for ch in _pieces(length(nodes), size(ws.G, 2))
        n = length(ch)
        G = _gather_columns!(view(ws.G, 1:size(ws.F, 1), 1:n), ws.F, view(nodes, ch))
        R = view(ws.R, 1:Nm, 1:n)
        mul!(R, v.bc.S2M[l], G)
        @inbounds for (c, i) in enumerate(view(nodes, ch))
            @simd for k in 1:Nm
                M[k, i-off] = R[k, c]
            end
        end
    end
    return M
end

# the far field at the leaves' nodes (the leaves of levels 1 and 2 have none)
function _far!(u::AbstractMatrix, bc::BoxCode, ws::BoxWorkspace)
    f = bc.fmm
    Lc = ws.state.locals
    Nl = size(Lc, 1)
    if _threads_ok(length(bc.leaves))
        # the leaves' columns in one region, a thread's range level by level (the columns are in level order)
        _by_threads(length(bc.leaves), 2 * size(u, 1) * Nl) do t, r
            Gt = _thread_block(ws, t, 1, Nl)
            for l in 1:nlevels(f)
                lc = bc.level_columns[l]
                a, b = max(first(r), first(lc)), min(last(r), last(lc))
                a > b && continue
                if l < 3
                    fill!(view(u, :, a:b), zero(eltype(u)))
                    continue
                end
                for ch in _pieces(a:b, ws.nbt)
                    lch = ch .- (first(lc) - 1)
                    G = _gather_columns!(view(Gt, :, 1:length(ch)), Lc, view(f.leaf_nodes[l], lch))
                    mul!(view(u, :, ch), bc.L2T[l], G)
                end
            end
        end
        return u
    end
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
# permutations leave as they are: the second term is a number per column and
# component. For a kernel of several components the permutations move the
# components and carry a sign for each, and the loops go a component at a time.
#
# `threaded`: the gather and the add of a piece on Julia threads, each over its own
# range of columns, as PVFMM's U list does them; the product is BLAS's. A target's
# pairs are contiguous in a list (`_boxcode` pushes them target by target), and the
# add's ranges start and end at a change of target, so that no two threads add to
# one column of `u` and each column takes its terms in the serial order: the result
# is the serial one, bit for bit. Serial, it allocates nothing.
#
# By threads (`_near_threads!`, the default with BLAS other than Accelerate): one
# threaded region for the whole near field, each thread owning a range of target
# leaves (`ws.tcols`) and running, class by class over its pairs in blocks of
# `ws.nbt`, the gather, the product (BLAS on one thread) and the add in its own
# buffers. A target's terms come in the serial order (class by class, its pairs in
# turn). On many cores the per-piece path above spends most of its time handing the
# cores between Julia's threads and BLAS's: on 96 cores of a Genoa node (60 Gaussians,
# q = 9, degree 11) its gathers and adds took 196 ms and its products 167 where the
# products alone take 111, and BLAS's threads reach 1 to 1.4 TFlop/s on these products
# against 3.3 to 5 for single-threaded ones on every core. With Accelerate the per-piece
# path: on an M3 Max the products by threads made the Laplace kernel's applications 1.2 to
# 1.7 times faster but the Stokeslet's 3 to 11% slower (`bench/volume`'s planned `flow` at
# tol 1e-5: 434 against 392 ms), all of it in the spectral M2L: single-threaded Accelerate
# products run from many Julia threads at once leave the next ~0.1 s of Julia-threaded
# work about 10% slower, where the same flops in one call on Accelerate's threads do not.
# `path` (:auto, :threads, :blas) chooses for one call; `FLEXIBLEFMM_PRODUCTS=threads|blas`
# does for a session (read once, into `_PRODUCTS`, which tests set), for every product
# of the box code that `_by_threads` runs.
#
# On coefficients (`CO`, a degree) the permutations carry a sign per entry, and
# the constant 1 of the second term is the first coefficient of each component.
_near!(u::AbstractMatrix, bc::BoxCode, ws::BoxWorkspace; threaded::Bool=Threads.nthreads() > 1, path::Symbol=:auto) =
    bc.degree === nothing ? _near!(u, bc, ws, Val(false), threaded, path) : _near!(u, bc, ws, Val(true), threaded, path)
function _near!(u::AbstractMatrix, bc::BoxCode{D,T}, ws::BoxWorkspace, CO::Val, threaded::Bool, path::Symbol=:auto) where {D,T}
    threaded && length(ws.tcols) > 2 && _host_by_threads(path) && return _near_threads!(u, bc, ws, CO)
    nt = bc.tables
    nq = size(ws.F, 1)
    α = ColumnScale(bc.wcol, one(T))
    for cl in eachindex(bc.near)
        nl = bc.near[cl]
        # the source's volume in the target's units
        β = ColumnScale(bc.lcol, nt.fine[cl] ? one(T) / (1 << D) : nt.coarse[cl] ? T(1 << D) : one(T))
        for ch in _pieces(length(nl.tgt), size(ws.G, 2))
            n = length(ch)
            G = view(ws.G, 1:nq, 1:n)
            R = view(ws.R, 1:nq, 1:n)
            src, tgt, perm = view(nl.src, ch), view(nl.tgt, ch), view(nl.perm, ch)
            nth = threaded ? min(Threads.nthreads(), cld(n, 64)) : 1
            if nth == 1
                _near_gather_cols!(G, ws.F, src, perm, nt, length(bc.ω), 1:n, CO)
            else
                _near_gather_threads!(G, ws.F, src, perm, nt, length(bc.ω), nth, CO)
            end
            mul!(R, nt.reps[cl], G)
            if nth == 1
                _near_add_cols!(u, R, G, tgt, perm, nt, bc.ω, α, β, 1:n, CO)
            else
                _near_add_threads!(u, R, G, tgt, perm, nt, bc.ω, α, β, nth, CO)
            end
        end
    end
    return u
end
function _host_by_threads(path::Symbol)
    path === :auto || return path === :threads
    p = _PRODUCTS[]
    if p === :unset
        e = get(ENV, "FLEXIBLEFMM_PRODUCTS", "")
        p = _PRODUCTS[] = e == "threads" ? :threads : e == "blas" ? :blas : :auto
    end
    p === :auto || return p === :threads
    return !_blas_accelerate()
end
const _PRODUCTS = Ref(:unset)
function _near_threads!(u::AbstractMatrix, bc::BoxCode, ws::BoxWorkspace, CO::Val)
    nq = size(ws.F, 1)
    tcols = ws.tcols
    nblas = _blas_hold()
    try
        @_threads for t in 1:length(tcols)-1
            _near_thread!(u, bc, ws.F, _thread_block(ws, t, 1, nq), _thread_block(ws, t, 2, nq), tcols[t], tcols[t+1] - 1, CO)
        end
    finally
        _blas_release(nblas)
    end
    return u
end
# the near field of the target leaves a:b, class by class, in blocks of the buffers' columns
function _near_thread!(u::AbstractMatrix, bc::BoxCode{D,T}, F::AbstractMatrix, Gt::AbstractMatrix, Rt::AbstractMatrix,
                       a::Int, b::Int, CO::Val) where {D,T}
    nt = bc.tables
    nbt = size(Gt, 2)
    α = ColumnScale(bc.wcol, one(T))
    for cl in eachindex(bc.near)
        nl = bc.near[cl]
        lo, hi = searchsortedfirst(nl.tgt, a), searchsortedlast(nl.tgt, b)
        lo > hi && continue
        β = ColumnScale(bc.lcol, nt.fine[cl] ? one(T) / (1 << D) : nt.coarse[cl] ? T(1 << D) : one(T))
        for c0 in lo:nbt:hi
            ch = c0:min(c0 + nbt - 1, hi)
            n = length(ch)
            G, R = view(Gt, :, 1:n), view(Rt, :, 1:n)
            src, tgt, perm = view(nl.src, ch), view(nl.tgt, ch), view(nl.perm, ch)
            _near_gather_cols!(G, F, src, perm, nt, length(bc.ω), 1:n, CO)
            mul!(R, nt.reps[cl], G)
            _near_add_cols!(u, R, G, tgt, perm, nt, bc.ω, α, β, 1:n, CO)
        end
    end
    return u
end
# the factors of the near field's add: one for every target (a number), or a target's by its leaf column
struct ColumnScale{T}
    v::Vector{T}
    s::T
end
@inline _scale(a::Number, j::Int) = a
@inline _scale(a::ColumnScale, j::Int) = a.s * @inbounds(a.v[j])
# the gather and the add of the columns `r` of a piece
function _near_gather_cols!(G, F, src, perm, nt::NearTables, n::Int, r::UnitRange{Int}, CO::Val)
    if nt.permuted
        _near_gather!(view(G, :, r), F, view(src, r), nt.nodes, nt.sgn, view(perm, r), n, CO)
    else
        _gather_columns!(view(G, :, r), F, view(src, r))
    end
    return G
end
function _near_add_cols!(u, R, G, tgt, perm, nt::NearTables, ω, α, β, r::UnitRange{Int}, CO::Val)
    if nt.permuted
        _near_add!(u, view(R, :, r), view(G, :, r), view(tgt, r), nt.invnodes, nt.invsgn, view(perm, r), ω, α, β, CO)
    else
        _near_add!(u, view(R, :, r), view(G, :, r), view(tgt, r), ω, α, β, CO)
    end
    return u
end
function _near_gather_threads!(G, F, src, perm, nt::NearTables, n::Int, nth::Int, CO::Val)
    @_threads for t in 1:nth
        _near_gather_cols!(G, F, src, perm, nt, n, _thread_columns(length(src), nth, t), CO)
    end
    return G
end
function _near_add_threads!(u, R, G, tgt, perm, nt::NearTables, ω, α, β, nth::Int, CO::Val)
    @_threads for t in 1:nth
        _near_add_cols!(u, R, G, tgt, perm, nt, ω, α, β, _target_columns(tgt, nth, t), CO)
    end
    return u
end
# range t of nth of the columns 1:n
_thread_columns(n::Int, nth::Int, t::Int) = ((t - 1) * n ÷ nth + 1):(t * n ÷ nth)
# the same, its ends moved forward to a change of target: a run of one target's
# columns lies in the range in which it starts
function _target_columns(tgt::AbstractVector{Int}, nth::Int, t::Int)
    n = length(tgt)
    r = _thread_columns(n, nth, t)
    a, b = first(r), last(r)
    @inbounds while 1 < a <= n && tgt[a] == tgt[a-1]
        a += 1
    end
    @inbounds while 1 <= b < n && tgt[b+1] == tgt[b]
        b += 1
    end
    return a:b
end
function _near_gather!(G::AbstractMatrix, F::AbstractMatrix, src::AbstractVector{Int}, nodes::Matrix{Int},
                       sgn::Matrix{Int8}, perm::AbstractVector{Int}, n::Int, ::Val{CO}=Val(false)) where {CO}
    @inbounds for b in 0:n:size(G, 1)-n, (c, i) in enumerate(src)
        p = perm[c]
        if CO
            @simd for k in b+1:b+n
                G[k, c] = sgn[k, p] * F[nodes[k, p], i]
            end
        else
            sg = sgn[b+1, p]
            @simd for k in b+1:b+n
                G[k, c] = sg * F[nodes[k, p], i]
            end
        end
    end
    return G
end
function _near_add!(u::AbstractMatrix, R::AbstractMatrix, G::AbstractMatrix, tgt::AbstractVector{Int}, ω::Vector, α, β,
                    ::Val{CO}=Val(false)) where {CO}
    n = length(ω)
    @inbounds for b in 0:n:size(R, 1)-n, (c, j) in enumerate(tgt)
        αj, βj = _scale(α, j), _scale(β, j)
        s = zero(eltype(G))
        if !iszero(βj)
            @simd for k in 1:n
                s += ω[k] * G[b+k, c]
            end
            s *= βj
        end
        if CO
            @simd for k in b+1:b+n
                u[k, j] += αj * R[k, c]
            end
            u[b+1, j] += αj * s
        else
            @simd for k in b+1:b+n
                u[k, j] += αj * (R[k, c] + s)
            end
        end
    end
    return u
end
function _near_add!(u::AbstractMatrix, R::AbstractMatrix, G::AbstractMatrix, tgt::AbstractVector{Int}, invnodes::Matrix{Int},
                    invsgn::Matrix{Int8}, perm::AbstractVector{Int}, ω::Vector, α, β, ::Val{CO}=Val(false)) where {CO}
    n = length(ω)
    @inbounds for b in 0:n:size(R, 1)-n, (c, j) in enumerate(tgt)
        p = perm[c]
        αj, βj = _scale(α, j), _scale(β, j)
        s = zero(eltype(G))
        if !iszero(βj)
            a = ((invnodes[b+1, p] - 1) ÷ n) * n         # the component of the product that lands in this one
            @simd for k in 1:n
                s += ω[k] * G[a+k, c]
            end
            s *= βj
        end
        if CO
            @simd for k in b+1:b+n
                u[k, j] += αj * (invsgn[k, p] * R[invnodes[k, p], c])
            end
            u[b+1, j] += αj * (invsgn[b+1, p] * s)
        else
            sg = invsgn[b+1, p]
            @simd for k in b+1:b+n
                u[k, j] += αj * (sg * (R[invnodes[k, p], c] + s))
            end
        end
    end
    return u
end

"""
    volume_potential!(u, bc, fv=bc.density, ws=BoxWorkspace(bc, eltype(fv)))

`u[j, c]` = the volume potential at node `j` of leaf `c` (`box_nodes`) of the
density with values `fv` at those nodes (for a kernel of `C` components, row
`(a-1)·order^D + j` is component `a` at node `j`, in both). With a workspace,
allocation free on one thread; on more, the threaded loops' tasks allocate.
"""
function volume_potential!(u::AbstractMatrix, bc::BoxCode, fv::AbstractMatrix=bc.density,
                           ws::BoxWorkspace=BoxWorkspace(bc, eltype(fv)))
    sz = (bc.ncomp * length(bc.xhat), length(bc.leaves))
    size(u) == sz == size(fv) || throw(DimensionMismatch("expected $(sz[1]) × $(sz[2]) densities and potentials"))
    # With the products by threads, BLAS on one thread for the whole application: the passes' products (M2M, L2L,
    # the pseudo-inverse transforms) then go over Julia threads too (`column_blocks`), and BLAS's own threads, which
    # spin after each call (OpenBLAS's: about 0.1 s), never take cores from the Julia-threaded steps
    @_blas_scope begin
        nblas = _threads_ok(length(bc.leaves)) ? _blas_hold() : 1
        try
            _set_densities!(ws, bc, fv)
            upward_pass!(ws.state, bc.fmm, VolumeS2M(bc, ws))
            downward_pass!(ws.state, bc.fmm)
            if bc.degree === nothing
                _far!(u, bc, ws)
                _near!(u, bc, ws)
            else
                _far!(ws.U, bc, ws)
                _near!(ws.U, bc, ws)
                _values!(u, bc, ws)
            end
        finally
            _blas_release(nblas)
        end
    end
    return u
end
# the potentials' values from their coefficients
function _values!(u::AbstractMatrix, bc::BoxCode, ws::BoxWorkspace)
    if _threads_ok(size(u, 2))
        _by_threads(size(u, 2), 2 * length(bc.V) / bc.ncomp) do t, r
            _by_component!(view(u, :, r), bc.V, view(ws.U, :, r), bc.ncomp)
        end
    else
        _by_component!(u, bc.V, ws.U, bc.ncomp)
    end
    return u
end
# Y = A·X for A = I_C ⊗ A₁ (the projections A and V of a kernel of C components), a product per component with A₁:
# a third of the work of A's at C = 3
function _by_component!(Y::AbstractMatrix, A::AbstractMatrix, X::AbstractMatrix, C::Int)
    C == 1 && return mul!(Y, A, X)
    r, c = size(A, 1) ÷ C, size(A, 2) ÷ C
    A1 = view(A, 1:r, 1:c)
    for a in 0:C-1
        mul!(view(Y, a*r+1:(a+1)*r, :), A1, view(X, a*c+1:(a+1)*c, :))
    end
    return Y
end

"""
    volume_potential(bc, fv=bc.density) -> ncomp·order^D × nleaves matrix
"""
function volume_potential(bc::BoxCode, fv::AbstractMatrix=bc.density)
    ws = BoxWorkspace(bc, eltype(fv))
    u = Matrix{eltype(ws.F)}(undef, bc.ncomp * length(bc.xhat), length(bc.leaves))
    return volume_potential!(u, bc, fv, ws)
end

# ---- the leaf interpolant ----

"""
    evaluate!(out, bc::BoxCode, u, targets)
    evaluate(bc::BoxCode, u, targets)

The values at `targets` (anywhere in the box) of the piecewise polynomial with the
nodal values `u` (as `volume_potential` returns): the tensor interpolant on the nodes
of the leaf holding each target, an `SVector` per target for a kernel of several
components. For a potential this is accurate to the order of the leaves, not to
rounding.
"""
function evaluate!(out::AbstractVector, bc::BoxCode{D}, u::AbstractMatrix, targets) where {D}
    ts = as_svectors(Val(D), targets)
    length(out) == length(ts) || throw(DimensionMismatch("out and targets differ in length"))
    size(u) == (bc.ncomp * length(bc.xhat), length(bc.leaves)) ||
        throw(DimensionMismatch("u is not a field on the leaves' nodes"))
    (bc.ncomp == 1 ? eltype(out) <: Number : eltype(out) <: SVector{bc.ncomp}) ||
        throw(ArgumentError("out holds $(eltype(out)) for a field of $(bc.ncomp) component(s)"))
    nodes = locate(bc.fmm.tree, ts)
    @_threads for ch in _chunks(length(ts), 4 * Threads.nthreads())
        _interpolate!(out, bc, u, ts, nodes, ch)
    end
    return out
end
function evaluate(bc::BoxCode{D,T}, u::AbstractMatrix, targets) where {D,T}
    ts = as_svectors(Val(D), targets)
    S = promote_type(eltype(u), T, eltype(eltype(ts)))
    out = bc.ncomp == 1 ? Vector{S}(undef, length(ts)) : Vector{SVector{bc.ncomp,S}}(undef, length(ts))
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
        out[j] = _leaf_value(out, u, bc.leaf_column[i], B, q, Val(D))
    end
    return nothing
end
@inline _leaf_value(::AbstractVector{<:Number}, u, c, B, q, ::Val{D}) where {D} = _leaf_component(u, c, 0, B, q, Val(D))
@inline _leaf_value(::AbstractVector{<:SVector{C}}, u, c, B, q, ::Val{D}) where {C,D} =
    SVector(ntuple(a -> _leaf_component(u, c, (a - 1) * q^D, B, q, Val(D)), Val(C)))
@inline function _leaf_component(u, c::Int, off::Int, B, q::Int, ::Val{D}) where {D}
    acc = zero(promote_type(eltype(u), eltype(B)))
    @inbounds for (k, I) in enumerate(CartesianIndices(ntuple(_ -> q, Val(D))))
        acc += u[off+k, c] * prod(ntuple(d -> B[I[d], d], Val(D)))
    end
    return acc
end
