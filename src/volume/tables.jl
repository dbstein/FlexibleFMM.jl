# Near-field tables of the box code (docs/boxcode.md), 2D, for a scalar kernel with
# `K(λs, λt) = K(s, t) + C·log(λ)` (`log_scaling`):
#
#   T[i, j] = ∫_S K(y, x_i) ℓ_j(y) dy
#
# with x_i the q² tensor nodes of the unit target box centred at the origin and ℓ_j
# the tensor Lagrange basis on the nodes of the source box S (centre c, width ws).
# The nodes are Gauss–Legendre or first-kind Chebyshev (`leaf_points`). Each row is
# computed as Chebyshev moments of the kernel, M[a, b] = ∫_S K(y, x_i) T_{a-1}(ŷ₁)
# T_{b-1}(ŷ₂) dy, and converted to the nodal basis at the end by the inverse of the
# Chebyshev Vandermonde at the nodes (condition number √2 on Chebyshev nodes, 2.1 to
# 2.7 on Gauss–Legendre ones from 4 to 16 points).
#
# Target inside S (the self table): S is cut into the four rectangles with x_i as a
# corner, each into two triangles in Duffy coordinates y = x + u·d(v), Jacobian
# u·h₁h₂. There K = K(d(v)) + C·log(u): along u the integrand is u times a
# polynomial of degree ≤ 2q-2, times 1 or log(u), so Gauss–Legendre and the Gauss
# rule of weight -log(u) are exact with q points; along v it is analytic except at
# ±i·h₁/h₂ (a target next to an edge of S gives thin triangles), which the graded
# panels keep a panel length away.
#
# Target outside S (neighbours): the kernel is smooth on S but nearly singular for
# the targets next to the shared edge. S is subdivided until every piece is at least
# its own side away from the target, which puts the singularity outside the
# Bernstein ellipse of parameter 2 + √5 in each variable, and each piece takes a
# tensor Gauss–Legendre rule. (Using the corner construction for outside targets
# would extrapolate the basis polynomials up to three box widths, where they are
# ~1e12 at q = 16.)
#
# Three dimensions, for a kernel homogeneous of degree -1 (`homogeneity`), with the
# moments M[a, b, c] on a cube S.
#
# Target inside S: the cube C of half side ρ centred at the target, ρ its distance to
# the boundary of S, is cut into its 8 octants and each into 3 pyramids with the
# target as apex, y = x + u·ρ·d(v, w), d = (1, v, w) up to the axis and the signs,
# Jacobian u²ρ³. There K = K(ρd)/u: along u the integrand is u times a polynomial of
# degree ≤ 3q-3, so Gauss–Legendre is exact with ⌈(3q-1)/2⌉ points and no special
# rule is needed; over (v, w) ∈ [0, 1]² it is a polynomial of degree < q in each
# times a function analytic up to ±i, and the pyramids of a cube about its centre
# are not thin: no panels. The rest of S, up to 26 boxes around C, does not hold
# the target and is taken as for a target outside.
#
# Target outside S: a box is bisected along its long sides until its longest side
# is at most its distance from the target, and takes a tensor Gauss–Legendre rule,
# its moments by one product per direction.
#
# Symmetry (docs/boxcode.md): a signed permutation g of the axes maps the nodes of a
# box (symmetric in each direction) to its nodes (`node_permutations`, π_g), and for
# a kernel invariant under g
#   T_{g·c}[π_g(i), π_g(j)] = T_c[i, j]
# for the source box of centre c. So one table per class of centres is built
# (`NearTables`), and of a table only the rows of one target per orbit of the
# stabiliser of its centre.
#
# A matrix-valued kernel (the Stokeslet; C components) has the table
#   T[(a-1)n + i, (b-1)n + j] = ∫_S K_ab(y, x_i) ℓ_j(y) dy,   n = q^D,
# component major, each block the table of the scalar kernel K_ab (`KernelEntry`):
# its entries have the scaling law of the kernel, the logarithm on the diagonal
# ones. In three dimensions the blocks share their quadrature, whose subdivision is of
# the geometry alone: the kernel is evaluated once a point for all C² of them (for the
# Stokeslet at order 8, 2.6 times the speed of a quadrature per block). With K(g·s, g·t) = g·K(s, t)·gᵀ the permutation acts on the components too,
# with the signs of g: Π_g takes (g.perm[a], i) to (a, π_g(i)) with the sign
# g.sign[a], and T_{g·c}[Π(I), Π(J)] = s(I)·s(J)·T_c[I, J].

# ---- the leaves' nodes ----

_check_nodes(nodes::Symbol) =
    nodes === :legendre || nodes === :chebyshev || throw(ArgumentError("nodes must be :legendre or :chebyshev, got :$nodes"))
"""
    leaf_points(q, T=Float64; nodes=:legendre) -> Vector{T}

The `q` nodes of a leaf per direction on `[-1, 1]`, ascending and symmetric: the
Gauss–Legendre points (`:legendre`) or the first-kind Chebyshev points (`:chebyshev`).
"""
function leaf_points(q::Integer, ::Type{T}=Float64; nodes::Symbol=:legendre) where {T}
    _check_nodes(nodes)
    nodes === :chebyshev && return chebyshev_points(q, T)
    t = sort(_gauss_legendre(q)[1])
    return T.((t .- reverse(t)) ./ 2)              # symmetric to the last bit, as the node permutations take them
end
"""
    leaf_vandermonde_inverse(q, T=Float64; nodes=:legendre) -> Matrix{T}

The values at `leaf_points` → the Chebyshev coefficients `T_0, …, T_{q-1}`: the inverse
of `chebyshev_vandermonde` at those points (the closed form on Chebyshev points).
"""
function leaf_vandermonde_inverse(q::Integer, ::Type{T}=Float64; nodes::Symbol=:legendre) where {T}
    _check_nodes(nodes)
    nodes === :chebyshev && return Matrix(chebyshev_vandermonde_inverse(q, T))
    return Matrix{T}(inv(chebyshev_vandermonde(leaf_points(q, Float64; nodes=nodes), q)))
end
"""
    leaf_tensor_nodes(Val(D), q, T=Float64; nodes=:legendre) -> Vector{SVector{D,T}}

The `q^D` tensor grid of `leaf_points` in `[-1, 1]^D`, coordinate 1 fastest.
"""
function leaf_tensor_nodes(::Val{D}, q::Integer, ::Type{T}=Float64; nodes::Symbol=:legendre) where {D,T}
    x = leaf_points(q, T; nodes=nodes)
    return vec([SVector{D,T}(ntuple(d -> x[I[d]], Val(D))) for I in CartesianIndices(ntuple(_ -> q, Val(D)))])
end

struct TableRules
    q::Int
    glu::Tuple{Vector{Float64},Vector{Float64}}   # u, regular part
    lgu::Tuple{Vector{Float64},Vector{Float64}}   # u, log part (weight -log u)
    glv::Tuple{Vector{Float64},Vector{Float64}}   # v, per panel
    glo::Tuple{Vector{Float64},Vector{Float64}}   # tensor rule of the outside case, per piece
    VI::Matrix{Float64}                           # nodal values → Chebyshev coefficients, 1D
    x::Vector{Float64}                            # the nodes, 1D (`leaf_points`)
end

"""
    TableRules(q; nodes=:legendre, extra_u=2, extra_v=14, extra_o=10)

The quadrature rules of the order-`q` tables: `q + extra_u` points along `u` (`q`
are exact), `q + extra_v` per panel along `v` and `q + extra_o` per direction on a
piece of the outside case. The defaults leave the tables at rounding level (they do
not change when every rule is enlarged, `test/test_volume_tables.jl`). `nodes`: the
leaves' nodes (`leaf_points`).
"""
function TableRules(q::Int; nodes::Symbol=:legendre, extra_u::Int=2, extra_v::Int=14, extra_o::Int=10)
    q >= 2 || throw(ArgumentError("the order must be at least 2"))
    return TableRules(q, _gauss_legendre01(q + extra_u), gauss_log01(q + extra_u), _gauss_legendre01(q + extra_v),
                      _gauss_legendre01(q + extra_o), leaf_vandermonde_inverse(q; nodes=nodes), leaf_points(q; nodes=nodes))
end
TableRules(q::Int, ::Val{2}; kwargs...) = TableRules(q; kwargs...)
"""
    TableRules(q, Val(3); nodes=:legendre, extra_u=2, extra_v=10, extra_o=10)

The rules of the three-dimensional tables: `⌈(3q-1)/2⌉ + extra_u` points along `u`
(exact without the extra ones), `q + extra_v` per direction of a pyramid's base and
`q + extra_o` per direction on a box away from the target. No log rule.
"""
function TableRules(q::Int, ::Val{3}; nodes::Symbol=:legendre, extra_u::Int=2, extra_v::Int=10, extra_o::Int=10)
    q >= 2 || throw(ArgumentError("the order must be at least 2"))
    return TableRules(q, _gauss_legendre01(cld(3q - 1, 2) + extra_u), (Float64[], Float64[]), _gauss_legendre01(q + extra_v),
                      _gauss_legendre01(q + extra_o), leaf_vandermonde_inverse(q; nodes=nodes), leaf_points(q; nodes=nodes))
end

@inline function _cheb_fill!(t::Vector{Float64}, x::Float64)
    q = length(t)
    @inbounds begin
        t[1] = 1.0
        q >= 2 && (t[2] = x)
        for n in 3:q
            t[n] = 2x * t[n-1] - t[n-2]
        end
    end
    return t
end
# M[a, b] += wgt·T_{a-1}(ŷ₁)·T_{b-1}(ŷ₂), ŷ = (y - c)·s
@inline function _moment_add!(M::Matrix{Float64}, wgt::Float64, y::SVector{2,Float64}, c::SVector{2,Float64}, s::Float64,
                              t1::Vector{Float64}, t2::Vector{Float64})
    _cheb_fill!(t1, (y[1] - c[1]) * s)
    _cheb_fill!(t2, (y[2] - c[2]) * s)
    q = length(t1)
    @inbounds for b in 1:q
        wb = wgt * t2[b]
        @simd for a in 1:q
            M[a, b] += wb * t1[a]
        end
    end
    return nothing
end

# the Chebyshev moments of K(·, x) on S for x strictly inside S (see the file header)
function _moments_inside!(M::Matrix{Float64}, K, clog::Float64, x::SVector{2,Float64}, c::SVector{2,Float64}, ws::Float64,
                          r::TableRules, t1::Vector{Float64}, t2::Vector{Float64})
    fill!(M, 0.0)
    s = 2 / ws
    z = zero(SVector{2,Float64})
    for sx in (-1, 1), sy in (-1, 1)
        h1 = sx > 0 ? c[1] + ws / 2 - x[1] : x[1] - (c[1] - ws / 2)
        h2 = sy > 0 ? c[2] + ws / 2 - x[2] : x[2] - (c[2] - ws / 2)
        (h1 > 0 && h2 > 0) || throw(ArgumentError("the target must lie strictly inside the source box"))
        for tri in 1:2
            for (va, vb) in graded_panels(tri == 1 ? h1 / h2 : h2 / h1)
                for iv in eachindex(r.glv[1])
                    v = va + (vb - va) * r.glv[1][iv]
                    jac = h1 * h2 * (vb - va) * r.glv[2][iv]
                    d = tri == 1 ? SVector(sx * h1, sy * v * h2) : SVector(sx * v * h1, sy * h2)
                    Kd = Float64(K(d, z))
                    for iu in eachindex(r.glu[1])
                        u = r.glu[1][iu]
                        _moment_add!(M, jac * r.glu[2][iu] * u * Kd, x + u * d, c, s, t1, t2)
                    end
                    for iu in eachindex(r.lgu[1])
                        u = r.lgu[1][iu]
                        _moment_add!(M, -jac * r.lgu[2][iu] * u * clog, x + u * d, c, s, t1, t2)
                    end
                end
            end
        end
    end
    return M
end

# the same moments for x outside S (see the file header)
function _moments_outside!(M::Matrix{Float64}, K, x::SVector{2,Float64}, c::SVector{2,Float64}, ws::Float64, r::TableRules)
    fill!(M, 0.0)
    q = r.q
    gx, gw = r.glo
    n = length(gx)
    Kw = Matrix{Float64}(undef, n, n)
    tmp = Matrix{Float64}(undef, q, n)
    stack = [(c .- ws / 2, ws)]
    while !isempty(stack)
        lo, side = pop!(stack)
        if norm(max.(lo .- x, 0.0, x .- (lo .+ side))) >= side
            y1 = lo[1] .+ side .* gx
            y2 = lo[2] .+ side .* gx
            V1 = chebyshev_vandermonde((y1 .- c[1]) .* (2 / ws), q)
            V2 = chebyshev_vandermonde((y2 .- c[2]) .* (2 / ws), q)
            @inbounds for g2 in 1:n, g1 in 1:n
                Kw[g1, g2] = Float64(K(SVector(y1[g1], y2[g2]), x)) * gw[g1] * gw[g2] * side^2
            end
            mul!(tmp, transpose(V1), Kw)
            mul!(M, tmp, V2, 1.0, 1.0)
        else
            h = side / 2
            for a in 0:1, b in 0:1
                push!(stack, (lo + SVector(a * h, b * h), h))
            end
        end
    end
    return M
end

# ---- three dimensions ----

@inline function _moment_add!(M::Array{Float64,3}, wgt::Float64, y::SVector{3,Float64}, c::SVector{3,Float64}, s::Float64,
                              t1::Vector{Float64}, t2::Vector{Float64}, t3::Vector{Float64})
    _cheb_fill!(t1, (y[1] - c[1]) * s)
    _cheb_fill!(t2, (y[2] - c[2]) * s)
    _cheb_fill!(t3, (y[3] - c[3]) * s)
    q = length(t1)
    @inbounds for k in 1:q
        wk = wgt * t3[k]
        for b in 1:q
            wb = wk * t2[b]
            @simd for a in 1:q
                M[a, b, k] += wb * t1[a]
            end
        end
    end
    return nothing
end

# the same for every entry e of a kernel at once, M[e] with the weight wgt[e]: the Chebyshev polynomials at y once
@inline function _moment_add!(Ms::Vector{Array{Float64,3}}, wgt::NTuple{NE,Float64}, y::SVector{3,Float64},
                              c::SVector{3,Float64}, s::Float64, t1::Vector{Float64}, t2::Vector{Float64},
                              t3::Vector{Float64}) where {NE}
    _cheb_fill!(t1, (y[1] - c[1]) * s)
    _cheb_fill!(t2, (y[2] - c[2]) * s)
    _cheb_fill!(t3, (y[3] - c[3]) * s)
    q = length(t1)
    for e in 1:NE
        M = Ms[e]
        @inbounds for k in 1:q
            wk = wgt[e] * t3[k]
            for b in 1:q
                wb = wk * t2[b]
                @simd for a in 1:q
                    M[a, b, k] += wb * t1[a]
                end
            end
        end
    end
    return nothing
end
# a kernel's value as its entries, column major (a scalar kernel's as one)
@inline _kentries(v::Number) = (Float64(v),)
@inline _kentries(v::SMatrix) = map(Float64, Tuple(v))

# the buffers of one task building rows of a three-dimensional table
struct TableWork3
    Kw::Vector{Array{Float64,3}}                  # kernel × weights on a box's rule, per entry of the kernel
    A1::Matrix{Float64}                           # q × n²
    A2::Array{Float64,3}                          # q × q × n
    V::NTuple{3,Matrix{Float64}}                  # n × q: the Chebyshev polynomials at the rule's points, per direction
    y::NTuple{3,Vector{Float64}}
    t::NTuple{3,Vector{Float64}}
    stack::Vector{Tuple{SVector{3,Float64},SVector{3,Float64}}}     # boxes (corner, sides) to take
end
TableWork3(q::Int, n::Int, ne::Int=1) = TableWork3([Array{Float64,3}(undef, n, n, n) for _ in 1:ne], Matrix{Float64}(undef, q, n * n),
                                        Array{Float64,3}(undef, q, q, n), ntuple(_ -> Matrix{Float64}(undef, n, q), 3),
                                        ntuple(_ -> Vector{Float64}(undef, n), 3), ntuple(_ -> Vector{Float64}(undef, q), 3),
                                        Tuple{SVector{3,Float64},SVector{3,Float64}}[])

# the Chebyshev moments on S (centre c, width ws) of K(·, x) over the boxes of
# `wk.stack`, none of which holds x, added to M (see the file header); with a vector of
# arrays, those of every entry of the kernel (column major) at once
function _moments_boxes!(M::Array{Float64,3}, K, x::SVector{3,Float64}, c::SVector{3,Float64}, ws::Float64, r::TableRules,
                         wk::TableWork3)
    _moments_boxes!([M], K, x, c, ws, r, wk)
    return M
end
function _moments_boxes!(Ms::Vector{Array{Float64,3}}, K, x::SVector{3,Float64}, c::SVector{3,Float64}, ws::Float64,
                         r::TableRules, wk::TableWork3)
    q = r.q
    ne = length(Ms)
    length(wk.Kw) >= ne || throw(ArgumentError("the buffers are of $(length(wk.Kw)) entries, the kernel's $ne"))
    gx, gw = r.glo
    n = length(gx)
    s = 2 / ws
    stack = wk.stack
    while !isempty(stack)
        lo, sd = pop!(stack)
        big = maximum(sd)
        if norm(max.(lo .- x, 0.0, x .- (lo .+ sd))) >= big
            for d in 1:3
                y, V = wk.y[d], wk.V[d]
                @inbounds for g in 1:n
                    y[g] = lo[d] + sd[d] * gx[g]
                    t = (y[g] - c[d]) * s
                    V[g, 1] = 1.0
                    q >= 2 && (V[g, 2] = t)
                    for a in 3:q
                        V[g, a] = 2t * V[g, a-1] - V[g, a-2]
                    end
                end
            end
            vol = prod(sd)
            y1, y2, y3 = wk.y
            @inbounds for g3 in 1:n, g2 in 1:n
                w23 = gw[g2] * gw[g3] * vol
                for g1 in 1:n
                    kv = _kentries(K(SVector(y1[g1], y2[g2], y3[g3]), x))
                    for e in 1:ne
                        wk.Kw[e][g1, g2, g3] = kv[e] * gw[g1] * w23
                    end
                end
            end
            for e in 1:ne
                mul!(wk.A1, transpose(wk.V[1]), reshape(wk.Kw[e], n, n * n))
                A1 = reshape(wk.A1, q, n, n)
                for g3 in 1:n
                    mul!(view(wk.A2, :, :, g3), view(A1, :, :, g3), wk.V[2])
                end
                mul!(reshape(Ms[e], q * q, q), reshape(wk.A2, q * q, n), wk.V[3], 1.0, 1.0)
            end
        else
            h = SVector{3,Float64}(ntuple(d -> sd[d] >= big / 2 ? sd[d] / 2 : sd[d], 3))
            for k3 in 0:(h[3] < sd[3]), k2 in 0:(h[2] < sd[2]), k1 in 0:(h[1] < sd[1])
                push!(stack, (lo + SVector(k1 * h[1], k2 * h[2], k3 * h[3]), h))
            end
        end
    end
    return Ms
end

# the moments of K(·, x) on S for x strictly inside S (see the file header), added to M; with a vector of arrays, those
# of every entry of the kernel at once
function _moments_inside!(M::Array{Float64,3}, K, x::SVector{3,Float64}, c::SVector{3,Float64}, ws::Float64, r::TableRules,
                          wk::TableWork3)
    _moments_inside!([M], K, x, c, ws, r, wk)
    return M
end
function _moments_inside!(Ms::Vector{Array{Float64,3}}, K, x::SVector{3,Float64}, c::SVector{3,Float64}, ws::Float64,
                          r::TableRules, wk::TableWork3)
    lo = c .- ws / 2
    hi = c .+ ws / 2
    ρ = min(minimum(x - lo), minimum(hi - x))
    ρ > 0 || throw(ArgumentError("the target must lie strictly inside the source box"))
    s = 2 / ws
    z = zero(SVector{3,Float64})
    gu, wu = r.glu
    gv, wv = r.glv
    t1, t2, t3 = wk.t
    for ax in 1:3, s1 in (-1, 1), s2 in (-1, 1), s3 in (-1, 1)
        for iw in eachindex(gv), iv in eachindex(gv)
            v, w = gv[iv], gv[iw]
            d = ρ * (ax == 1 ? SVector(s1, s2 * v, s3 * w) : ax == 2 ? SVector(s1 * v, s2, s3 * w) : SVector(s1 * v, s2 * w, s3))
            jac = map(k -> ρ^3 * wv[iv] * wv[iw] * k, _kentries(K(d, z)))      # K(x + u·d, x) = K(d, 0)/u
            for iu in eachindex(gu)
                u = gu[iu]
                _moment_add!(Ms, map(j -> j * wu[iu] * u, jac), x + u * d, c, s, t1, t2, t3)
            end
        end
    end
    empty!(wk.stack)
    for i3 in 1:3, i2 in 1:3, i1 in 1:3
        (i1 == 2 && i2 == 2 && i3 == 2) && continue
        I = (i1, i2, i3)
        a = SVector{3,Float64}(ntuple(d -> I[d] == 1 ? lo[d] : I[d] == 2 ? x[d] - ρ : x[d] + ρ, 3))
        b = SVector{3,Float64}(ntuple(d -> I[d] == 1 ? x[d] - ρ : I[d] == 2 ? x[d] + ρ : hi[d], 3))
        all(b - a .> 8 * eps(ws)) || continue                       # C touches the nearest face of S
        push!(wk.stack, (a, b - a))
    end
    return _moments_boxes!(Ms, K, x, c, ws, r, wk)
end

# one entry of a matrix-valued kernel, as a scalar kernel
struct KernelEntry{K}
    kernel::K
    a::Int
    b::Int
end
@inline (e::KernelEntry)(s, t) = e.kernel(s, t)[e.a, e.b]

"""
    near_table(K, clog, rules, c, ws[, stab, sgn]) -> C·q^D × C·q^D Matrix{Float64}

`T[i, j] = ∫_S K(y, x_i) ℓ_j(y) dy` for the source box `S` (centre `c`, width `ws`,
relative to the unit target box at the origin) and the target box's nodes; the
source box is the target box itself or does not contain any of its nodes. For a
kernel with `C` components, component major (see the file header). `stab` and `sgn`
(`C·q^D × n`) hold signed permutations of the rows under which the table is
invariant, `T[stab[I, g], stab[J, g]] = sgn[I, g]·sgn[J, g]·T[I, J]`: the rows of one
target node per orbit are computed and the others copied. `clog` is not used in
three dimensions.
"""
function near_table(K, clog::Float64, r::TableRules, c::SVector{D,Float64}, ws::Float64,
                    stab::AbstractMatrix{Int}=reshape(collect(1:ncomp(K, Val(D))*r.q^D), :, 1),
                    sgn::AbstractMatrix{Int8}=ones(Int8, size(stab))) where {D}
    q = r.q
    n = q^D
    C = ncomp(K, Val(D))
    size(stab, 1) == C * n == size(sgn, 1) || throw(DimensionMismatch("the permutations are not of $C components of order $q"))
    xs = vec([SVector{D,Float64}(ntuple(d -> r.x[I[d]] / 2, Val(D))) for I in CartesianIndices(ntuple(_ -> q, Val(D)))])
    T = Matrix{Float64}(undef, C * n, C * n)
    rows = Int[]
    seen = falses(n)
    for i in 1:n
        seen[i] && continue
        push!(rows, i)
        for g in axes(stab, 2)
            seen[(stab[i, g]-1)%n+1] = true              # the node of a row is the same for every component
        end
    end
    if D == 3                                            # every block on one quadrature (see the file header)
        Bs = [Matrix{Float64}(undef, n, n) for _ in 1:C*C]
        @_threads blas for ch in _chunks(length(rows), 4 * Threads.nthreads())
            _table_rows!(Bs, K, r, c, ws, xs, view(rows, ch))
        end
        for b in 1:C, a in 1:C, i in rows
            T[(a-1)*n+i, (b-1)*n+1:b*n] = view(Bs[a+(b-1)*C], i, :)
        end
    else
        B = Matrix{Float64}(undef, n, n)
        for b in 1:C, a in 1:C
            Kab = C == 1 ? K : KernelEntry(K, a, b)
            cab = a == b ? clog : 0.0
            @_threads blas for ch in _chunks(length(rows), 4 * Threads.nthreads())
                _table_rows!(B, Kab, cab, r, c, ws, xs, view(rows, ch))
            end
            for i in rows
                T[(a-1)*n+i, (b-1)*n+1:b*n] = view(B, i, :)
            end
        end
    end
    for i in rows, g in axes(stab, 2)
        p = view(stab, :, g)
        (p[i] - 1) % n + 1 == i && continue
        for a in 1:C
            I = (a - 1) * n + i
            T[p[I], p] = sgn[I, g] .* view(sgn, :, g) .* view(T, I, :)
        end
    end
    return T
end
function _table_rows!(T, K, clog, r::TableRules, c::SVector{2,Float64}, ws, xs, rows)
    q = r.q
    M = Matrix{Float64}(undef, q, q)
    A = Matrix{Float64}(undef, q, q)
    t1 = Vector{Float64}(undef, q); t2 = Vector{Float64}(undef, q)
    for i in rows
        if all(abs.(xs[i] .- c) .< ws / 2)
            _moments_inside!(M, K, clog, xs[i], c, ws, r, t1, t2)
        else
            _moments_outside!(M, K, xs[i], c, ws, r)
        end
        # T[i, j₁ + (j₂-1)q] = Σ_ab M[a, b]·VI[a, j₁]·VI[b, j₂]
        mul!(A, M, r.VI)
        T[i, :] .= vec(transpose(r.VI) * A)
    end
    return nothing
end
function _table_rows!(T, K, clog, r::TableRules, c::SVector{3,Float64}, ws, xs, rows)
    _table_rows!([T], K, r, c, ws, xs, rows)
    return nothing
end
# the rows of the tables Ts[e] of every entry e of the kernel (column major), on one quadrature
function _table_rows!(Ts::Vector{Matrix{Float64}}, K, r::TableRules, c::SVector{3,Float64}, ws, xs, rows)
    q = r.q
    ne = length(Ts)
    wk = TableWork3(q, length(r.glo[1]), ne)
    Ms = [Array{Float64,3}(undef, q, q, q) for _ in 1:ne]
    VIt = Matrix(transpose(r.VI))
    out = Vector{Float64}(undef, q^3)
    tmp = similar(out)
    for i in rows
        foreach(M -> fill!(M, 0.0), Ms)
        if all(abs.(xs[i] .- c) .< ws / 2)
            _moments_inside!(Ms, K, xs[i], c, ws, r, wk)
        else
            empty!(wk.stack)
            push!(wk.stack, (c .- ws / 2, SVector(ws, ws, ws)))
            _moments_boxes!(Ms, K, xs[i], c, ws, r, wk)
        end
        # T[i, j₁ + (j₂-1)q + (j₃-1)q²] = Σ_abc M[a, b, c]·VI[a, j₁]·VI[b, j₂]·VI[c, j₃]
        for e in 1:ne
            _tensor_apply!(out, (VIt, VIt, VIt), vec(Ms[e]), tmp, q)
            Ts[e][i, :] .= out
        end
    end
    return nothing
end

"""
    node_permutations(Val(D), q, G) -> q^D × length(G) Matrix{Int}

`π_g`, column `g`: the node of the order-`q` tensor grid at `g·x_i` is `π_g[i]`, for
the signed permutations `G` of the axes (the nodes of either kind are symmetric).
"""
function node_permutations(::Val{D}, q::Int, G::Vector{SignedPermutation{D}}) where {D}
    lin = LinearIndices(ntuple(_ -> q, Val(D)))
    P = Matrix{Int}(undef, q^D, length(G))
    for (gi, g) in enumerate(G), I in CartesianIndices(ntuple(_ -> q, Val(D)))
        P[lin[I], gi] = lin[ntuple(k -> g.sign[k] == 1 ? I[g.perm[k]] : q + 1 - I[g.perm[k]], Val(D))...]
    end
    return P
end
"""
    row_permutations(Val(D), q, G, C) -> (rows, sgn), C·q^D × length(G)

`Π_g` of the file header for `C` components (1, or `D` for a kernel that maps
vectors to vectors): `rows[I, g]` and its sign `sgn[I, g]`.
"""
function row_permutations(::Val{D}, q::Int, G::Vector{SignedPermutation{D}}, C::Int) where {D}
    C == 1 || C == D || throw(ArgumentError("a kernel of $C components in $D dimensions"))
    P = node_permutations(Val(D), q, G)
    n = q^D
    rows = Matrix{Int}(undef, C * n, length(G))
    sgn = ones(Int8, C * n, length(G))
    for (gi, g) in enumerate(G), a in 1:C, i in 1:n
        ap = C == 1 ? 1 : g.perm[a]
        rows[(ap-1)*n+i, gi] = (a - 1) * n + P[i, gi]
        C == 1 || (sgn[(ap-1)*n+i, gi] = g.sign[a])
    end
    return rows, sgn
end

"""
    NearTables

The near-field tables of the unit target box by class. Table `t` is that of the
source at colleague slot `k` (`t = k`, the box itself included), of child `j` of
the colleague at slot `k` (`t = 3^D + (j-1)·3^D + k`, a source of half the width),
or, for a target that is child `j` of its parent, of the colleague at slot `k` of
that parent (`t = 3^D·(1 + 2^D) + (j-1)·3^D + k`, a source of twice the width);
none for the box's or the parent's own slot (`class[t] = 0`). With `π = nodes[:, perm[t]]` and its signs `s = sgn[:, perm[t]]`
(all 1 for a scalar kernel), `table[π[i], π[j]] = s[i]·s[j]·reps[class[t]][i, j]`
(`expand_table`): in an application the source's density is gathered through `π`
with the signs and the product added through `π` with the signs (read through its
inverse, `invnodes` and `invsgn`). For a kernel that is not `covariant` every table
is its own class, as after `expand_tables`: every `π` is then the identity
(`permuted` is false).
"""
struct NearTables{T}
    q::Int
    ncomp::Int
    reps::Vector{Matrix{T}}
    fine::Vector{Bool}            # per class: a source of half the width
    coarse::Vector{Bool}          # per class: a source of twice the width
    class::Vector{Int}            # per table
    perm::Vector{Int}             # per table: a column of `nodes`
    nodes::Matrix{Int}            # ncomp·q^D × |G|
    sgn::Matrix{Int8}
    invnodes::Matrix{Int}         # invnodes[nodes[i, g], g] = i
    invsgn::Matrix{Int8}          # invsgn[nodes[i, g], g] = sgn[i, g]
    permuted::Bool                # some table is not its class's representative
end
NearTables{T}(nt::NearTables{T}) where {T} = nt
NearTables{T}(nt::NearTables) where {T} =
    NearTables{T}(nt.q, nt.ncomp, [Matrix{T}(A) for A in nt.reps], nt.fine, nt.coarse, nt.class, nt.perm, nt.nodes, nt.sgn,
                  nt.invnodes, nt.invsgn, nt.permuted)

# The scaling law of the tables: that of width w is w^p·(T̂ + C·log(w)·1ωᵀ) for the
# unit table T̂, with (p, C) = (D, log_scaling) for a kernel with K(λs, λt) = K(s, t)
# + C·log λ and (D + a, 0) for a kernel homogeneous of degree a. The tables are built
# for the first in two dimensions and for a = -1 in three. (For a matrix-valued
# kernel 1ωᵀ acts within each component.)
function table_scaling(K, ::Val{D}) where {D}
    C = ncomp(K, Val(D))
    (C == 1 || kernel_eltype(K, SVector{D,Float64}, SVector{D,Float64}) <: SMatrix{D,D}) ||
        throw(ArgumentError("the box code's tables are built for scalar kernels and for D × D ones"))
    if D == 2
        clog = log_scaling(K)
        clog === nothing && throw(ArgumentError("the 2D box code needs a kernel with a scaling law (`log_scaling`)"))
        return D, Float64(clog)
    elseif D == 3
        homogeneity(K) == -1 || throw(ArgumentError("the 3D box code needs a kernel homogeneous of degree -1"))
        return D - 1, 0.0
    end
    throw(ArgumentError("no box code in $D dimensions"))
end

"""
    near_tables(K, Val(D), q; nodes=:legendre, cache=true) -> NearTables

The tables of the unit target box for a scalar or `D × D` kernel with a scaling
law: in two dimensions `log_scaling`, in three `homogeneity(K) == -1`. With the
symmetry classes 3 + 5 + 5 tables of the 9 + 32 + 32 (the same width, half, twice)
are built in 2D and 4 + 9 + 9 of the 27 + 208 + 208 in 3D: a coarse source is at
`-2` times the position of the fine source of the reversed pair, so the classes and
the stabilisers are those of the fine sources. `nodes`: the leaves' nodes
(`leaf_points`).

The tables of a kernel, dimension, order and nodes are kept for the session while
anything holds them (a weak reference; a box code holds those of its basis, kept so by
`_boxcode`): a second box code of the kernel, order and basis, built while the first is
alive, takes them without the build (the Stokeslet's at order 10: 1.6 GB, 12 s on 16
cores). `cache = false` builds them anew (`calibrate_boxcode` times the build).
"""
function near_tables(K, ::Val{D}, q::Int; nodes::Symbol=:legendre, cache::Bool=true) where {D}
    cache || return _near_tables(K, Val(D), q; nodes=nodes)
    key = (K, D, q, nodes)
    nt = _weak_get(key)
    nt === nothing || return nt::NearTables{Float64}
    nt = _near_tables(K, Val(D), q; nodes=nodes)
    _weak_put!(key, nt)
    return nt
end
# the session's tables (`near_tables`, `_boxcode`), by key: their matrices (`reps`) held weakly, the rest (the
# permutations, a few MB at most) with them. A `NearTables` is an immutable struct, stored inline where it is held (a
# box code's field): a weak reference to one is to a copy of its own, collected at the next collection whoever holds
# the matrices, so the reference is to its vector of matrices, which the holders share
const _TABLES = Dict{Any,Tuple{WeakRef,NearTables}}()
const _TABLES_LOCK = ReentrantLock()
const _GHAT = Dict{Any,Float64}()                 # `_boxcode`'s ghat, by the key of its tables
function _weak_get(key)
    lock(_TABLES_LOCK) do
        e = get(_TABLES, key, nothing)
        e === nothing && return nothing
        reps, s = e[1].value, e[2]
        reps === nothing && return nothing
        return typeof(s)(s.q, s.ncomp, reps, s.fine, s.coarse, s.class, s.perm, s.nodes, s.sgn, s.invnodes, s.invsgn,
                         s.permuted)
    end
end
function _weak_put!(key, nt::NearTables)
    lock(_TABLES_LOCK) do
        filter!(kv -> kv.second[1].value !== nothing, _TABLES)       # the entries collected since
        _TABLES[key] = (WeakRef(nt.reps), typeof(nt)(nt.q, nt.ncomp, empty(nt.reps), nt.fine, nt.coarse, nt.class, nt.perm,
                                                     nt.nodes, nt.sgn, nt.invnodes, nt.invsgn, nt.permuted))
    end
    return nt
end
function _near_tables(K, ::Val{D}, q::Int; nodes::Symbol=:legendre) where {D}
    _, clog = table_scaling(K, Val(D))
    r = TableRules(q, Val(D); nodes=nodes)
    G = hyperoctahedral_group(Val(D))
    C = ncomp(K, Val(D))
    nodes, sgn = row_permutations(Val(D), q, G, C)
    id = findfirst(g -> g.perm == SVector{D,Int}(1:D) && all(==(1), g.sign), G)
    sym = covariant(K)
    keys, class, perm = _table_classes(K, Val(D))
    reps = map(keys) do (kind, c4)
        stab = sym ? [g for g in eachindex(G) if G[g](c4) == c4] : [id]
        near_table(K, clog, r, SVector{D,Float64}(c4) ./ 4, (1.0, 0.5, 2.0)[kind+1], nodes[:, stab], sgn[:, stab])
    end
    invnodes = similar(nodes)
    invsgn = similar(sgn)
    for g in axes(nodes, 2)
        invnodes[view(nodes, :, g), g] = 1:C*q^D
        invsgn[view(nodes, :, g), g] = view(sgn, :, g)
    end
    return NearTables{Float64}(q, C, reps, first.(keys) .== 1, first.(keys) .== 2, class, perm, nodes, sgn, invnodes, invsgn, sym)
end
# The classes of the tables, by geometry alone (no order): per class its key, the source's width (0 the same, 1 half,
# 2 twice) and its centre in quarters of the target's width; per table its class (0 for none) and the element of the
# group that takes the class's key to it
function _table_classes(K, ::Val{D}) where {D}
    G = hyperoctahedral_group(Val(D))
    id = findfirst(g -> g.perm == SVector{D,Int}(1:D) && all(==(1), g.sign), G)
    cols = colleague_offsets(Val(D))
    chs = child_offsets(Val(D))
    self = self_colleague_slot(Val(D))
    ncol = 3^D
    sym = covariant(K)
    nc = length(chs)
    keys = Tuple{Int,SVector{D,Int}}[]
    class = zeros(Int, ncol * (1 + 2nc))
    perm = fill(id, length(class))
    for t in eachindex(class)
        k = (t - 1) % ncol + 1
        m = (t - 1) ÷ ncol
        (m > 0 && k == self) && continue
        kind = m == 0 ? 0 : m <= nc ? 1 : 2
        o = SVector{D,Int}(cols[k])
        c4 = kind == 0 ? 4o : kind == 1 ? 4o + 2 * SVector{D,Int}(chs[m]) .- 1 : 8o - 4 * SVector{D,Int}(chs[m-nc]) .+ 2
        key = (kind, sym ? canonical_offset(c4) : c4)
        cl = findfirst(==(key), keys)
        cl === nothing && (push!(keys, key); cl = length(keys))
        class[t] = cl
        sym && (perm[t] = findfirst(g -> g(key[2]) == c4, G))
    end
    return keys, class, perm
end

"""
    expand_table(nt::NearTables, t) -> Matrix{Float64}

Table `t` in full, from its class representative.
"""
function expand_table(nt::NearTables, t::Int)
    nt.class[t] == 0 && throw(ArgumentError("no table $t"))
    π = view(nt.nodes, :, nt.perm[t])
    s = view(nt.sgn, :, nt.perm[t])
    T = similar(nt.reps[nt.class[t]])
    T[π, π] = nt.reps[nt.class[t]] .* s .* transpose(s)
    return T
end

"""
    expand_tables(nt::NearTables) -> NearTables

Every table in full, as a class of its own: an application then permutes nothing.
"""
function expand_tables(nt::NearTables{T}) where {T}
    nt.permuted || return nt
    ts = findall(!=(0), nt.class)
    class = zeros(Int, length(nt.class))
    class[ts] = 1:length(ts)
    id = findfirst(g -> view(nt.nodes, :, g) == axes(nt.nodes, 1) && all(==(1), view(nt.sgn, :, g)), axes(nt.nodes, 2))
    return NearTables{T}(nt.q, nt.ncomp, [expand_table(nt, t) for t in ts], [nt.fine[nt.class[t]] for t in ts],
                         [nt.coarse[nt.class[t]] for t in ts], class, fill(id, length(class)), nt.nodes, nt.sgn, nt.invnodes,
                         nt.invsgn, false)
end

# ---- a truncated basis: the Chebyshev coefficients of total degree ≤ n ----
#
# A leaf's polynomial (degree < q in each variable) is kept as its tensor Chebyshev
# coefficients c_k, k ∈ [0, q-1]^D, restricted to S = {k : k₁ + … + k_D ≤ n}. With
# A the values at the q^D nodes → the coefficients in S and V the coefficients in S →
# the values at the nodes, every operator of the plan becomes A·(operator)·V on the
# side it acts on (docs/boxcode.md). S is downward closed, so the restriction of a
# polynomial in S to a child box is in S, and a signed permutation of the axes maps S
# to itself: T_k(-x) = (-1)^k·T_k(x), the nodes are symmetric, and the
# permutation of the values is one of the coefficients with the signs (-1)^k of the
# reflected axes (`coefficient_tables`).

"""
    coefficient_set(Val(D), q, n) -> Vector{Int}

The tensor Chebyshev coefficients of total degree ≤ `n` (and `< q` in each
variable), as linear indices of the `q^D` tensor (coordinate 1 fastest), in that
order: the constant first.
"""
coefficient_set(::Val{D}, q::Int, n::Int) where {D} =
    [j for (j, I) in enumerate(CartesianIndices(ntuple(_ -> q, Val(D)))) if sum(Tuple(I)) - D <= n]

"""
    coefficient_maps(Val(D), q, n; nodes=:legendre) -> (A, V)

`A` (|S| × q^D): the values at the tensor nodes → the coefficients in `S`
(`coefficient_set`); `V` (q^D × |S|): the coefficients → the values. `A·V = I`,
and `V·A` is the projection onto the polynomials of `S`. `nodes`: the leaves' nodes
(`leaf_points`).
"""
function coefficient_maps(::Val{D}, q::Int, n::Int; nodes::Symbol=:legendre) where {D}
    VI = leaf_vandermonde_inverse(q, Float64; nodes=nodes)
    Vd = chebyshev_vandermonde(leaf_points(q, Float64; nodes=nodes), q)
    S = coefficient_set(Val(D), q, n)
    CI = CartesianIndices(ntuple(_ -> q, Val(D)))
    A = Matrix{Float64}(undef, length(S), q^D)
    V = Matrix{Float64}(undef, q^D, length(S))
    for (r, j) in enumerate(S)
        k = Tuple(CI[j])
        A[r, :] = reduce(kron, reverse([VI[k[d], :] for d in 1:D]))
        V[:, r] = reduce(kron, reverse([Vd[:, k[d]] for d in 1:D]))
    end
    return A, V
end

"""
    coefficient_tables(nt::NearTables, A, V) -> NearTables

The tables of `nt` on the coefficients: each representative `A·T·V` (per
component, `A` and `V` block diagonal), and the permutations of the values as the
signed permutations they are of the coefficients, found as `A·Q_g·V` for the
signed gather `Q_g` of each element (and checked to be one).
"""
function coefficient_tables(nt::NearTables{Float64}, A::Matrix{Float64}, V::Matrix{Float64})
    C = nt.ncomp
    AC = kron(Matrix(1.0I, C, C), A)
    VC = kron(Matrix(1.0I, C, C), V)
    m = size(AC, 1)
    nodes = Matrix{Int}(undef, m, size(nt.nodes, 2))
    sgn = Matrix{Int8}(undef, m, size(nt.nodes, 2))
    for g in axes(nt.nodes, 2)
        Qc = AC * (view(nt.sgn, :, g) .* VC[view(nt.nodes, :, g), :])
        for r in 1:m
            c = argmax(abs.(view(Qc, r, :)))
            v = Qc[r, c]
            (abs(abs(v) - 1) < 1e-8 && sum(abs, view(Qc, r, :)) - abs(v) < 1e-8) ||
                error("the symmetry is not a signed permutation of the coefficients")
            nodes[r, g] = c
            sgn[r, g] = v > 0 ? Int8(1) : Int8(-1)
        end
    end
    invnodes = similar(nodes)
    invsgn = similar(sgn)
    for g in axes(nodes, 2)
        invnodes[view(nodes, :, g), g] = 1:m
        invsgn[view(nodes, :, g), g] = view(sgn, :, g)
    end
    return NearTables{Float64}(nt.q, C, [AC * R * VC for R in nt.reps], nt.fine, nt.coarse, nt.class, nt.perm, nodes, sgn,
                               invnodes, invsgn, nt.permuted)
end

"""
    prolongation(Val(D), q, k, T=Float64; nodes=:legendre) -> q^D × q^D matrix

Values at a box's nodes to the values of the same polynomial at the nodes of its
child `k`: exact for the box's tensor polynomials of degree `< q`. `nodes`: the
leaves' nodes (`leaf_points`).
"""
function prolongation(::Val{D}, q::Int, k::Int, ::Type{T}=Float64; nodes::Symbol=:legendre) where {D,T}
    VI = leaf_vandermonde_inverse(q, T; nodes=nodes)
    δ = child_offsets(Val(D))[k]
    x = leaf_points(q, T; nodes=nodes)
    A = [chebyshev_vandermonde(x ./ 2 .+ (δ[d] - T(0.5)), q) * VI for d in 1:D]
    return reduce(kron, reverse(A))                 # coordinate 1 fastest
end

"""
    basis_integrals(Val(D), q, T=Float64; nodes=:legendre) -> Vector

`ω[j] = ∫ ℓ_j` over the unit box (width 1): the weights of the interpolatory rule on
the tensor nodes (Gauss–Legendre's, or Fejér's first rule on Chebyshev nodes), from
`∫_{-1}^{1} T_a = 2/(1 - a²)` for even `a`.
"""
function basis_integrals(::Val{D}, q::Int, ::Type{T}=Float64; nodes::Symbol=:legendre) where {D,T}
    VI = leaf_vandermonde_inverse(q, T; nodes=nodes)
    i1 = [iseven(a) ? T(2) / (1 - a^2) : zero(T) for a in 0:q-1]
    ω1 = transpose(Matrix(VI)) * i1 ./ 2
    return reduce(kron, ntuple(_ -> ω1, Val(D)))
end
