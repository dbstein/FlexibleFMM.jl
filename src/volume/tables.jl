# Near-field tables of the box code (docs/boxcode.md), 2D, for a scalar kernel with
# `K(λs, λt) = K(s, t) + C·log(λ)` (`log_scaling`):
#
#   T[i, j] = ∫_S K(y, x_i) ℓ_j(y) dy
#
# with x_i the q² first-kind Chebyshev tensor nodes of the unit target box centred
# at the origin and ℓ_j the tensor Lagrange basis on the nodes of the source box S
# (centre c, width ws). Each row is computed as Chebyshev moments of the kernel,
# M[a, b] = ∫_S K(y, x_i) T_{a-1}(ŷ₁) T_{b-1}(ŷ₂) dy, and converted to the nodal basis
# at the end (the 1D inverse Vandermonde has condition number √2).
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

struct TableRules
    q::Int
    glu::Tuple{Vector{Float64},Vector{Float64}}   # u, regular part
    lgu::Tuple{Vector{Float64},Vector{Float64}}   # u, log part (weight -log u)
    glv::Tuple{Vector{Float64},Vector{Float64}}   # v, per panel
    glo::Tuple{Vector{Float64},Vector{Float64}}   # tensor rule of the outside case, per piece
    VI::Matrix{Float64}                           # nodal values → Chebyshev coefficients, 1D
end

"""
    TableRules(q; extra_u=2, extra_v=14, extra_o=10)

The quadrature rules of the order-`q` tables: `q + extra_u` points along `u` (`q`
are exact), `q + extra_v` per panel along `v` and `q + extra_o` per direction on a
piece of the outside case. The defaults leave the tables at rounding level (they do
not change when every rule is enlarged, `test/test_volume_tables.jl`).
"""
function TableRules(q::Int; extra_u::Int=2, extra_v::Int=14, extra_o::Int=10)
    q >= 2 || throw(ArgumentError("the order must be at least 2"))
    return TableRules(q, _gauss_legendre01(q + extra_u), gauss_log01(q + extra_u), _gauss_legendre01(q + extra_v),
                      _gauss_legendre01(q + extra_o), Matrix(chebyshev_vandermonde_inverse(q)))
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
                    Kd = Float64(K(z, d))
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

"""
    near_table(K, clog, rules, c, ws) -> q² × q² Matrix{Float64}

`T[i, j] = ∫_S K(y, x_i) ℓ_j(y) dy` for the source box `S` (centre `c`, width `ws`,
relative to the unit target box at the origin) and the target box's nodes; the
source box is the target box itself or does not contain any of its nodes.
"""
function near_table(K, clog::Float64, r::TableRules, c::SVector{2,Float64}, ws::Float64)
    q = r.q
    xs = chebyshev_tensor_nodes(Val(2), q) ./ 2
    T = Matrix{Float64}(undef, q^2, q^2)
    Threads.@threads :dynamic for ch in _chunks(q^2, 4 * Threads.nthreads())
        _table_rows!(T, K, clog, r, c, ws, xs, ch)
    end
    return T
end
function _table_rows!(T, K, clog, r::TableRules, c, ws, xs, rows)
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

"""
    near_tables(K, Val(2), q) -> (same, fine)

The tables of the unit target box: `same[k]` for the source at colleague slot `k`
(`colleague_offsets`, the box itself included) and `fine[k, j]` for child `j`
(`child_offsets`) of the colleague at slot `k`, a box of half the width (empty for
the box's own slot: a leaf has no children).
"""
function near_tables(K, ::Val{2}, q::Int)
    clog = log_scaling(K)
    clog === nothing && throw(ArgumentError("the box code needs a kernel with a scaling law (`log_scaling`)"))
    ncomp(K, Val(2)) == 1 || throw(ArgumentError("the box code's tables are built for scalar kernels"))
    r = TableRules(q)
    cols = colleague_offsets(Val(2))
    chs = child_offsets(Val(2))
    self = self_colleague_slot(Val(2))
    same = [near_table(K, Float64(clog), r, SVector{2,Float64}(o), 1.0) for o in cols]
    fine = [k == self ? Matrix{Float64}(undef, 0, 0) :
            near_table(K, Float64(clog), r, SVector{2,Float64}(cols[k]) + (SVector{2,Float64}(δ) .- 0.5) ./ 2, 0.5)
            for k in eachindex(cols), δ in chs]
    return same, fine
end

"""
    prolongation(Val(D), q, k, T=Float64) -> q^D × q^D matrix

Values at a box's nodes to the values of the same polynomial at the nodes of its
child `k`: exact for the box's tensor polynomials of degree `< q`.
"""
function prolongation(::Val{D}, q::Int, k::Int, ::Type{T}=Float64) where {D,T}
    VI = chebyshev_vandermonde_inverse(q, T)
    δ = child_offsets(Val(D))[k]
    x = chebyshev_points(q, T)
    A = [chebyshev_vandermonde(x ./ 2 .+ (δ[d] - T(0.5)), q) * VI for d in 1:D]
    return reduce(kron, reverse(A))                 # coordinate 1 fastest
end

"""
    basis_integrals(Val(D), q, T=Float64) -> Vector

`ω[j] = ∫ ℓ_j` over the unit box (width 1): the weights of the Fejér rule on the
tensor nodes, from `∫_{-1}^{1} T_a = 2/(1 - a²)` for even `a`.
"""
function basis_integrals(::Val{D}, q::Int, ::Type{T}=Float64) where {D,T}
    VI = chebyshev_vandermonde_inverse(q, T)
    i1 = [iseven(a) ? T(2) / (1 - a^2) : zero(T) for a in 0:q-1]
    ω1 = transpose(Matrix(VI)) * i1 ./ 2
    return reduce(kron, ntuple(_ -> ω1, Val(D)))
end
