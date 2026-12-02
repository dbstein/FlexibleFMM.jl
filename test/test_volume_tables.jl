# The box code's quadrature rules and near-field tables against exact results:
# moments, the closed form for a constant density, Green's third identity for
# polynomial densities, and the identity between a box's table and its children's.
using FlexibleFMM: gauss_log01, _gauss_legendre01, graded_panels, TableRules, near_table, near_tables,
    prolongation, basis_integrals, _moments_inside!, _mode_apply!, _tensor_apply!,
    chebyshev_tensor_nodes, chebyshev_points, chebyshev_values_derivatives2, chebyshev_vandermonde,
    chebyshev_vandermonde_inverse, colleague_offsets, child_offsets

# ∫∫ ½·log(s² + t²) ds dt has this antiderivative, C¹ across the axes
function _log_antiderivative(s, t)
    (s == 0 || t == 0) && return 0.0
    return 0.5 * (s * t * log(s^2 + t^2) - 3s * t + s^2 * atan(t / s) + t^2 * atan(s / t))
end
# exact ∫_S -log|y - x|/2π dy over the box of centre c and width ws
function laplace_box_potential(x, c, ws)
    a1, b1 = c[1] - ws / 2 - x[1], c[1] + ws / 2 - x[1]
    a2, b2 = c[2] - ws / 2 - x[2], c[2] + ws / 2 - x[2]
    F = _log_antiderivative
    return -(F(b1, b2) - F(a1, b2) - F(b1, a2) + F(a1, a2)) / (2π)
end

# Gauss–Legendre of g over [a, b], refined towards the parameter t0 of a point at distance d0
function graded_integral(g, a, b, t0, d0, gx, gw)
    acc = 0.0
    stack = [(a, b)]
    while !isempty(stack)
        lo, hi = pop!(stack)
        len = hi - lo
        if hypot(max(lo - t0, 0.0, t0 - hi), d0) >= len
            for k in eachindex(gx)
                acc += len * gw[k] * g(lo + len * gx[k])
            end
        else
            mid = (lo + hi) / 2
            push!(stack, (lo, mid)); push!(stack, (mid, hi))
        end
    end
    return acc
end
# The volume potential at x of the density -ΔP on the box (c, ws), P = T_a(ŷ₁)T_b(ŷ₂),
# by Green's third identity: ∫_S G(-ΔP) = P(x)·[x ∈ S] - ∮_∂S (G ∂ₙP - P ∂ₙG) ds,
# G = -log|x - y|/2π: four smooth one-dimensional integrals.
function green_reference(x, c, ws, a::Int, b::Int, q::Int)
    gx, gw = _gauss_legendre01(40)
    s = 2 / ws
    function Pg(y)
        t1, d1, _ = chebyshev_values_derivatives2(Val(q), (y[1] - c[1]) * s)
        t2, d2, _ = chebyshev_values_derivatives2(Val(q), (y[2] - c[2]) * s)
        return t1[a+1] * t2[b+1], P2(s * d1[a+1] * t2[b+1], s * t1[a+1] * d2[b+1])
    end
    total = all(abs.(x .- c) .< ws / 2) ? Pg(x)[1] : 0.0
    lo = c .- ws / 2
    hi = c .+ ws / 2
    edges = ((P2(lo[1], lo[2]), P2(1, 0), P2(0, -1)), (P2(lo[1], hi[2]), P2(1, 0), P2(0, 1)),
             (P2(lo[1], lo[2]), P2(0, 1), P2(-1, 0)), (P2(hi[1], lo[2]), P2(0, 1), P2(1, 0)))
    for (p0, τ, n) in edges
        g = function (t)
            y = p0 + t * τ
            P, gP = Pg(y)
            d = y - x
            r2 = dot(d, d)
            return -log(r2) / (4π) * dot(gP, n) + P * dot(d, n) / (2π * r2)
        end
        total -= graded_integral(g, 0.0, ws, dot(x - p0, τ), abs(dot(x - p0, n)), gx, gw)
    end
    return total
end
function neg_laplacian_cheb(y, c, ws, a::Int, b::Int, q::Int)
    s = 2 / ws
    t1, _, e1 = chebyshev_values_derivatives2(Val(q), (y[1] - c[1]) * s)
    t2, _, e2 = chebyshev_values_derivatives2(Val(q), (y[2] - c[2]) * s)
    return -s^2 * (e1[a+1] * t2[b+1] + t1[a+1] * e2[b+1])
end

@testset "the scaling law of the kernel" begin
    K = Laplace2D()
    @test log_scaling(K) ≈ -1 / (2π)
    @test log_scaling(Helmholtz2D(1.0)) === nothing
    s, t = P2(0.3, -0.2), P2(-0.7, 0.45)
    for λ in (0.01, 0.5, 3.0)
        @test K(λ * s, λ * t) ≈ K(s, t) + log_scaling(K) * log(λ) rtol = 1e-14
    end
end

@testset "one-dimensional rules" begin
    for n in (1, 2, 6, 12, 18, 26)
        t, λ = gauss_log01(n)
        @test all(0 .< t .< 1) && all(λ .> 0) && issorted(t)
        # exact for degree ≤ 2n-1 against ∫₀¹ u^k (-log u) du = 1/(k+1)²
        @test maximum(abs(sum(λ .* t .^ k) * (k + 1)^2 - 1) for k in 0:2n-1) < 5e-15
        x, w = _gauss_legendre01(n)
        @test maximum(abs(sum(w .* x .^ k) * (k + 1) - 1) for k in 0:2n-1) < 2e-14
    end
    # the rule is not exact one degree higher
    t, λ = gauss_log01(4)
    @test abs(sum(λ .* t .^ 8) * 81 - 1) > 1e-6
    for ratio in (2.0, 1.0, 0.3, 0.0024)
        ps = graded_panels(ratio)
        @test first(ps)[1] == 0 && last(ps)[2] == 1
        @test all(ps[k][2] == ps[k+1][1] for k in 1:length(ps)-1)
        # every panel at least its own length away from ±i·ratio
        @test all(hypot(a, ratio) >= b - a for (a, b) in ps)
    end
    @test_throws ArgumentError graded_panels(0.0)
end

@testset "tensor helpers" begin
    rng = MersenneTwister(3)
    for q in (3, 6), D in (1, 2, 3)
        As = ntuple(_ -> randn(rng, q, q), D)
        v = randn(rng, q^D)
        out = similar(v); tmp = similar(v)
        v0 = copy(v)
        _tensor_apply!(out, As, v, tmp, q)
        @test v == v0
        @test out ≈ reduce(kron, reverse(As)) * v rtol = 1e-13
    end
    for q in (4, 9)
        # prolongation reproduces polynomials of degree < q at the children's nodes
        x = chebyshev_tensor_nodes(Val(2), q)
        p(z) = (0.3 + z[1] - 0.5z[1]^(q - 1)) * (1 - 0.7z[2]^(q - 1) + z[2]^2)
        for (k, δ) in enumerate(child_offsets(Val(2)))
            xc = [z ./ 2 .+ (P2(δ) .- 0.5) for z in x]
            @test prolongation(Val(2), q, k) * p.(x) ≈ p.(xc) rtol = 1e-12
        end
        ω = basis_integrals(Val(2), q)
        @test sum(ω) ≈ 1 rtol = 1e-14
        # ∫ over [-½, ½]² of (2x)^a (2y)^b = 1/((a+1)(b+1)) for even a, b
        for a in 0:2:q-1, b in 0:2:q-1
            @test dot(ω, [z[1]^a * z[2]^b for z in x]) ≈ 1 / ((a + 1) * (b + 1)) rtol = 1e-12
        end
    end
end

@testset "near tables, order $q" for q in (4, 8, 12)
    K = Laplace2D()
    xs = chebyshev_tensor_nodes(Val(2), q) ./ 2
    cols = colleague_offsets(Val(2))
    chs = child_offsets(Val(2))
    same, fine = near_tables(K, Val(2), q)
    @test length(same) == 9 && size(fine) == (9, 4) && isempty(fine[5, 1])
    fc(k, j) = P2(cols[k]) + (P2(chs[j]) .- 0.5) ./ 2
    # a constant density against the closed form: all 9 + 32 tables, all rows
    e = 0.0
    for k in 1:9, i in 1:q^2
        e = max(e, abs(sum(view(same[k], i, :)) - laplace_box_potential(xs[i], P2(cols[k]), 1.0)))
        k == 5 && continue
        for j in 1:4
            e = max(e, abs(sum(view(fine[k, j], i, :)) - laplace_box_potential(xs[i], fc(k, j), 0.5)))
        end
    end
    @test e < 2e-14
    # polynomial densities -Δ(T_a T_b) against Green's identity: the box itself, an edge and
    # a corner neighbour, a touching and a separated fine box
    e = 0.0
    for (T, c, ws) in ((same[5], P2(0, 0), 1.0), (same[6], P2(1, 0), 1.0), (same[9], P2(1, 1), 1.0),
                       (fine[6, 1], fc(6, 1), 0.5), (fine[6, 2], fc(6, 2), 0.5), (fine[1, 4], fc(1, 4), 0.5))
        ys = [c + ws * x for x in xs]
        for a in 0:q-1, b in 0:q-1
            (a + 2b) % 5 == 0 || continue
            dens = [neg_laplacian_cheb(y, c, ws, a, b, q) for y in ys]
            u = T * dens
            scale = max(1.0, maximum(abs, dens))
            for i in 1:7:q^2
                e = max(e, abs(u[i] - green_reference(xs[i], c, ws, a, b, q)) / scale)
            end
        end
    end
    @test e < 2e-14
    # a colleague's table is the sum of its children's after restriction: the same integral
    for k in (1, 2, 3, 4, 6, 7, 8, 9)
        @test maximum(abs, sum(fine[k, j] * prolongation(Val(2), q, j) for j in 1:4) - same[k]) < 2e-15
    end
    # the tables do not move when every rule is enlarged
    r = TableRules(q; extra_u=6, extra_v=24, extra_o=20)
    clog = log_scaling(K)
    @test maximum(abs, near_table(K, clog, r, P2(0, 0), 1.0) - same[5]) < 2e-15
    @test maximum(abs, near_table(K, clog, r, P2(1, 0), 1.0) - same[6]) < 2e-15
    @test maximum(abs, near_table(K, clog, r, fc(6, 1), 0.5) - fine[6, 1]) < 2e-15
    # the tables are symmetric under the reflection of both boxes (x₁ → -x₁): slot 4 ↔ 6
    refl = [q + 1 - a + (b - 1) * q for b in 1:q for a in 1:q]
    @test same[4] ≈ same[6][refl, refl] rtol = 1e-12
end

@testset "table errors" begin
    @test_throws ArgumentError near_tables(Helmholtz2D(1.0), Val(2), 4)
    @test_throws ArgumentError near_tables(Stokeslet2D(), Val(2), 4)
    @test_throws ArgumentError TableRules(1)
    r = TableRules(4)
    M = zeros(4, 4)
    @test_throws ArgumentError _moments_inside!(M, Laplace2D(), -1 / (2π), P2(0.5, 0.0), P2(0, 0), 1.0, r, zeros(4), zeros(4))
end
