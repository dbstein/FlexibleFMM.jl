# The box code's quadrature rules and near-field tables against exact results:
# moments, the closed form for a constant density, Green's third identity for
# polynomial densities, the identity between a box's table and its children's, and
# every table of a symmetry class against the table computed on its own; in two and
# in three dimensions, and for the Stokeslets. The lowest orders here; the higher ones in
# test/extended/boxcode_tables.jl.
using FlexibleFMM: gauss_log01, _gauss_legendre01, graded_panels, TableRules, TableWork3, near_table, near_tables,
    expand_table, expand_tables, node_permutations, row_permutations, hyperoctahedral_group, prolongation, basis_integrals, _moments_inside!, _mode_apply!,
    _tensor_apply!, chebyshev_points, chebyshev_values_derivatives2, chebyshev_vandermonde,
    chebyshev_vandermonde_inverse, colleague_offsets, child_offsets, AbstractKernel, leaf_points, leaf_tensor_nodes,
    leaf_vandermonde_inverse, _gauss_legendre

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

# ∫∫ s²/(s² + t²) and ∫∫ st/(s² + t²) have these antiderivatives
_xx_antiderivative(s, t) = (s == 0 || t == 0) ? 0.0 : s^2 / 2 * atan(t / s) + s * t / 2 - t^2 / 2 * atan(s / t)
_xy_antiderivative(s, t) = (r2 = s^2 + t^2; r2 == 0 ? 0.0 : r2 * (log(r2) - 1) / 4)
# exact ∫_S K(y, x) dy of the 2D Stokeslet over the box of centre c and width ws
function stokeslet_box_potential(x, c, ws)
    lo = c .- ws / 2 .- x
    hi = c .+ ws / 2 .- x
    box(F) = F(hi[1], hi[2]) - F(lo[1], hi[2]) - F(hi[1], lo[2]) + F(lo[1], lo[2])
    L = -box(_log_antiderivative)
    xx = box(_xx_antiderivative)
    yy = box((s, t) -> _xx_antiderivative(t, s))
    xy = box(_xy_antiderivative)
    return SMatrix{2,2}(L + xx, xy, xy, L + yy) / (4π)
end
# exact ∫_S K(y, x) dy of the 3D Stokeslet over the cube: with s = y - x, s_a s_b/r³ = δ_ab/r - ∂_a(s_b/r),
# so the second term is a sum over the faces, in closed form at the corners
function stokeslet_cube_potential(x, c, ws)
    lo = c .- ws / 2 .- x
    hi = c .+ ws / 2 .- x
    lg(p, r, a, b) = p + r > 0.5r ? log(p + r) : log((a^2 + b^2) / (r - p))
    corners(h) = sum((-1)^(k1 + k2 + k3 + 1) * h(P3(k1 == 1 ? hi[1] : lo[1], k2 == 1 ? hi[2] : lo[2], k3 == 1 ? hi[3] : lo[3]))
                     for k1 in 0:1, k2 in 0:1, k3 in 0:1)
    I0 = corners(s -> _rinv_antiderivative(s[1], s[2], s[3]))
    function second(a, b)                         # ∫ s_a s_b / r³
        if a == b
            b1, c1 = a == 1 ? (2, 3) : a == 2 ? (1, 3) : (1, 2)
            h = function (s)                      # s_a·∫∫ 1/r over the face s_a = const
                r = norm(s)
                r == 0 && return 0.0
                acc = 0.0
                s[b1] != 0 && (acc += s[b1] * lg(s[c1], r, s[a], s[b1]))
                s[c1] != 0 && (acc += s[c1] * lg(s[b1], r, s[a], s[c1]))
                s[a] != 0 && (acc -= s[a] * atan(s[b1] * s[c1] / (s[a] * r)))
                return s[a] * acc
            end
            return I0 - corners(h)
        else
            c1 = 6 - a - b
            h = function (s)                      # ∫∫ s_b/r over the face s_a = const
                r = norm(s)
                r == 0 && return 0.0
                A2 = s[a]^2 + s[b]^2
                return (s[c1] * r + (A2 == 0 ? 0.0 : A2 * lg(s[c1], r, s[a], s[b]))) / 2
            end
            return -corners(h)
        end
    end
    return SMatrix{3,3}(ntuple(k -> (a = (k - 1) % 3 + 1; b = (k - 1) ÷ 3 + 1; ((a == b) * I0 + second(a, b)) / (8π)), 9))
end

# A kernel with the scaling law of the logarithm and none of the symmetries but the
# reflections: -log|A(t - s)|/2π, A = diag(1, a). Its potential of a box is that of
# the Laplace kernel on the box stretched by A, over a.
struct StretchedLog <: AbstractKernel
    a::Float64
end
(K::StretchedLog)(s, t) = -log((t[1] - s[1])^2 + K.a^2 * (t[2] - s[2])^2) / (4π)
FlexibleFMM.log_scaling(::StretchedLog) = -1 / (2π)
function stretched_box_potential(K::StretchedLog, x, c, ws)
    a1, b1 = c[1] - ws / 2 - x[1], c[1] + ws / 2 - x[1]
    a2, b2 = K.a * (c[2] - ws / 2 - x[2]), K.a * (c[2] + ws / 2 - x[2])
    F = _log_antiderivative
    return -(F(b1, b2) - F(a1, b2) - F(b1, a2) + F(a1, a2)) / (2π * K.a)
end

# Gauss–Legendre of g over the rectangle (a, a + s), refined towards the point of parameters t0 at distance d0
function graded_integral2(g, a::P2, s::P2, t0::P2, d0, gx, gw)
    acc = 0.0
    stack = [(a, s)]
    while !isempty(stack)
        lo, sd = pop!(stack)
        if hypot(norm(max.(lo .- t0, 0.0, t0 .- (lo .+ sd))), d0) >= maximum(sd)
            for k2 in eachindex(gx), k1 in eachindex(gx)
                acc += prod(sd) * gw[k1] * gw[k2] * g(lo + sd .* P2(gx[k1], gx[k2]))
            end
        else
            h = sd ./ 2
            for k2 in 0:1, k1 in 0:1
                push!(stack, (lo + h .* P2(k1, k2), h))
            end
        end
    end
    return acc
end
# The volume potential at x of the density -ΔP on the cube (c, ws), P = T_a T_b T_c, by Green's third
# identity as in two dimensions, G = 1/(4π|x - y|): six smooth two-dimensional integrals.
function green_reference3(x, c, ws, abc, q::Int)
    gx, gw = _gauss_legendre01(24)
    s = 2 / ws
    function Pg(y)
        v = ntuple(d -> chebyshev_values_derivatives2(Val(q), (y[d] - c[d]) * s), 3)
        t = ntuple(d -> v[d][1][abc[d]+1], 3)
        dt = ntuple(d -> s * v[d][2][abc[d]+1], 3)
        return prod(t), P3(dt[1] * t[2] * t[3], t[1] * dt[2] * t[3], t[1] * t[2] * dt[3])
    end
    total = all(abs.(x .- c) .< ws / 2) ? Pg(x)[1] : 0.0
    lo = c .- ws / 2
    for d in 1:3, side in (-1, 1)
        d1, d2 = d == 1 ? (2, 3) : d == 2 ? (1, 3) : (1, 2)
        n = P3(ntuple(k -> k == d ? side : 0, 3))
        cd = c[d] + side * ws / 2
        g = function (t)
            y = P3(ntuple(k -> k == d ? cd : k == d1 ? t[1] : t[2], 3))
            P, gP = Pg(y)
            dv = y - x
            r = norm(dv)
            return dot(gP, n) / (4π * r) + P * dot(dv, n) / (4π * r^3)
        end
        total -= graded_integral2(g, P2(lo[d1], lo[d2]), P2(ws, ws), P2(x[d1], x[d2]), abs(x[d] - cd), gx, gw)
    end
    return total
end
function neg_laplacian_cheb3(y, c, ws, abc, q::Int)
    s = 2 / ws
    v = ntuple(d -> chebyshev_values_derivatives2(Val(q), (y[d] - c[d]) * s), 3)
    t = ntuple(d -> v[d][1][abc[d]+1], 3)
    e = ntuple(d -> v[d][3][abc[d]+1], 3)
    return -s^2 * (e[1] * t[2] * t[3] + t[1] * e[2] * t[3] + t[1] * t[2] * e[3])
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

# ---- the tables of an order: their errors against the references above ----
#
# Each function returns the errors of the tables of one order, which the test sets below
# assert at the lowest orders; test/extended/boxcode_tables.jl runs the higher ones.

# The Laplace tables in 2D: a constant density against the closed form (all 9 + 32 + 32
# tables, all rows); polynomial densities against Green's identity; a colleague's table
# against its children's; a coarse table against the tables of the coarse box's children;
# the tables under enlarged rules; every table against the table computed on its own
function table_errors_2d(q, nodes)
    K = Laplace2D()
    xs = leaf_tensor_nodes(Val(2), q; nodes=nodes) ./ 2
    cols = colleague_offsets(Val(2))
    chs = child_offsets(Val(2))
    nt = near_tables(K, Val(2), q; nodes=nodes)
    same = [expand_table(nt, k) for k in 1:9]
    fine = [k == 5 ? zeros(0, 0) : expand_table(nt, 9 + (j - 1) * 9 + k) for k in 1:9, j in 1:4]
    coarse = [k == 5 ? zeros(0, 0) : expand_table(nt, 45 + (j - 1) * 9 + k) for k in 1:9, j in 1:4]
    fc(k, j) = P2(cols[k]) + (P2(chs[j]) .- 0.5) ./ 2
    # the colleague at slot k of the parent of a box that is the parent's child j
    cc(k, j) = 2 .* P2(cols[k]) .- P2(chs[j]) .+ 0.5
    constant = 0.0
    for k in 1:9, i in 1:q^2
        constant = max(constant, abs(sum(view(same[k], i, :)) - laplace_box_potential(xs[i], P2(cols[k]), 1.0)))
        k == 5 && continue
        for j in 1:4
            constant = max(constant, abs(sum(view(fine[k, j], i, :)) - laplace_box_potential(xs[i], fc(k, j), 0.5)))
            constant = max(constant, abs(sum(view(coarse[k, j], i, :)) - laplace_box_potential(xs[i], cc(k, j), 2.0)))
        end
    end
    # polynomial densities -Δ(T_a T_b): the box itself, an edge and a corner neighbour, a touching and a separated
    # fine box, a touching and a separated coarse box at an edge and at a corner
    green = 0.0
    for (T, c, ws) in ((same[5], P2(0, 0), 1.0), (same[6], P2(1, 0), 1.0), (same[9], P2(1, 1), 1.0),
                       (fine[6, 1], fc(6, 1), 0.5), (fine[6, 2], fc(6, 2), 0.5), (fine[1, 4], fc(1, 4), 0.5),
                       (coarse[6, 2], cc(6, 2), 2.0), (coarse[6, 1], cc(6, 1), 2.0), (coarse[1, 1], cc(1, 1), 2.0),
                       (coarse[1, 4], cc(1, 4), 2.0))
        ys = [c + ws * x for x in xs]
        for a in 0:q-1, b in 0:q-1
            (a + 2b) % 5 == 0 || continue
            dens = [neg_laplacian_cheb(y, c, ws, a, b, q) for y in ys]
            u = T * dens
            scale = max(1.0, maximum(abs, dens))
            for i in 1:7:q^2
                green = max(green, abs(u[i] - green_reference(xs[i], c, ws, a, b, q)) / scale)
            end
        end
    end
    # a colleague's table is the sum of its children's after restriction: the same integral
    children = maximum(maximum(abs, sum(fine[k, j] * prolongation(Val(2), q, j; nodes=nodes) for j in 1:4) - same[k])
                       for k in (1, 2, 3, 4, 6, 7, 8, 9))
    # and a coarse table is the sum of the tables of the coarse box's children, of the box's width, colleagues of the
    # box or separated from it
    r0 = TableRules(q; nodes=nodes)
    clog = log_scaling(K)
    coarse_sum = maximum(((6, 2), (6, 1), (1, 1), (1, 4))) do (k, j)
        S = sum(near_table(K, clog, r0, cc(k, j) .+ (P2(chs[a]) .- 0.5), 1.0) * prolongation(Val(2), q, a; nodes=nodes) for a in 1:4)
        maximum(abs, S - coarse[k, j])
    end
    r = TableRules(q; nodes=nodes, extra_u=6, extra_v=24, extra_o=20)
    enlarged = maximum(maximum(abs, near_table(K, clog, r, c, ws) - T) for (c, ws, T) in
                       ((P2(0, 0), 1.0, same[5]), (P2(1, 0), 1.0, same[6]), (fc(6, 1), 0.5, fine[6, 1]), (cc(6, 2), 2.0, coarse[6, 2])))
    own = max(maximum(maximum(abs, near_table(K, clog, r0, P2(cols[k]), 1.0) - same[k]) for k in 1:9),
              maximum(maximum(abs, near_table(K, clog, r0, fc(k, j), 0.5) - fine[k, j]) for k in 1:9, j in 1:4 if k != 5),
              maximum(maximum(abs, near_table(K, clog, r0, cc(k, j), 2.0) - coarse[k, j]) for k in 1:9, j in 1:4 if k != 5))
    return (; nt, constant, green, children, coarse=coarse_sum, enlarged, own)
end

# The Stokeslet's tables of order q in D dimensions: a constant density against the closed form (every table, every row,
# every pair of components); the trace against the Laplace tables; a colleague's table against its children's; and,
# for the tables `own`, `coarse` and `enlarged` (indices of `nt.class`), each against the table computed on its own,
# the coarse ones against their children's, and under enlarged rules
function stokeslet_table_errors(D, q, own, coarse, enlarged)
    K = D == 2 ? Stokeslet2D() : Stokeslet3D()
    KL = D == 2 ? Laplace2D() : Laplace3D()
    exact = D == 2 ? stokeslet_box_potential : stokeslet_cube_potential
    P = SVector{D,Float64}
    n = q^D; ncol = 3^D; nc = 2^D
    xs = leaf_tensor_nodes(Val(D), q) ./ 2
    cols = colleague_offsets(Val(D)); chs = child_offsets(Val(D))
    nt = near_tables(K, Val(D), q)
    ntL = near_tables(KL, Val(D), q)
    centre(t) = (k = (t - 1) % ncol + 1; j = (t - 1) ÷ ncol;
                 j == 0 ? (P(cols[k]), 1.0) : j <= nc ? (P(cols[k]) + (P(chs[j]) .- 0.5) ./ 2, 0.5) :
                 (2 .* P(cols[k]) .- P(chs[j-nc]) .+ 0.5, 2.0))
    ω = basis_integrals(Val(D), q)
    constant = 0.0; trace = 0.0
    full = Dict{Int,Matrix{Float64}}()
    for t in eachindex(nt.class)
        nt.class[t] == 0 && continue
        T = expand_table(nt, t)
        full[t] = T
        c, ws = centre(t)
        for i in 1:n
            ex = exact(xs[i], c, ws)
            for a in 1:D, b in 1:D
                constant = max(constant, abs(sum(view(T, (a - 1) * n + i, (b-1)*n+1:b*n)) - ex[a, b]))
            end
        end
        # the trace of the Stokeslet is the Laplace kernel (twice it in 3D; plus 1/4π in 2D): every density
        tr = sum(T[(a-1)*n+1:a*n, (a-1)*n+1:a*n] for a in 1:D)
        ref = D == 2 ? expand_table(ntL, t) .+ ws^2 / (4π) .* transpose(ω) : 2 .* expand_table(ntL, t)
        trace = max(trace, maximum(abs, tr - ref))
    end
    children = maximum(maximum(abs, sum(full[ncol+(j-1)*ncol+k] * kron(Matrix(I, D, D), prolongation(Val(D), q, j)) for j in 1:nc) -
                                    full[k]) for k in 1:ncol if k != (ncol + 1) ÷ 2)
    r = TableRules(q, Val(D))
    clog = D == 2 ? log_scaling(K) : 0.0
    own_err = maximum(t -> maximum(abs, near_table(K, clog, r, centre(t)...) - full[t]), own)
    coarse_err = maximum(coarse) do t
        c, ws = centre(t)
        S = sum(near_table(K, clog, r, c .+ (P(chs[a]) .- 0.5), 1.0) * kron(Matrix(I, D, D), prolongation(Val(D), q, a)) for a in 1:nc)
        maximum(abs, S - full[t])
    end
    r2 = D == 2 ? TableRules(q; extra_u=6, extra_v=24, extra_o=20) : TableRules(q, Val(3); extra_u=5, extra_v=18, extra_o=18)
    enlarged_err = maximum(t -> maximum(abs, near_table(K, clog, r2, centre(t)...) - full[t]), enlarged)
    return (; nt, ntL, constant, trace, children, own=own_err, coarse=coarse_err, enlarged=enlarged_err)
end

# The Laplace tables in 3D: a constant density against the closed form (all 27 + 208 + 208 tables, all rows);
# polynomial densities -Δ(T_a T_b T_c) against Green's identity (0.016 s each at order 4), a table of every class,
# `trials` densities (the highest degree, and random ones) at `points` random nodes; with `children`, a
# colleague's table against its children's (the tables then kept in full: 0.9 GB at order 8); and for the tables
# `coarse`, `own` and `enlarged` (indices of `nt.class`), each coarse one against its children's tables, each table
# against the table computed on its own and under enlarged rules
function table_errors_3d(q, coarse, own, enlarged; children::Bool=true, trials::Int=3, points::Int=5)
    K = Laplace3D()
    xs = leaf_tensor_nodes(Val(3), q) ./ 2
    cols = colleague_offsets(Val(3)); chs = child_offsets(Val(3))
    nt = near_tables(K, Val(3), q)
    centre(t) = (k = (t - 1) % 27 + 1; j = (t - 1) ÷ 27;
                 j == 0 ? (P3(cols[k]), 1.0) : j <= 8 ? (P3(cols[k]) + (P3(chs[j]) .- 0.5) ./ 2, 0.5) :
                 (2 .* P3(cols[k]) .- P3(chs[j-8]) .+ 0.5, 2.0))
    constant = 0.0
    full = Dict{Int,Matrix{Float64}}()
    for t in eachindex(nt.class)
        nt.class[t] == 0 && continue
        T = expand_table(nt, t)
        children && (full[t] = T)
        c, ws = centre(t)
        rs = sum(T; dims=2)
        constant = max(constant, maximum(abs(rs[i] - laplace_cube_potential(xs[i], c, ws)) for i in 1:q^3))
    end
    table(t) = children ? full[t] : expand_table(nt, t)
    green = 0.0
    rng = Xoshiro(1)
    for cl in eachindex(nt.reps)
        t = findlast(==(cl), nt.class)
        T = table(t)
        c, ws = centre(t)
        ys = [c + ws * x for x in xs]
        for trial in 1:trials
            abc = trial == 1 ? (q - 1, q - 1, q - 1) : ntuple(_ -> rand(rng, 0:q-1), 3)
            dens = [neg_laplacian_cheb3(y, c, ws, abc, q) for y in ys]
            u = T * dens
            scale = max(1.0, maximum(abs, dens))
            for i in rand(rng, 1:q^3, points)
                green = max(green, abs(u[i] - green_reference3(xs[i], c, ws, abc, q)) / scale)
            end
        end
    end
    child_err = children ? maximum(maximum(abs, sum(full[27+(j-1)*27+k] * prolongation(Val(3), q, j) for j in 1:8) - full[k])
                                   for k in 1:27 if k != 14) : 0.0
    r = TableRules(q, Val(3))
    coarse_err = maximum(coarse; init=0.0) do t
        c, ws = centre(t)
        S = sum(near_table(K, 0.0, r, c .+ (P3(chs[a]) .- 0.5), 1.0) * prolongation(Val(3), q, a) for a in 1:8)
        maximum(abs, S - table(t))
    end
    own_err = maximum(t -> maximum(abs, near_table(K, 0.0, r, centre(t)...) - table(t)), own; init=0.0)
    r2 = TableRules(q, Val(3); extra_u=5, extra_v=18, extra_o=18)
    G = hyperoctahedral_group(Val(3))
    perms = node_permutations(Val(3), q, G)
    enlarged_err = maximum(enlarged) do t
        c, ws = centre(t)
        stab = [g for g in eachindex(G) if G[g](c) == c]
        maximum(abs, near_table(K, 0.0, r2, c, ws, perms[:, stab]) - table(t))
    end
    return (; nt, constant, green, children=child_err, coarse=coarse_err, own=own_err, enlarged=enlarged_err)
end

# ---- the test sets ----

@testset "the scaling law of the kernel" begin
    K = Laplace2D()
    @test log_scaling(K) ≈ -1 / (2π)
    @test log_scaling(Helmholtz2D(1.0)) === nothing
    # the Stokeslet: the logarithm on the diagonal
    KS = Stokeslet2D()
    @test log_scaling(KS) ≈ -1 / (4π)
    @test KS(2.5 * P2(0.3, -0.2), 2.5 * P2(-0.7, 0.45)) ≈ KS(P2(0.3, -0.2), P2(-0.7, 0.45)) + log_scaling(KS) * log(2.5) * I rtol = 4e-15  # measured 3.7e-16
    s, t = P2(0.3, -0.2), P2(-0.7, 0.45)
    @test maximum(λ -> abs(K(λ * s, λ * t) - K(s, t) - log_scaling(K) * log(λ)) / abs(K(λ * s, λ * t)), (0.01, 0.5, 3.0)) < 4e-15  # measured 3.2e-16
end

@testset "one-dimensional rules" begin
    ok = true; elog = 0.0; egl = 0.0
    for n in (1, 2, 6, 12, 18, 26)
        t, λ = gauss_log01(n)
        ok &= all(0 .< t .< 1) && all(λ .> 0) && issorted(t)
        # exact for degree ≤ 2n-1 against ∫₀¹ u^k (-log u) du = 1/(k+1)², Gauss–Legendre against 1/(k+1)
        elog = max(elog, maximum(abs(sum(λ .* t .^ k) * (k + 1)^2 - 1) for k in 0:2n-1))
        x, w = _gauss_legendre01(n)
        egl = max(egl, maximum(abs(sum(w .* x .^ k) * (k + 1) - 1) for k in 0:2n-1))
    end
    @test ok
    @test elog < 2e-14     # measured 1.3e-15
    @test egl < 6e-14      # measured 5.8e-15
    # the rule is not exact one degree higher
    t, λ = gauss_log01(4)
    @test abs(sum(λ .* t .^ 8) * 81 - 1) > 1e-6
    # every panel at least its own length away from ±i·ratio
    @test all((ps = graded_panels(ratio);
               first(ps)[1] == 0 && last(ps)[2] == 1 && all(ps[k][2] == ps[k+1][1] for k in 1:length(ps)-1) &&
               all(hypot(a, ratio) >= b - a for (a, b) in ps)) for ratio in (2.0, 1.0, 0.3, 0.0024))
    @test_throws ArgumentError graded_panels(0.0)
end

@testset "tensor helpers" begin
    rng = Xoshiro(3)
    e = 0.0; unchanged = true
    for q in (3, 6), D in (1, 2, 3)
        As = ntuple(_ -> randn(rng, q, q), D)
        v = randn(rng, q^D)
        out = similar(v); tmp = similar(v)
        v0 = copy(v)
        _tensor_apply!(out, As, v, tmp, q)
        unchanged &= v == v0
        ref = reduce(kron, reverse(As)) * v
        e = max(e, norm(out - ref) / norm(ref))
    end
    @test unchanged
    @test e < 6e-15        # measured 5.4e-16
    eprol = 0.0; eint = 0.0; esum = 0.0
    for q in (4, 9), nodes in (:legendre, :chebyshev)
        # prolongation reproduces polynomials of degree < q at the children's nodes
        x = leaf_tensor_nodes(Val(2), q; nodes=nodes)
        p(z) = (0.3 + z[1] - 0.5z[1]^(q - 1)) * (1 - 0.7z[2]^(q - 1) + z[2]^2)
        for (k, δ) in enumerate(child_offsets(Val(2)))
            xc = [z ./ 2 .+ (P2(δ) .- 0.5) for z in x]
            eprol = max(eprol, norm(prolongation(Val(2), q, k; nodes=nodes) * p.(x) - p.(xc)) / norm(p.(xc)))
        end
        ω = basis_integrals(Val(2), q; nodes=nodes)
        esum = max(esum, abs(sum(ω) - 1))
        # ∫ over [-½, ½]² of (2x)^a (2y)^b = 1/((a+1)(b+1)) for even a, b: up to degree q - 1 on
        # Chebyshev nodes (Fejér), 2q - 1 on Gauss–Legendre ones
        for a in 0:2:(nodes === :legendre ? 2q - 1 : q - 1), b in 0:2:q-1
            eint = max(eint, abs(dot(ω, [z[1]^a * z[2]^b for z in x]) * (a + 1) * (b + 1) - 1))
        end
    end
    @test eprol < 2e-14    # measured 1.3e-15
    @test esum < 3e-15     # measured 2.2e-16
    @test eint < 6e-14     # measured 5.6e-15
end

@testset "the leaves' nodes" begin
    ok = true; egauss = 0.0; evdm = 0.0
    for q in (2, 5, 8, 16)
        t, w = _gauss_legendre(q)
        p = sortperm(t)
        x = leaf_points(q)
        ok &= x == -reverse(x) && issorted(x)
        egauss = max(egauss, maximum(abs, x - t[p]), maximum(abs, basis_integrals(Val(1), q) - w[p] ./ 2))  # the Gauss weights
        ok &= leaf_points(q; nodes=:chebyshev) == chebyshev_points(q)
        ok &= leaf_vandermonde_inverse(q; nodes=:chebyshev) == chebyshev_vandermonde_inverse(q)
        for nodes in (:legendre, :chebyshev)
            evdm = max(evdm, maximum(abs, leaf_vandermonde_inverse(q; nodes=nodes) * chebyshev_vandermonde(leaf_points(q; nodes=nodes), q) - I))
        end
        ok &= leaf_points(q, Float32) == Float32.(x)
    end
    @test ok
    @test egauss < 2e-14   # measured 1.4e-15
    @test evdm < 3e-14     # measured 2.9e-15
    @test leaf_tensor_nodes(Val(2), 3)[4] == P2(leaf_points(3)[1], leaf_points(3)[2])
    @test_throws ArgumentError leaf_points(4; nodes=:lobatto)
    @test_throws ArgumentError near_tables(Laplace2D(), Val(2), 4; nodes=:gauss)
end

@testset "near tables, order $q, $nodes nodes" for (q, nodes) in ((4, :chebyshev), (8, :legendre))
    e = table_errors_2d(q, nodes)
    nt = e.nt
    # 3 classes of colleagues (the box, an edge, a corner), 5 of their children and 5 of the colleagues of the
    # box's parent; none for the box's own children or for the parent
    @test length(nt.reps) == 13 && count(nt.fine) == count(nt.coarse) == 5 && !any(nt.fine .& nt.coarse)
    @test length(nt.class) == 9 * 9 && findall(iszero, nt.class) == 9 .+ 9 .* (0:7) .+ 5
    @test e.constant < 2e-14       # measured 1.9e-15
    @test e.green < 8e-15          # measured 7.8e-16
    @test e.children < 6e-16       # measured 5.6e-17
    @test e.coarse < 5e-15         # measured 5.0e-16
    @test e.enlarged < 2e-15       # measured 1.2e-16
    @test e.own < 6e-15            # measured 6.0e-16
end

@testset "node permutations" begin
    ok = true; e = 0.0
    for D in (2, 3), q in (3, 4), nodes in (:legendre, :chebyshev)
        G = hyperoctahedral_group(Val(D))
        P = node_permutations(Val(D), q, G)
        x = leaf_tensor_nodes(Val(D), q; nodes=nodes)
        ok &= size(P) == (q^D, length(G)) && all(sort(P[:, g]) == 1:q^D for g in eachindex(G))
        e = max(e, maximum(norm(x[P[i, g]] - G[g](x[i])) for g in eachindex(G), i in 1:q^D))
        # the integrals of the basis functions do not see them
        ω = basis_integrals(Val(D), q; nodes=nodes)
        e = max(e, maximum(maximum(abs, ω[P[:, g]] - ω) for g in eachindex(G)))
    end
    @test ok
    @test e < 3e-15        # measured 2.1e-16
end

@testset "the permutations of a vector field's values, D = $D" for D in (2, 3)
    q = 3
    n = q^D
    G = hyperoctahedral_group(Val(D))
    rows, sgn = row_permutations(Val(D), q, G, D)
    @test all(sort(rows[:, g]) == 1:D*n for g in eachindex(G)) && all(abs.(sgn) .== 1)
    r1, s1 = row_permutations(Val(D), q, G, 1)
    @test r1 == node_permutations(Val(D), q, G) && all(s1 .== 1)
    @test_throws ArgumentError row_permutations(Val(D), q, G, D + 1)
    # the values of x ↦ g·v(g⁻¹x) at the nodes are those of v, permuted with the signs
    x = leaf_tensor_nodes(Val(D), q)
    v(z) = SVector{D}(ntuple(a -> sin(a + z[1]) + a * z[D]^2 - z[1] * z[D], D))
    V = [v(x[i])[a] for a in 1:D for i in 1:n]
    P = node_permutations(Val(D), q, G)
    e = 0.0
    for g in eachindex(G)
        W = Vector{Float64}(undef, D * n)
        for i in 1:n, a in 1:D
            W[(a-1)*n+P[i, g]] = G[g](v(x[i]))[a]
        end
        e = max(e, maximum(abs, W[rows[:, g]] - sgn[:, g] .* V))
    end
    @test e < 1e-14        # measured 0: a permutation with signs
end

# in 2D every table; in 3D (where each table on its own takes 0.1 s at order 3) the self, a face, a fine and a coarse
# table on their own, one coarse table against its children's and the self table under enlarged rules
@testset "Stokeslet tables, D = $D, order $q" for (D, q, own, coarse, enlarged) in
        ((2, 4, (1, 2, 5, 6, 9, 10, 12, 20, 45, 46, 51, 63, 65, 81), (46, 51, 63, 81), (5, 1)),
         (3, 3, (14, 5, 27 + 3, 243 + 27 * 3 + 15), (243 + 27 * 3 + 15,), (14,)))
    e = stokeslet_table_errors(D, q, own, coarse, enlarged)
    @test e.nt.ncomp == D && size(e.nt.reps[1]) == (D * q^D, D * q^D) && e.nt.class == e.ntL.class
    @test e.constant < 4e-14       # measured 3.1e-15 (D = 3), 5.6e-16 (D = 2)
    @test e.trace < 2e-14          # measured 1.1e-15, 2.1e-16
    @test e.children < 3e-16       # measured 2.6e-17, 2.1e-17
    @test e.own < 2e-15            # measured 1.1e-16, 6.4e-17
    @test e.coarse < 2e-15         # measured 4.3e-17, 1.5e-16
    @test e.enlarged < 9e-15       # measured 8.8e-16, 1.3e-16
end

@testset "a kernel without the symmetries: every table its own class" begin
    K = StretchedLog(1.25)
    q = 6
    @test !FlexibleFMM.covariant(K)
    nt = near_tables(K, Val(2), q)
    @test length(nt.reps) == 73 && all(==(nt.perm[1]), nt.perm) && nt.nodes[:, nt.perm[1]] == 1:q^2
    @test !nt.permuted && expand_tables(nt) === nt
    xs = leaf_tensor_nodes(Val(2), q) ./ 2
    cols = colleague_offsets(Val(2)); chs = child_offsets(Val(2))
    e = 0.0
    for t in 1:81
        nt.class[t] == 0 && continue
        k = (t - 1) % 9 + 1; j = (t - 1) ÷ 9
        c, ws = j == 0 ? (P2(cols[k]), 1.0) : j <= 4 ? (P2(cols[k]) + (P2(chs[j]) .- 0.5) ./ 2, 0.5) :
                (2 .* P2(cols[k]) .- P2(chs[j-4]) .+ 0.5, 2.0)
        rs = sum(expand_table(nt, t); dims=2)
        e = max(e, maximum(abs(rs[i] - stretched_box_potential(K, xs[i], c, ws)) for i in 1:q^2))
    end
    @test e < 2e-14        # measured 1.2e-15
end

@testset "the tables in full: $(nameof(typeof(K)))" for (K, D, q) in ((Laplace2D(), 2, 5), (Laplace3D(), 3, 3), (Stokeslet2D(), 2, 4), (Stokeslet3D(), 3, 3))
    nt = near_tables(K, Val(D), q)
    ne = expand_tables(nt)
    @test nt.permuted && !ne.permuted && expand_tables(ne) === ne
    ts = findall(!=(0), nt.class)
    @test length(ne.reps) == length(ts) == 3^D + 2 * (3^D - 1) * 2^D
    @test ne.class[ts] == 1:length(ts) && all(iszero, ne.class[setdiff(eachindex(ne.class), ts)])
    @test all(ne.reps[ne.class[t]] == expand_table(nt, t) == expand_table(ne, t) for t in ts)
    @test all(ne.fine[ne.class[t]] == (3^D < t <= 3^D * (1 + 2^D)) for t in ts)
    @test all(ne.coarse[ne.class[t]] == (t > 3^D * (1 + 2^D)) for t in ts)
    @test all(view(ne.nodes, :, p) == axes(ne.nodes, 1) && all(==(1), view(ne.sgn, :, p)) for p in ne.perm)
end

# order 4: Green's identity for two densities at two nodes of a table of each class, two coarse tables (one touching,
# one separated) against their children's tables, the self, a face, a fine and a coarse table on their own, and four
# tables under enlarged rules
@testset "3D near tables, order 4" begin
    e = table_errors_3d(4, (243 + 27 * 3 + 15, 243 + 27), (14, 5, 27 + 3, 243 + 27 * 3 + 15), (14, 15, 27 + 15, 243 + 27 * 3 + 15);
                        trials=2, points=2)
    nt = e.nt
    # 4 classes of colleagues (the box, a face, an edge, a corner), 9 of their children and 9 of the colleagues of
    # the box's parent
    @test length(nt.reps) == 22 && count(nt.fine) == count(nt.coarse) == 9 && length(nt.class) == 27 * 17
    @test findall(iszero, nt.class) == 27 .+ 27 .* (0:15) .+ 14
    @test e.constant < 4e-14       # measured 3.2e-15
    @test e.green < 2e-14          # measured 1.2e-15
    @test e.children < 2e-16       # measured 1.3e-17
    @test e.coarse < 5e-16         # measured 4.5e-17
    @test e.own < 2e-15            # measured 1.8e-16
    @test e.enlarged < 3e-15       # measured 3.0e-16
end

@testset "table errors" begin
    @test_throws ArgumentError near_tables(Helmholtz2D(1.0), Val(2), 4)
    @test_throws ArgumentError near_tables((s, t) -> SMatrix{1,2}(1.0, 2.0), Val(2), 4)       # neither scalar nor D × D
    @test_throws ArgumentError TableRules(1)
    r = TableRules(4)
    M = zeros(4, 4)
    @test_throws ArgumentError _moments_inside!(M, Laplace2D(), -1 / (2π), P2(0.5, 0.0), P2(0, 0), 1.0, r, zeros(4), zeros(4))
    @test_throws ArgumentError near_tables(Yukawa3D(1.0), Val(3), 4)
    @test_throws ArgumentError TableRules(1, Val(3))
    r3 = TableRules(4, Val(3))
    @test_throws ArgumentError _moments_inside!(zeros(4, 4, 4), Laplace3D(), P3(0.5, 0.0, 0.0), P3(0, 0, 0), 1.0, r3,
                                                TableWork3(4, length(r3.glo[1])))
    @test_throws DimensionMismatch near_table(Laplace3D(), 0.0, r3, P3(1, 0, 0), 1.0, reshape(collect(1:27), :, 1))
    @test_throws ArgumentError expand_table(near_tables(Laplace2D(), Val(2), 4), 9 + 5)
end

@testset "3D tables of a matrix kernel on one quadrature; the session's tables" begin
    # every block of a 3D Stokeslet table, its blocks on one quadrature, is the table of its entry on a quadrature of its
    # own (`KernelEntry`), to the bit: on a colleague, a finer and a coarser box every block, on the box itself (the
    # singular quadrature, 0.7 s an entry) a diagonal and an off-diagonal one
    K = Stokeslet3D()
    q = 4; n = q^3
    r = TableRules(q, Val(3))
    xs = vec([SVector{3,Float64}(ntuple(d -> r.x[I[d]] / 2, 3)) for I in CartesianIndices((q, q, q))])
    B = Matrix{Float64}(undef, n, n)
    nbad = 0
    for (c, ws) in ((SVector(0.0, 0.0, 0.0), 1.0), (SVector(1.0, 0.5, 0.0), 1.0), (SVector(0.75, 0.25, -0.25), 0.5),
                    (SVector(1.5, 0.5, 1.5), 2.0))
        T = near_table(K, 0.0, r, c, ws)
        for (a, b) in (iszero(c) ? ((2, 2), (1, 3)) : Iterators.product(1:3, 1:3))
            FlexibleFMM._table_rows!(B, FlexibleFMM.KernelEntry(K, a, b), 0.0, r, c, ws, xs, 1:n)
            nbad += T[(a-1)*n+1:a*n, (b-1)*n+1:b*n] != B
        end
    end
    @test nbad == 0
    # the session's tables: the same while held, anew with cache = false, released when none holds them
    a = near_tables(Laplace3D(), Val(3), 5)
    @test near_tables(Laplace3D(), Val(3), 5).reps === a.reps
    b = near_tables(Laplace3D(), Val(3), 5; cache=false)
    @test b.reps !== a.reps && b.reps == a.reps
    held() = WeakRef(near_tables(Laplace3D(), Val(3), 3).reps)
    w = held()
    GC.gc(); GC.gc()
    @test w.value === nothing && FlexibleFMM._weak_get((Laplace3D(), 3, 3, :legendre)) === nothing
end
