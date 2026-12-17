# Measured 26 s (4 threads, load 6, after testutils), before the black box's floor and ranks; with them, 152 s
# first run on 96 threads of a Genoa node. The path is covered in the main suite by test_boxcode.jl, the set named below.
# The box code's sweeps in 2D, Laplace: the orders, methods and node kinds of the exact polynomial, and
# every method at every tolerance; and the axes' refinement at order 5. The main suite runs one point of each
# (test_boxcode.jl: "a polynomial density … integrated exactly", "a tolerance in, that accuracy out", "a degree n ≥ q
# …"). The 2D Stokeslet's sweep is in boxcode_sweeps_stokes.jl, the 3D runs in boxcode_sweeps_3d.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_boxcode.jl"); skip=(:BX_L2, :BX_L3))

# the orders, methods and node kinds the main suite leaves out: the circles at 12, the black box (the generic L2T with
# one component), each on both node kinds
@testset "extended: a polynomial density is integrated exactly: $(nameof(typeof(m))), order $q, $nodes nodes" for (q, m, nodes, rtol) in
        ((8, KernelIndependent(Laplace2D(); nequiv=64), :chebyshev, 1e-13), (12, KernelIndependent(Laplace2D(); nequiv=64), :legendre, 1e-13),
         (12, KernelIndependent(Laplace2D(); nequiv=64), :chebyshev, 1e-13), (8, SquareKernelIndependent(Laplace2D(); p=16), :legendre, 1e-13),
         (8, BlackBox(Laplace2D(); p=14), :legendre, 7e-13), (8, BlackBox(Laplace2D(); p=14), :chebyshev, 7e-13))
    K = Laplace2D()
    tree = Tree(forced_rule(P2(0.3141, 0.6535), 8), P2(0, 0), 1.0; ghosts=false)
    f(x, y) = (0.3 - 0.2 * (2x - 1) + 0.5 * (2x - 1)^3 - 0.4 * (2x - 1)^(q - 1)) * (1 + 0.7 * (2y - 1)^(q - 1)) +
              (2x - 1)^(q - 1) * (2y - 1)^2
    leaves = findall(tree.leaf)
    xh = leaf_points(q; nodes=nodes)
    dens = Matrix{Float64}(undef, q^2, length(leaves))
    for (c, i) in enumerate(leaves), b in 1:q, a in 1:q
        x = center(tree, i) + width(tree, tree.level[i]) / 2 * P2(xh[a], xh[b])
        dens[a + (b - 1) * q, c] = f(x[1], x[2])
    end
    bc = _boxcode(m, tree, q, dens, 1e-12, 1.0, 0; nodes=nodes)
    @test bc.L2T[6] == l2t_by_unit_vectors(m, bc.fmm.ops[6], bc.xhat, width(tree, 6))
    @test all(!isempty(nl.tgt) for nl in bc.near)
    u = volume_potential(bc)
    X = box_nodes(bc)
    r = TableRules(q; nodes=nodes)
    C = r.VI * [f(0.5 + 0.5 * xh[a], 0.5 + 0.5 * xh[b]) for a in 1:q, b in 1:q] * transpose(r.VI)
    M = zeros(q, q)
    err = 0.0; umax = 0.0
    for c in 1:max(1, length(leaves) ÷ 40):length(leaves), j in 1:5:q^2
        _moments_inside!(M, K, log_scaling(K), X[j, c], P2(0.5, 0.5), 1.0, r, zeros(q), zeros(q))
        ref = dot(M, C)
        err = max(err, abs(u[j, c] - ref)); umax = max(umax, abs(ref))
    end
    @test err < rtol * umax     # measured 9.9e-15, 1.3e-14, 1.3e-14, 8.4e-15, 5.5e-14, 6.9e-14
end

# every method at every tolerance: the contract err < tol·scale, and the scale the same whatever the order
@testset "extended: a tolerance in, that accuracy out: $(nameof(M))" for M in (KernelIndependent, SquareKernelIndependent, BlackBox)
    K = Laplace2D()
    ghat = maximum(abs, sum(expand_table(bx_tables(K, 2, 4), 5); dims=2))
    mass = 2 * 8π / exp(1)                               # ∫|f| of the two Gaussians
    worst = 0.0; ok = true; scale = 0.0
    for tol in (1e-3, 1e-6, 1e-9)
        bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=tol, method=M, min_level=6)
        ok &= bc.order == default_order(tol) && bc.tol == tol && bc.unresolved == 0 && bc.fmm.method isa M
        M === BlackBox && (ok &= bc.fmm.method.floor == 0.3 * tol)       # the translations compressed no finer
        scale = max(scale, abs(bc.scale / (ghat * mass) - 1))
        X = box_nodes(bc)
        u = volume_potential(bc)
        worst = max(worst, maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) / (tol * bc.scale))
    end
    @test ok
    @test scale < 0.15          # measured 0.086 (all three)
    @test worst < 1             # measured 0.16 (circles), 0.065 (squares), 0.22 (black box)
    if M === BlackBox
        # a cutoff given with the method is kept, and no floor set; at the default, the floor makes the translations'
        # ranks no larger at a looser tolerance (the same p)
        b1 = BoxCode(BlackBox(K; p=8, tol=1e-12), box_f; bbox=UNIT_BOX, tol=1e-3, min_level=6)
        @test b1.fmm.method.tol == 1e-12 && b1.fmm.method.floor == 0
        rank(bc) = sum(size(o.extra.comp.Vt, 1) for o in bc.fmm.ops if o.extra.comp !== nothing)
        b2 = BoxCode(BlackBox(K; p=8), box_f; bbox=UNIT_BOX, tol=1e-3, min_level=6)
        b3 = BoxCode(BlackBox(K; p=8), box_f; bbox=UNIT_BOX, tol=1e-9, min_level=6)
        @test rank(b2) <= rank(b3)
    end
end

@testset "extended: a degree n ≥ q refines on the axes, order 5" begin
    slab(x, y, z) = exp(-(x - 0.3)^2 / 0.004)
    q = 5
    lad = _ladder(slab, Float64, P3(0, 0, 0), 1.0, q, -1, (1e-3,), (nothing, q, q + 2))
    t = lad.rungs[1].tree
    @test all(r -> r.tree.cell == t.cell && r.tree.leaf == t.leaf, lad.rungs[2:3]) && nlevels(t) > 3
end
