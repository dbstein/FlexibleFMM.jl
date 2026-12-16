# The box code: the tree of a refinement rule, exactness for polynomial densities on
# adaptive trees (fine and coarse tables included), tolerance-driven accuracy against
# exact solutions for every method, and the generic paths (other densities on the
# same tree, complex and dual numbers, Float32, the leaf interpolant); in two and in
# three dimensions, and for the Stokeslets.
using FlexibleFMM: BoxWorkspace, VolumeS2M, default_order, method_for_tolerance, method_tolerance, near_tables, expand_table,
    _near_gather!, _near_add!, ColumnScale, basis_integrals, _s2m_degree, _volume_s2m, _fold_s2m, _target_columns, l2t, local_length, operator_eltype,
    TableRules, TableWork3, KernelEntry, DensityRule, _potential_mass, _ladder, _moments_inside!, _tensor_apply!, _boxcode, _set_densities!,
    _far!, _near!, upward_pass!, downward_pass!, leaf_points, leaf_tensor_nodes,
    nlevels, nnodes, has_children, center, width, level_width, coefficient_set, coefficient_maps, coefficient_tables

# u = Σ a·exp(-|x - c|²/σ²) and f = -Δu; in free space u is the volume potential of f
# (every Gaussian is below 1e-16 at the boundary of the unit square)
const BOX_GAUSSIANS = ((P2(0.40, 0.45), 0.05, 1.0), (P2(0.70, 0.60), 0.002, 1.0))
box_u(x, y) = sum(a * exp(-((x - c[1])^2 + (y - c[2])^2) / σ^2) for (c, σ, a) in BOX_GAUSSIANS)
box_f(x, y) = sum(a * (4 / σ^2 - 4 * ((x - c[1])^2 + (y - c[2])^2) / σ^4) * exp(-((x - c[1])^2 + (y - c[2])^2) / σ^2)
                  for (c, σ, a) in BOX_GAUSSIANS)
const UNIT_BOX = (P2(0, 0), 1.0)
# refinement towards a point down to level `depth`: restriction, fine and coarse tables all occur
forced_rule(p0, depth) = (l, cells) -> [c for c in eachindex(cells) if l < 3 || (l < depth && maximum(abs.((cells[c] .+ 0.5) .* level_width(1.0, l) .- p0)) < 1.2 * level_width(1.0, l))]
# the L2T matrix by its definition: the method's `l2t` of each unit vector of the local expansion at the nodes, component-major
function l2t_by_unit_vectors(m, ops, xhat, w)
    e = zeros(operator_eltype(m), local_length(m))
    cols = map(eachindex(e)) do k
        e[k] = 1
        v = [l2t(m, ops, e, x * (w / 2)) for x in xhat]
        e[k] = 0
        v isa Vector{<:Number} ? v : reduce(vcat, [getindex.(v, a) for a in eachindex(first(v))])
    end
    return reduce(hcat, cols)
end

@testset "the tree of a refinement rule" begin
    tree = Tree(forced_rule(P2(0.3141, 0.6535), 8), P2(0, 0), 1.0)
    @test nlevels(tree) == 8
    @test all(tree.has_source) && isempty(tree.perm)
    @test count(tree.ghost) > 0 && count(tree.xlist) > 0
    @test count(tree.ghost) == 4 * count(tree.xlist)
    @test all(has_children(tree, i) == tree.xlist[i] for i in 1:nnodes(tree) if tree.leaf[i])
    # the leaves tile the box
    @test sum(level_width(1.0, tree.level[i])^2 for i in 1:nnodes(tree) if tree.leaf[i]) == 1
    @test sum(npairs(il) for il in tree.ilists) > 0
    check_coverage(tree)
    # the same tree whatever the thread count of the builder: built twice
    t2 = Tree(forced_rule(P2(0.3141, 0.6535), 8), P2(0, 0), 1.0)
    @test t2.cell == tree.cell && t2.colleagues == tree.colleagues && t2.ghost == tree.ghost
    # without the ghosts, the tree of a box code: the same tree less the ghosts, in the same order, and no xlist flags
    t0 = Tree(forced_rule(P2(0.3141, 0.6535), 8), P2(0, 0), 1.0; ghosts=false)
    kept = findall(.!tree.ghost)
    idx = cumsum(.!tree.ghost)
    @test nnodes(t0) == length(kept) && !any(t0.ghost) && !any(t0.xlist) && all(t0.has_source)
    @test t0.cell == tree.cell[kept] && t0.level == tree.level[kept] && t0.leaf == tree.leaf[kept]
    @test t0.parent == [p == 0 ? 0 : idx[p] for p in tree.parent[kept]]
    @test t0.colleagues == [c == 0 || tree.ghost[c] ? 0 : idx[c] for c in tree.colleagues[:, kept]]
    @test all(has_children(t0, i) == !t0.leaf[i] for i in 1:nnodes(t0))
    check_coverage(t0)
    # a uniform tree and a single box
    tu = Tree((l, cells) -> l < 4 ? collect(eachindex(cells)) : Int[], P2(0, 0), 1.0)
    @test nnodes(tu) == 1 + 4 + 16 + 64 && count(tu.ghost) == 0
    t1 = Tree((l, cells) -> Int[], P2(0, 0), 2.0)
    @test nnodes(t1) == 1 && t1.leaf[1]
    # the same tree without its interaction lists (the planner's, only counted)
    tn = Tree((l, cells) -> l < 4 ? collect(eachindex(cells)) : Int[], P2(0, 0), 1.0; lists=false)
    @test isempty(tn.ilists) && !isempty(tu.ilists)
    @test tn.cell == tu.cell && tn.leaf == tu.leaf && tn.parent == tu.parent && tn.colleagues == tu.colleagues
    @test_throws ArgumentError Tree((l, cells) -> [2, 1], P2(0, 0), 1.0)
    @test_throws ArgumentError Tree((l, cells) -> collect(eachindex(cells)), P2(0, 0), 1.0; max_levels=5)
    @test_throws ArgumentError Tree((l, cells) -> Int[], P2(0, 0), 0.0)
    # a point tree is unchanged by the keyword it does not pass
    pts = uniform_points(MersenneTwister(1), 500)
    @test !all(Tree(pts; ppl=3).has_source)
end

@testset "tolerance to order and method" begin
    @test default_order.((1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12, 1e-13)) == (8, 8, 10, 12, 16, 16, 16)
    @test default_order.((1e-3, 1e-6, 1e-9, 1e-12), Val(2)) == (8, 12, 16, 16)
    @test default_order.((1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12), Val(3)) == (6, 6, 6, 8, 12, 12)
    for tol in (1e-2, 1e-3, 1e-6, 1e-9, 1e-12)
        m = method_for_tolerance(CubeKernelIndependent{3}, Laplace3D(), tol)
        @test m isa CubeKernelIndependent{3} && iseven(m.p)
        @test method_tolerance(m) <= tol * (1 + 1e-9)
    end
    @test method_for_tolerance(CubeKernelIndependent{3}, Laplace3D(), 1e-3).p == 4
    @test method_for_tolerance(CubeKernelIndependent{3}, Laplace3D(), 1e-6).p == 8
    K = Laplace2D()
    for M in (KernelIndependent, SquareKernelIndependent, BlackBox), tol in (1e-2, 1e-3, 1e-6, 1e-9, 1e-12)
        m = method_for_tolerance(M, K, tol)
        @test m isa M
        @test method_tolerance(m) <= tol * (1 + 1e-9)
    end
    @test method_for_tolerance(KernelIndependent, K, 1e-6).nequiv == 28
    @test method_for_tolerance(SquareKernelIndependent, K, 1e-6).p == 8
    @test FlexibleFMM.order(method_for_tolerance(BlackBox, K, 1e-6)) == 8
    @test_throws ArgumentError method_for_tolerance(SphericalHarmonics, Laplace3D(), 1e-6)
    @test_throws ArgumentError method_tolerance(SphericalHarmonics(Laplace3D(); p=8))
end

@testset "the near field's loops: $(nameof(typeof(K)))" for (K, D, q) in ((Laplace2D(), 2, 5), (Laplace3D(), 3, 3), (Stokeslet2D(), 2, 4),
                                                                               (Stokeslet3D(), 3, 3))
    # a product through a class is the product with the table in full, the log term of every component with it (no
    # box code takes that path: the tables are in full in two dimensions, and there is no logarithm in three)
    rng = MersenneTwister(11)
    nt = near_tables(K, Val(D), q)
    ω = basis_integrals(Val(D), q)
    n = q^D
    F = randn(rng, nt.ncomp * n, 3)
    α, β = 0.7, -0.3
    logs = repeat([dot(ω, view(F, (a-1)*n+1:a*n, 2)) for a in 1:nt.ncomp]; inner=n)
    e = 0.0
    for t in findall(!=(0), nt.class)
        T = expand_table(nt, t)
        ref = α .* (T * F[:, 2] .+ β .* logs)
        G = zeros(nt.ncomp * n, 1); u = zeros(nt.ncomp * n, 2)
        _near_gather!(G, F, [2], nt.nodes, nt.sgn, [nt.perm[t]], n)
        _near_add!(u, nt.reps[nt.class[t]] * G, G, [2], nt.invnodes, nt.invsgn, [nt.perm[t]], ω, α, β)
        e = max(e, maximum(abs, u[:, 2] - ref), maximum(abs, u[:, 1]))
        # the factors by the target's column, as the near field gives them
        w = zeros(nt.ncomp * n, 2)
        _near_add!(w, nt.reps[nt.class[t]] * G, G, [2], nt.invnodes, nt.invsgn, [nt.perm[t]], ω, ColumnScale([0.0, α], 1.0),
                   ColumnScale([0.0, β / 4], 4.0))
        e = max(e, maximum(abs, w - u))
        # the loops of the tables in full
        v = zeros(nt.ncomp * n, 2)
        _near_add!(v, T * F[:, 2:2], F[:, 2:2], [1], ω, α, β)
        e = max(e, maximum(abs, v[:, 1] - ref), maximum(abs, v[:, 2]))
    end
    @test e < 1e-13
end

@testset "the threads' ranges of the near field's add" begin
    # in order, disjoint and covering, each starting at a change of target: no target in two ranges
    tgt = [1, 1, 1, 2, 3, 3, 3, 3, 4, 5, 5, 6, 6, 6, 6, 6, 6, 7]
    n = length(tgt)
    for nth in 1:n
        rs = [_target_columns(tgt, nth, t) for t in 1:nth]
        @test reduce(vcat, collect.(rs)) == 1:n
        @test all(isempty(r) || first(r) == 1 || tgt[first(r)] != tgt[first(r)-1] for r in rs)
    end
    @test _target_columns(fill(4, 10), 3, 1) == 1:10
    @test isempty(_target_columns(fill(4, 10), 3, 2)) && isempty(_target_columns(fill(4, 10), 3, 3))
    @test [_target_columns(collect(1:6), 3, t) for t in 1:3] == [1:2, 3:4, 5:6]
end

@testset "a polynomial density on an adaptive tree is integrated exactly: $(nameof(typeof(m))), order $q, $nodes nodes" for (q, m, rtol) in
        ((8, KernelIndependent(Laplace2D(); nequiv=64), 2e-14), (12, KernelIndependent(Laplace2D(); nequiv=64), 2e-14),
         (8, SquareKernelIndependent(Laplace2D(); p=16), 2e-14), (8, BlackBox(Laplace2D(); p=14), 2e-13)),
    nodes in (:legendre, :chebyshev)
    # One polynomial of degree < q on the whole box: every leaf represents it exactly, so
    # the answer does not depend on the tree, and the reference is the root box integrated
    # directly at the target, with neither tree nor translations.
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
    @test bc.leaves == leaves && bc.nodes === nodes
    # a tree with the ghosts is not the tree of a box code
    @test_throws ArgumentError _boxcode(m, Tree(forced_rule(P2(0.3141, 0.6535), 8), P2(0, 0), 1.0), q, dens, 1e-12, 1.0, 0)
    # the log: every width has its own S2M; the L2T is the method's `l2t` of the unit vectors
    @test _s2m_degree(m) === nothing
    @test bc.L2T[6] == l2t_by_unit_vectors(m, bc.fmm.ops[6], bc.xhat, width(tree, 6))
    # the tables in full in two dimensions, all of them in use
    @test !bc.tables.permuted && length(bc.tables.reps) == 73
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
    @test err < rtol * umax
end

@testset "a tolerance in, that accuracy out: $(nameof(M))" for M in (KernelIndependent, SquareKernelIndependent, BlackBox)
    K = Laplace2D()
    ghat = maximum(abs, sum(expand_table(near_tables(K, Val(2), 4), 5); dims=2))
    mass = 2 * 8π / exp(1)                               # ∫|f| of the two Gaussians
    for tol in (1e-3, 1e-6, 1e-9)
        bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=tol, method=M, min_level=6)
        @test bc.order == default_order(tol) && bc.tol == tol && bc.unresolved == 0
        @test bc.fmm.method isa M
        # the black box's compression: at its default cutoff, no finer than 0.3·tol
        M === BlackBox && @test bc.fmm.method.floor == 0.3 * tol
        # the scale is the same number whatever the order: ĝ·∫|f|
        @test bc.scale ≈ ghat * mass rtol = 0.15
        X = box_nodes(bc)
        u = volume_potential(bc)
        @test size(u) == size(X) == (bc.order^2, length(bc.leaves))
        @test bc.density == [box_f(x[1], x[2]) for x in X]
        @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < tol * bc.scale
    end
    if M === BlackBox
        # a cutoff given with the method is kept; at the default, the floor makes the
        # translations' ranks no larger
        m = BlackBox(K; p=8, tol=1e-12)
        b1 = BoxCode(m, box_f; bbox=UNIT_BOX, tol=1e-3, min_level=6)
        @test b1.fmm.method.tol == 1e-12 && b1.fmm.method.floor == 0
        b2 = BoxCode(BlackBox(K; p=8), box_f; bbox=UNIT_BOX, tol=1e-3, min_level=6)
        b3 = BoxCode(BlackBox(K; p=8), box_f; bbox=UNIT_BOX, tol=1e-9, min_level=6)
        r(bc) = sum(size(o.extra.comp.Vt, 1) for o in bc.fmm.ops if o.extra.comp !== nothing)
        @test r(b2) <= r(b3)
    end
end

@testset "the refinement" begin
    K = Laplace2D()
    # order 8 and 1e-7: at the default order, or with the refinement at √10·1e-6, the
    # floor's boxes already resolve the broad Gaussian
    bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-7, order=8, min_level=6)
    tree = bc.fmm.tree
    # refined at both Gaussians, and deeper at the narrow one, which is nevertheless
    # resolved less finely relative to its own width (its weight in u is the same)
    lev(p) = tree.level[locate(tree, p)]
    @test lev(P2(0.7, 0.6)) > lev(P2(0.4, 0.45)) > lev(P2(0.05, 0.95)) == 6
    wn = width(tree, lev(P2(0.7, 0.6))) / 0.002
    wb = width(tree, lev(P2(0.4, 0.45))) / 0.05
    @test wn > wb
    # f evaluated on threads gives the same tree and the same samples
    bt = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-7, order=8, min_level=6, threaded=true)
    @test bt.fmm.tree.cell == tree.cell && bt.density == bc.density && bt.scale == bc.scale
    # a method instance: the tolerance is what the method delivers
    m = KernelIndependent(K; nequiv=32)
    bi = BoxCode(m, box_f; bbox=UNIT_BOX, min_level=6)
    @test bi.tol == method_tolerance(m) && bi.order == default_order(bi.tol) && bi.fmm.method === m
    X = box_nodes(bi); u = volume_potential(bi)
    @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < bi.tol * bi.scale
    # a low order with a tight tolerance is legal: more leaves, same accuracy
    b4 = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, order=6, min_level=6)
    @test length(b4.leaves) > length(bc.leaves)
    X = box_nodes(b4); u = volume_potential(b4)
    @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < 1e-6 * b4.scale
    # a density that no order resolves: refinement stops at max_level and says so
    kink(x, y) = sqrt(abs(x - 0.3))
    bk = @test_logs (:warn, r"do not meet the tolerance") BoxCode(K, kink; bbox=UNIT_BOX, tol=1e-9, max_level=7)
    @test bk.unresolved > 0 && nlevels(bk.fmm) == 7
    # the zero density, an integer-valued one, another box
    b0 = BoxCode(K, (x, y) -> 0; bbox=UNIT_BOX, tol=1e-6)
    @test eltype(b0.density) == Float64 && all(iszero, volume_potential(b0)) && nlevels(b0.fmm) == 3
    sh = P2(-3.0, 2.0)
    bs = BoxCode(K, (x, y) -> box_f((x + 3) / 2, (y - 2) / 2) / 4; bbox=(sh, 2.0), tol=1e-6, min_level=7)
    X = box_nodes(bs); u = volume_potential(bs)
    # u(x) = v((x - sh)/2) solves -Δu = f/4 with f the unit-box density at the scaled point
    @test maximum(abs(u[k] - box_u(((X[k] - sh) / 2)...)) for k in eachindex(u)) < 1e-6 * bs.scale
    @test_throws ArgumentError BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-15)
    @test_throws ArgumentError BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, min_level=5, max_level=4)
    @test_throws ArgumentError BoxCode(Helmholtz2D(1.0), box_f; bbox=UNIT_BOX, tol=1e-6)
    @test_throws ArgumentError BoxCode(K, (x, y) -> P2(x, y); bbox=UNIT_BOX, tol=1e-6)
    @test_throws ArgumentError BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, method=SphericalHarmonics)
    @test_throws ArgumentError BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, nodes=:lobatto)
end

@testset "a refinement tolerance of its own, and the tolerance ladder" begin
    K = Laplace3D()
    g(x, y, z) = exp(-40 * ((x - 0.4)^2 + (y - 0.55)^2 + (z - 0.5)^2)) + 0.5 * exp(-300 * ((x - 0.7)^2 + (y - 0.3)^2 + (z - 0.6)^2))
    bb = (P3(0, 0, 0), 1.0)
    # the default is c·tol; another refine_tol moves the tree and nothing else
    b = BoxCode(K, g; bbox=bb, tol=1e-5, order=6)
    b10 = BoxCode(K, g; bbox=bb, tol=1e-5, order=6, refine_tol=10 * 1e-5)
    @test b10.fmm.tree.cell == b.fmm.tree.cell && b10.density == b.density && b10.scale == b.scale
    bl = BoxCode(K, g; bbox=bb, tol=1e-5, order=6, refine_tol=1e-2)
    @test bl.tol == b.tol && typeof(bl.fmm.method) == typeof(b.fmm.method) && bl.fmm.method.p == b.fmm.method.p
    @test length(bl.leaves) < length(b.leaves)
    @test_throws ArgumentError BoxCode(K, g; bbox=bb, tol=1e-5, refine_tol=0.0)
    @test_throws ArgumentError BoxCode(K, g; bbox=bb, tol=1e-5, refine_tol=NaN)
    # each rung is BoxCode's tree at its refine_tol, leaf for leaf, in either basis (BoxCode unthreaded, the ladder
    # threaded), and f is evaluated once per node of each box sampled
    nev = Threads.Atomic{Int}(0)
    gcount(x, y, z) = (Threads.atomic_add!(nev, 1); g(x, y, z))
    q = 6
    lad = _ladder(gcount, Float64, P3(0, 0, 0), 1.0, q, -1, (1e-4, 1e-2, 1e-3), (nothing, q + 2); threaded=true)
    @test nev[] == q^3 * length(lad.samples)
    @test [(r.degree, r.refine_tol) for r in lad.rungs] == [(n, t) for n in (nothing, q + 2) for t in (1e-4, 1e-3, 1e-2)]
    ĝ = Dict{Any,Float64}()
    for r in lad.rungs
        bt = BoxCode(K, g; bbox=bb, tol=1e-5, order=q, degree=r.degree, refine_tol=r.refine_tol)
        t = bt.fmm.tree
        @test t.cell == r.tree.cell && t.level == r.tree.level && t.leaf == r.tree.leaf
        @test r.unresolved == bt.unresolved == 0
        @test bt.scale / r.mass ≈ get!(ĝ, r.degree, bt.scale / r.mass) rtol = 4eps()
        @test 0 < r.η <= r.refine_tol              # an accepted leaf has δ·w² ≤ refine_tol·m
    end
    # a polynomial both bases hold: no box has a tail or an interpolation error, so every rung is the uniform tree of
    # min_level (level 3: 64 leaves) and η is rounding
    pl = _ladder((x, y, z) -> 1 + x * y - z^2, Float64, P3(0, 0, 0), 1.0, q, -1, (1e-10, 1e-4), (nothing, q + 2))
    for r in pl.rungs
        @test count(r.tree.leaf) == 64 && all(i -> !r.tree.leaf[i] || r.tree.level[i] == 3, 1:nnodes(r.tree))
        @test r.η < 1e-13
    end
    # two dimensions (a log kernel: a = 0, m = ∫|f|)
    l2 = _ladder(box_f, Float64, P2(0, 0), 1.0, 8, 0, (1e-5, 1e-3), (nothing,))
    for r in l2.rungs
        t = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-6, order=8, refine_tol=r.refine_tol).fmm.tree
        @test t.cell == r.tree.cell && t.level == r.tree.level && t.leaf == r.tree.leaf && 0 < r.η <= r.refine_tol
    end
end

@testset "the leaves' nodes, Gauss–Legendre or Chebyshev" begin
    K = Laplace2D()
    bg = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, min_level=6)
    bch = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, min_level=6, nodes=:chebyshev)
    @test bg.nodes === :legendre && bch.nodes === :chebyshev
    @test occursin("chebyshev nodes", sprint(show, bch)) && !occursin("chebyshev", sprint(show, bg))
    # each on its own nodes, each to the tolerance
    for b in (bg, bch)
        x1 = leaf_points(b.order; nodes=b.nodes)
        @test b.xhat == leaf_tensor_nodes(Val(2), b.order; nodes=b.nodes) && b.xhat[2] == P2(x1[2], x1[1])
        X = box_nodes(b); u = volume_potential(b)
        @test b.density == [box_f(x[1], x[2]) for x in X]
        @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < 1e-6 * b.scale
        # the interpolant of the potential between the nodes
        ts = [P2(0.1 + 0.8 * rand(MersenneTwister(k)), 0.1 + 0.8 * rand(MersenneTwister(k + 100))) for k in 1:50]
        @test maximum(abs.(evaluate(b, u, ts) .- [box_u(t...) for t in ts])) < 1e-5 * b.scale
    end
end

# allocations of the stages the box code adds to the passes, measured inside a function, with their products on
# BLAS's threads (by Julia's threads, `_by_threads`, the threads' tasks allocate)
function boxcode_stage_allocations(bc, ws, u, fv)
    v = VolumeS2M(bc, ws)
    pM = zeros(eltype(ws.F), size(bc.S2M[end], 1), length(bc.fmm.tree.level_range[end]))
    L = nlevels(bc.fmm)
    p = FlexibleFMM._PRODUCTS[]
    FlexibleFMM._PRODUCTS[] = :blas
    try
        return (@allocated(_set_densities!(ws, bc, fv)), @allocated(v(pM, ws.state, bc.fmm, L)),
                @allocated(_far!(u, bc, ws)), @allocated(_near!(u, bc, ws; threaded=false)))
    finally
        FlexibleFMM._PRODUCTS[] = p
    end
end
# an application with the products by Julia's threads and with them on BLAS's: their largest difference over max|u|
function boxcode_products_paths(bc)
    p = FlexibleFMM._PRODUCTS[]
    try
        FlexibleFMM._PRODUCTS[] = :threads
        ut = volume_potential(bc)
        FlexibleFMM._PRODUCTS[] = :blas
        ub = volume_potential(bc)
        return maximum(abs, ut - ub) / maximum(abs, ub)
    finally
        FlexibleFMM._PRODUCTS[] = p
    end
end

# the near field on threads by pieces (products on BLAS's threads) is the serial one bit for
# bit, a target's pairs being contiguous in every list, and by Julia's threads (the products
# single-threaded, in blocks of their own) the serial one to rounding; a whole application
# by Julia's threads that on BLAS's to rounding; the far field of the folded S2M is that of the check data of
# `_volume_s2m` through the method's check-to-multipole map (the path before the fold).
# The far field, not the multipoles: equivalent densities through a pseudo-inverse
# differ by rounding times its norm, 1e-9 of their size in two dimensions
function boxcode_threads_and_fold(bc, ws)
    _set_densities!(ws, bc, bc.density)
    u1 = zeros(eltype(ws.F), size(bc.density))
    u2, u3 = copy(u1), copy(u1)
    _near!(u1, bc, ws; threaded=false)
    _near!(u2, bc, ws; threaded=true, path=:blas)
    _near!(u3, bc, ws; threaded=true, path=:threads)
    same = u1 == u2 && maximum(abs, u3 - u1) <= 1e-14 * maximum(abs, u1) && boxcode_products_paths(bc) < 1e-13
    runs(t) = count(i -> i == 1 || t[i] != t[i-1], eachindex(t)) == length(unique(t))
    contiguous = all(runs(nl.tgt) for nl in bc.near)
    f = bc.fmm
    tree = f.tree
    D = length(first(bc.xhat))
    S = Dict(l => _volume_s2m(f.method, f.ops[l], bc.order, width(tree, l), Val(D)) for l in 3:nlevels(tree))
    check = function (pM, state, f, l)
        for (q, i) in enumerate(f.s2m_nodes[l])
            pM[:, q] = S[l] * ws.F[:, i]
        end
        return pM
    end
    far(hook) = (upward_pass!(ws.state, f, hook); downward_pass!(ws.state, f); _far!(zeros(eltype(ws.F), size(bc.density)), bc, ws))
    v1, v2 = far(VolumeS2M(bc, ws)), far(check)
    return same, contiguous, maximum(abs, v1 - v2) / maximum(abs, v2)
end

@testset "other densities on the same tree" begin
    K = Laplace2D()
    bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-9, min_level=6)
    X = box_nodes(bc)
    u = volume_potential(bc)
    ws = BoxWorkspace(bc)
    # in place, repeatable, and the workspace does not carry anything over
    u2 = similar(u)
    volume_potential!(u2, bc, bc.density, ws)
    @test u2 == u
    g = [sin(7x[1]) * exp(x[2]) for x in X]
    ug = volume_potential(bc, g)
    volume_potential!(u2, bc, g, ws)
    @test u2 == ug
    volume_potential!(u2, bc, bc.density, ws)
    @test u2 == u
    # linear
    @test volume_potential(bc, 2 .* bc.density .- 3 .* g) ≈ 2 .* u .- 3 .* ug rtol = 1e-11
    # complex densities: the real and imaginary parts separately
    uc = volume_potential(bc, complex.(bc.density, g))
    @test eltype(uc) == ComplexF64
    @test real.(uc) ≈ u rtol = 1e-12
    @test imag.(uc) ≈ ug rtol = 1e-12
    # dual numbers: the derivative of the potential along a change of the density
    d = ForwardDiff.Dual{Nothing}
    ud = volume_potential(bc, d.(bc.density, g))
    @test ForwardDiff.value.(ud) ≈ u rtol = 1e-12
    @test ForwardDiff.partials.(ud, 1) ≈ ug rtol = 1e-12
    # wrong sizes are refused
    @test_throws DimensionMismatch volume_potential(bc, g[:, 1:end-1])
    @test_throws DimensionMismatch volume_potential!(zeros(2, 2), bc, bc.density, ws)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    @test all(==(0), a)
    same, contiguous, e = boxcode_threads_and_fold(bc, ws)
    @test same && contiguous
    @test e < 1e-12
end

@testset "the leaf interpolant" begin
    K = Laplace2D()
    tol = 1e-6
    bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=tol, min_level=6)
    u = volume_potential(bc)
    X = box_nodes(bc)
    # at the nodes it returns the nodal values
    @test evaluate(bc, u, vec(X)) ≈ vec(u) rtol = 1e-12
    rng = MersenneTwister(5)
    ts = vcat(uniform_points(rng, 2000), [P2(0.7, 0.6) + 0.004 * P2(randn(rng), randn(rng)) for _ in 1:500],
              [P2(0, 0), P2(1, 1), P2(0.5, 0.5), P2(0.25, 1.0)])
    v = evaluate(bc, u, ts)
    @test maximum(abs(v[j] - box_u(ts[j]...)) for j in eachindex(ts)) < 10 * tol * bc.scale
    out = similar(v)
    @test evaluate!(out, bc, u, ts) == v
    # a matrix of points, complex values, dual targets (the interpolant's derivative)
    @test evaluate(bc, u, reduce(hcat, ts[1:50])) == v[1:50]
    @test evaluate(bc, complex.(u, 2 .* u), ts[1:50]) ≈ complex.(v[1:50], 2 .* v[1:50]) rtol = 1e-13
    x0 = P2(0.41, 0.47)
    dx = ForwardDiff.derivative(t -> evaluate(bc, u, [x0 + t * P2(1, 0)])[1], 0.0)
    ex = -2 * (x0[1] - 0.40) / 0.05^2 * exp(-((x0[1] - 0.40)^2 + (x0[2] - 0.45)^2) / 0.05^2)
    @test dx ≈ ex rtol = 1e-3
    @test_throws ArgumentError evaluate(bc, u, [P2(1.5, 0.5)])
    @test_throws DimensionMismatch evaluate(bc, u[:, 1:end-1], ts)
end

@testset "single precision" begin
    K = Laplace2D(Float32)
    f32(x, y) = Float32(box_f(Float64(x), Float64(y)))
    bc = BoxCode(K, f32; bbox=(SVector(0f0, 0f0), 1f0), tol=1e-4, min_level=6)
    @test eltype(bc.density) == Float32 && eltype(eltype(box_nodes(bc))) == Float32 && bc.scale isa Float32
    u = volume_potential(bc)
    @test eltype(u) == Float32
    X = box_nodes(bc)
    @test maximum(abs(u[k] - box_u(Float64.(X[k])...)) for k in eachindex(u)) < 1e-4 * bc.scale
    @test_throws ArgumentError BoxCode(K, f32; bbox=(SVector(0f0, 0f0), 1f0), tol=1e-7)
end

# ---- three dimensions ----

# u = Σ a·exp(-|x - c|²/σ²) and f = -Δu, below 1e-14 at the boundary of the unit cube
const BOX3_GAUSSIANS = ((P3(0.40, 0.45, 0.52), 0.06, 1.0), (P3(0.62, 0.57, 0.44), 0.03, 0.7))
_r2(x, y, z, c) = (x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2
box3_u(x, y, z) = sum(a * exp(-_r2(x, y, z, c) / σ^2) for (c, σ, a) in BOX3_GAUSSIANS)
box3_f(x, y, z) = sum(a * (6 / σ^2 - 4 * _r2(x, y, z, c) / σ^4) * exp(-_r2(x, y, z, c) / σ^2) for (c, σ, a) in BOX3_GAUSSIANS)
const UNIT_CUBE = (P3(0, 0, 0), 1.0)

@testset "3D: a polynomial density on an adaptive tree is integrated exactly" begin
    # as in two dimensions: the reference is the root box integrated directly at the target
    K = Laplace3D()
    q = 6
    m = CubeKernelIndependent{3}(K; p=10)
    tree = Tree(forced_rule(P3(0.3141, 0.6535, 0.5897), 6), P3(0, 0, 0), 1.0; ghosts=false)
    @test nlevels(tree) == 6
    g(t) = 2t - 1
    f(x, y, z) = (0.3 - 0.2g(x) + 0.5g(x)^3 - 0.4g(x)^(q - 1)) * (1 + 0.7g(y)^(q - 1)) * (0.6 - g(z)^2) + g(x)^(q - 1) * g(y)^2 * g(z)^(q - 1)
    leaves = findall(tree.leaf)
    xh = leaf_tensor_nodes(Val(3), q)
    dens = Matrix{Float64}(undef, q^3, length(leaves))
    for (c, i) in enumerate(leaves), j in 1:q^3
        dens[j, c] = f((center(tree, i) + width(tree, tree.level[i]) / 2 * xh[j])...)
    end
    bc = _boxcode(m, tree, q, dens, 1e-9, 1.0, 0)
    @test bc.leaves == leaves && bc.wpow == 2 && bc.clog == 0
    # the kernel is homogeneous: the S2M of the finer levels is that of level 3, scaled (before the fold)
    @test _s2m_degree(m) == -1
    for l in (4, 6)
        @test bc.S2M[l] ≈ _fold_s2m(m, bc.fmm.ops[l], _volume_s2m(m, bc.fmm.ops[l], q, width(tree, l), Val(3))) rtol = 1e-13
    end
    # the L2T of the kernel-independent methods is the method's `l2t` of the unit vectors
    @test bc.L2T[5] == l2t_by_unit_vectors(m, bc.fmm.ops[5], bc.xhat, width(tree, 5))
    # tables of every class occur, the fine and the coarse ones included
    @test bc.tables.permuted && length(bc.tables.reps) == 22
    @test all(!isempty(nl.tgt) for nl in bc.near)
    u = volume_potential(bc)
    X = box_nodes(bc)
    r = TableRules(q, Val(3))
    VI = r.VI
    C = similar(dens, q^3)
    _tensor_apply!(C, (VI, VI, VI), [f((0.5 .+ 0.5 .* z)...) for z in xh], similar(C), q)
    wk = TableWork3(q, length(r.glo[1]))
    M = zeros(q, q, q)
    err = 0.0; umax = 0.0
    for c in 1:max(1, length(leaves) ÷ 60):length(leaves), j in 1:17:q^3
        fill!(M, 0.0)
        _moments_inside!(M, K, X[j, c], P3(0.5, 0.5, 0.5), 1.0, r, wk)
        ref = dot(vec(M), C)
        err = max(err, abs(u[j, c] - ref)); umax = max(umax, abs(ref))
    end
    @test err < 5 * method_tolerance(m) * umax
end

@testset "3D: the size of the potential" begin
    # m = max_B ∫_B|f| / w_B over the boxes of the tree, from the accepted boxes
    r = DensityRule((x, y, z) -> 1.0, Float64, P3(0, 0, 0), 1.0, 4, -1, 1e-3, 1, 5, false)
    Z = SVector{3,Int}
    push!(r.done, (3, Z(0, 0, 0), 1.0), (3, Z(1, 0, 0), 2.0), (2, Z(1, 1, 1), 0.5))
    @test _potential_mass(r) == 2.0 / 0.25                 # a leaf of level 3
    empty!(r.done)
    push!(r.done, (3, Z(0, 0, 0), 1.0), (3, Z(1, 0, 0), 1.0), (3, Z(0, 1, 0), 1.0), (3, Z(0, 1, 1), 1.0))
    @test _potential_mass(r) == 4.0 / 0.5                  # their parent
    empty!(r.done)
    push!(r.done, (3, Z(0, 0, 0), 1.0), (3, Z(3, 0, 0), 1.0), (3, Z(0, 3, 0), 1.0), (3, Z(0, 0, 3), 1.0), (2, Z(1, 1, 1), 1.0))
    @test _potential_mass(r) == 5.0                        # the root
    # a kernel with a logarithm: the integral
    r2 = DensityRule((x, y) -> 1.0, Float64, P2(0, 0), 1.0, 4, 0, 1e-3, 1, 5, false)
    r2.accepted = 3.5
    @test _potential_mass(r2) == 3.5
    # the unit density on a cube of width 2: the root, 8/2, and the potential in closed form
    K = Laplace3D()
    o = P3(-1, 0.5, 2)
    bc = BoxCode(K, (x, y, z) -> 1.0; bbox=(o, 2.0), tol=1e-6)
    @test laplace_cube_potential(P3(0, 0, 0), P3(0, 0, 0), 1.0) ≈ 2.3800774 / 4π rtol = 1e-7
    @test bc.order == 8 && nlevels(bc.fmm) == 3 && length(bc.leaves) == 64
    # ĝ: the largest potential of the unit density on the unit box at its nodes
    ghat = maximum(laplace_cube_potential(z / 2, P3(0, 0, 0), 1.0) for z in bc.xhat)
    @test bc.scale ≈ 4 * ghat rtol = 1e-12
    X = box_nodes(bc)
    u = volume_potential(bc)
    @test maximum(abs(u[k] - laplace_cube_potential(X[k], o .+ 1.0, 2.0)) for k in eachindex(u)) < 1e-6 * bc.scale
end

@testset "3D: a tolerance in, that accuracy out" begin
    K = Laplace3D()
    scales = Float64[]
    for tol in (1e-3, 1e-6)
        bc = BoxCode(K, box3_f; bbox=UNIT_CUBE, tol=tol, threaded=true)
        @test bc.order == default_order(tol, Val(3)) == (tol == 1e-3 ? 6 : 8) && bc.tol == tol && bc.unresolved == 0
        @test bc.fmm.method isa CubeKernelIndependent{3} && bc.fmm.method.p == (tol == 1e-3 ? 4 : 8)
        push!(scales, bc.scale)
        X = box_nodes(bc)
        u = volume_potential(bc)
        @test size(u) == size(X) == (bc.order^3, length(bc.leaves))
        @test bc.density == [box3_f(x...) for x in X]
        @test maximum(abs(u[k] - box3_u(X[k]...)) for k in eachindex(u)) < tol * bc.scale
        tree = bc.fmm.tree
        lev(p) = tree.level[locate(tree, p)]
        # deeper at the narrow Gaussian; no corner box is more than one level below min_level
        # (each has a colleague that holds a part of a Gaussian)
        @test lev(P3(0.62, 0.57, 0.44)) > lev(P3(0.40, 0.45, 0.52)) > lev(P3(0.05, 0.95, 0.05)) == 4
    end
    # the scale is the same number whatever the order, and of the size of u (max|u| = 1)
    @test scales[1] ≈ scales[2] rtol = 0.15
    @test 0.3 < scales[2] < 3
    # a method instance, another box: u(x) = v((x - sh)/2) solves -Δu = f/4
    sh = P3(-3.0, 2.0, 0.5)
    m = CubeKernelIndependent{3}(K; p=6)
    bs = BoxCode(m, (x, y, z) -> box3_f((x + 3) / 2, (y - 2) / 2, (z - 0.5) / 2) / 4; bbox=(sh, 2.0), threaded=true)
    @test bs.tol == method_tolerance(m) && bs.order == default_order(bs.tol, Val(3)) && bs.fmm.method === m
    X = box_nodes(bs); u = volume_potential(bs)
    @test maximum(abs(u[k] - box3_u(((X[k] - sh) / 2)...)) for k in eachindex(u)) < bs.tol * bs.scale
    @test bs.scale ≈ scales[2] rtol = 0.15
    @test_throws ArgumentError BoxCode(Stokeslet3D(), box3_f; bbox=UNIT_CUBE, tol=1e-3)
    @test_throws ArgumentError BoxCode(Yukawa3D(1.0), box3_f; bbox=UNIT_CUBE, tol=1e-3)
    @test_throws ArgumentError BoxCode(K, box3_f; bbox=UNIT_CUBE, tol=1e-3, method=SphericalHarmonics)
end

@testset "3D: other densities, the interpolant, single precision" begin
    K = Laplace3D()
    tol = 1e-3
    bc = BoxCode(K, box3_f; bbox=UNIT_CUBE, tol=tol)
    X = box_nodes(bc)
    u = volume_potential(bc)
    ws = BoxWorkspace(bc)
    u2 = similar(u)
    volume_potential!(u2, bc, bc.density, ws)
    @test u2 == u
    g = [sin(7x[1]) * exp(x[2]) * (1 + x[3]^2) for x in X]
    ug = volume_potential(bc, g)
    @test volume_potential(bc, 2 .* bc.density .- 3 .* g) ≈ 2 .* u .- 3 .* ug rtol = 1e-11
    uc = volume_potential(bc, complex.(bc.density, g))
    @test eltype(uc) == ComplexF64
    @test real.(uc) ≈ u rtol = 1e-12
    @test imag.(uc) ≈ ug rtol = 1e-12
    d = ForwardDiff.Dual{Nothing}
    ud = volume_potential(bc, d.(bc.density, g))
    @test ForwardDiff.value.(ud) ≈ u rtol = 1e-12
    @test ForwardDiff.partials.(ud, 1) ≈ ug rtol = 1e-12
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    @test all(==(0), a)
    same, contiguous, e = boxcode_threads_and_fold(bc, ws)
    @test same && contiguous
    @test e < 1e-12
    # the buffers of a product are bounded, whatever the tree
    @test length(ws.R) <= max(1 << 24, 64 * size(ws.R, 1))
    # the leaf interpolant
    @test evaluate(bc, u, vec(X)) ≈ vec(u) rtol = 1e-12
    rng = MersenneTwister(5)
    ts = vcat(uniform_points3(rng, 2000), [P3(0.62, 0.57, 0.44) + 0.03 * randn(rng, P3) for _ in 1:500],
              [P3(0, 0, 0), P3(1, 1, 1), P3(0.5, 0.5, 0.5), P3(0.25, 1.0, 0.5)])
    v = evaluate(bc, u, ts)
    @test maximum(abs(v[j] - box3_u(ts[j]...)) for j in eachindex(ts)) < 10 * tol * bc.scale
    @test_throws ArgumentError evaluate(bc, u, [P3(1.5, 0.5, 0.5)])
    # single precision
    K32 = Laplace3D(Float32)
    f32(x, y, z) = Float32(box3_f(Float64(x), Float64(y), Float64(z)))
    b32 = BoxCode(K32, f32; bbox=(SVector(0f0, 0f0, 0f0), 1f0), tol=1e-3)
    @test eltype(b32.density) == Float32 && b32.scale isa Float32 && eltype(b32.tables.reps[1]) == Float32
    u32 = volume_potential(b32)
    @test eltype(u32) == Float32
    X32 = box_nodes(b32)
    @test maximum(abs(u32[k] - box3_u(Float64.(X32[k])...)) for k in eachindex(u32)) < 1e-3 * b32.scale
end

# ---- the Stokeslets ----

# u = ∇^⊥ψ in two dimensions and ∇ψ × e in three, ψ a sum of Gaussians a·exp(-|x - c|²/σ²), and a pressure
# p of Gaussians b·exp(-|x - c|²/σ²): f = -Δu + ∇p, and in free space u is the volume potential of f with
# the Stokeslet. ∇Δ of the Gaussian g is g·(x - c)·(4(D + 2)/σ⁴ - 8|x - c|²/σ⁶).
const STOKES2_GAUSSIANS = ((P2(0.40, 0.45), 0.05, 1.0, 0.7), (P2(0.66, 0.58), 0.02, 0.5, -1.0))
const STOKES3_GAUSSIANS = ((P3(0.40, 0.45, 0.52), 0.06, 1.0, 0.7), (P3(0.62, 0.57, 0.44), 0.035, 0.6, -1.0))
const STOKES3_AXIS = normalize(P3(1, 2, -1))
function stokes2_u(x, y)
    return sum(STOKES2_GAUSSIANS) do (c, σ, a, b)
        d = SVector(x, y) - c
        gψ = -2a / σ^2 * exp(-dot(d, d) / σ^2) * d                # ∇ψ
        SVector(gψ[2], -gψ[1])
    end
end
function stokes2_f(x, y)
    return sum(STOKES2_GAUSSIANS) do (c, σ, a, b)
        d = SVector(x, y) - c
        r2 = dot(d, d)
        g = exp(-r2 / σ^2)
        gΔ = a * g * (16 / σ^4 - 8r2 / σ^6) * d                   # ∇Δψ
        -SVector(gΔ[2], -gΔ[1]) - 2b / σ^2 * g * d
    end
end
function stokes3_u(x, y, z)
    return sum(STOKES3_GAUSSIANS) do (c, σ, a, b)
        d = SVector(x, y, z) - c
        cross(-2a / σ^2 * exp(-dot(d, d) / σ^2) * d, STOKES3_AXIS)
    end
end
function stokes3_f(x, y, z)
    return sum(STOKES3_GAUSSIANS) do (c, σ, a, b)
        d = SVector(x, y, z) - c
        r2 = dot(d, d)
        g = exp(-r2 / σ^2)
        -cross(a * g * (20 / σ^4 - 8r2 / σ^6) * d, STOKES3_AXIS) - 2b / σ^2 * g * d
    end
end
# the values of a vector field at the leaves' nodes as the box code holds them: component major
function nodal(g, X::Matrix{SVector{D,T}}) where {D,T}
    C = length(g(X[1]...))
    return reshape([g(X[j, c]...)[a] for j in axes(X, 1), a in 1:C, c in axes(X, 2)], C * size(X, 1), size(X, 2))
end

@testset "the Stokes fields are solutions" begin
    # -Δu + ∇p = f and ∇·u = 0, by automatic differentiation
    x0 = P2(0.43, 0.41)
    lap(F, x) = sum(ForwardDiff.derivative(t -> ForwardDiff.derivative(s -> F(x + s * e), t), 0.0) for e in (P2(1, 0), P2(0, 1)))
    p2(x) = sum(b * exp(-dot(x - c, x - c) / σ^2) for (c, σ, a, b) in STOKES2_GAUSSIANS)
    @test -lap(x -> stokes2_u(x...), x0) + ForwardDiff.gradient(p2, x0) ≈ stokes2_f(x0...) rtol = 1e-10
    @test abs(tr(ForwardDiff.jacobian(x -> stokes2_u(x...), x0))) < 1e-10 * norm(ForwardDiff.jacobian(x -> stokes2_u(x...), x0))
    y0 = P3(0.43, 0.41, 0.55)
    lap3(F, x) = sum(ForwardDiff.derivative(t -> ForwardDiff.derivative(s -> F(x + s * e), t), 0.0) for e in (P3(1, 0, 0), P3(0, 1, 0), P3(0, 0, 1)))
    p3(x) = sum(b * exp(-dot(x - c, x - c) / σ^2) for (c, σ, a, b) in STOKES3_GAUSSIANS)
    @test -lap3(x -> stokes3_u(x...), y0) + ForwardDiff.gradient(p3, y0) ≈ stokes3_f(y0...) rtol = 1e-10
    @test abs(tr(ForwardDiff.jacobian(x -> stokes3_u(x...), y0))) < 1e-10 * norm(ForwardDiff.jacobian(x -> stokes3_u(x...), y0))
end

@testset "Stokes: tolerance to method" begin
    for (M, K) in ((KernelIndependent, Stokeslet2D()), (SquareKernelIndependent, Stokeslet2D()), (BlackBox, Stokeslet2D()),
                   (CubeKernelIndependent{3}, Stokeslet3D())), tol in (1e-2, 1e-3, 1e-6, 1e-9, 1e-12)
        m = method_for_tolerance(M, K, tol)
        @test m isa M
        @test method_tolerance(m) <= tol * (1 + 1e-9)
    end
    # the circles fail for the 2D Stokeslet at 16 points and are never given them
    ns = [method_for_tolerance(KernelIndependent, Stokeslet2D(), tol).nequiv for tol in exp10.(range(-1.5, -3.5; length=41))]
    @test 12 in ns && 20 in ns && !(16 in ns)
    @test method_for_tolerance(SquareKernelIndependent, Stokeslet2D(), 1e-6).p == 8
    @test method_for_tolerance(CubeKernelIndependent{3}, Stokeslet3D(), 1e-6).p == 8
    # the Laplace calibrations are those of other kernels too
    @test method_tolerance(KernelIndependent(Laplace2D(); nequiv=28)) == method_tolerance(KernelIndependent(Yukawa2D(1.0); nequiv=28))
end

@testset "2D Stokes: a tolerance in, that accuracy out: $(nameof(M))" for M in (KernelIndependent, SquareKernelIndependent, BlackBox)
    K = Stokeslet2D()
    scales = Float64[]
    for tol in (1e-3, 1e-6, 1e-9)
        bc = BoxCode(K, stokes2_f; bbox=UNIT_BOX, tol=tol, method=M)
        @test bc.ncomp == 2 && bc.order == default_order(tol) && bc.fmm.method isa M && bc.unresolved == 0
        push!(scales, bc.scale)
        X = box_nodes(bc)
        u = volume_potential(bc)
        @test size(u) == (2 * bc.order^2, length(bc.leaves))
        @test bc.density == nodal(stokes2_f, X)
        @test maximum(abs, u - nodal(stokes2_u, X)) < tol * bc.scale
    end
    @test scales[1] ≈ scales[3] rtol = 0.15
end

@testset "2D Stokes: a multipole longer than a parent's children's data" begin
    # S2M writes the multipoles: 2·64 + 1 rows (the point source's) against the 4·2·4² of
    # a parent's children's data at order 4; the workspace must hold the longer
    m = KernelIndependent(Stokeslet2D(); nequiv=64)
    @test FlexibleFMM.multipole_length(m) > 4 * 2 * 4^2
    bc = BoxCode(m, stokes2_f; bbox=UNIT_BOX, tol=1e-5, order=4)
    u = volume_potential(bc)
    @test maximum(abs, u - nodal(stokes2_u, box_nodes(bc))) < 1e-5 * bc.scale
end

@testset "2D Stokes: a polynomial density on an adaptive tree is integrated exactly" begin
    # as for the Laplace kernel: the reference is the root box integrated directly, entry by entry of the kernel
    K = Stokeslet2D()
    q = 8
    m = SquareKernelIndependent(K; p=16)
    tree = Tree(forced_rule(P2(0.3141, 0.6535), 8), P2(0, 0), 1.0; ghosts=false)
    g(t) = 2t - 1
    f(x, y) = P2((0.3 - 0.2g(x) + 0.5g(x)^3) * (1 + 0.7g(y)^(q - 1)), g(x)^(q - 1) * g(y)^2 - 0.4g(x) * g(y))
    leaves = findall(tree.leaf)
    X = [center(tree, i) + width(tree, tree.level[i]) / 2 * z for z in leaf_tensor_nodes(Val(2), q), i in leaves]
    bc = _boxcode(m, tree, q, nodal(f, X), 1e-12, 1.0, 0)
    @test bc.L2T[6] == l2t_by_unit_vectors(m, bc.fmm.ops[6], bc.xhat, width(tree, 6))
    @test bc.ncomp == 2 && box_nodes(bc) == X
    u = volume_potential(bc)
    r = TableRules(q)
    xh = leaf_points(q)
    Cf = [r.VI * [f(0.5 + 0.5 * xh[a], 0.5 + 0.5 * xh[b])[k] for a in 1:q, b in 1:q] * transpose(r.VI) for k in 1:2]
    M = zeros(q, q)
    err = 0.0; umax = 0.0
    for c in 1:max(1, length(leaves) ÷ 40):length(leaves), j in 1:5:q^2, a in 1:2
        ref = 0.0
        for b in 1:2
            _moments_inside!(M, KernelEntry(K, a, b), a == b ? log_scaling(K) : 0.0, X[j, c], P2(0.5, 0.5), 1.0, r, zeros(q), zeros(q))
            ref += dot(M, Cf[b])
        end
        err = max(err, abs(u[(a-1)*q^2+j, c] - ref)); umax = max(umax, abs(ref))
    end
    @test err < 5 * method_tolerance(m) * umax
    @test all(!isempty(nl.tgt) for nl in bc.near)
end

@testset "2D Stokes: other densities, the interpolant, single precision" begin
    K = Stokeslet2D()
    tol = 1e-6
    bc = BoxCode(K, stokes2_f; bbox=UNIT_BOX, tol=tol)
    X = box_nodes(bc)
    u = volume_potential(bc)
    ws = BoxWorkspace(bc)
    u2 = similar(u)
    volume_potential!(u2, bc, bc.density, ws)
    @test u2 == u
    g = nodal((x, y) -> P2(sin(7x) * exp(y), cos(3y) + x), X)
    ug = volume_potential(bc, g)
    @test volume_potential(bc, 2 .* bc.density .- 3 .* g) ≈ 2 .* u .- 3 .* ug rtol = 1e-11
    uc = volume_potential(bc, complex.(bc.density, g))
    @test real.(uc) ≈ u rtol = 1e-12
    @test imag.(uc) ≈ ug rtol = 1e-12
    d = ForwardDiff.Dual{Nothing}
    ud = volume_potential(bc, d.(bc.density, g))
    @test ForwardDiff.value.(ud) ≈ u rtol = 1e-12
    @test ForwardDiff.partials.(ud, 1) ≈ ug rtol = 1e-12
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    @test all(==(0), a)
    same, contiguous, e = boxcode_threads_and_fold(bc, ws)
    @test same && contiguous
    @test e < 1e-12
    # a force in one direction moves the fluid in both: the components are coupled
    g1 = copy(g); g1[end÷2+1:end, :] .= 0
    @test maximum(abs, volume_potential(bc, g1)[end÷2+1:end, :]) > 1e-3 * maximum(abs, ug)
    # the leaf interpolant: a vector per target
    n = bc.order^2
    v = evaluate(bc, u, vec(X))
    @test v isa Vector{P2}
    @test first.(v) ≈ vec(u[1:n, :]) rtol = 1e-12
    @test last.(v) ≈ vec(u[n+1:end, :]) rtol = 1e-12
    rng = MersenneTwister(5)
    ts = vcat(uniform_points(rng, 2000), [P2(0.66, 0.58) + 0.02 * P2(randn(rng), randn(rng)) for _ in 1:500])
    w = evaluate(bc, u, ts)
    @test maximum(norm(w[j] - stokes2_u(ts[j]...)) for j in eachindex(ts)) < 10 * tol * bc.scale
    @test_throws ArgumentError evaluate!(zeros(length(ts)), bc, u, ts)
    @test_throws DimensionMismatch volume_potential(bc, g[1:n, :])
    # the density has the kernel's components
    @test_throws ArgumentError BoxCode(K, (x, y) -> 1.0; bbox=UNIT_BOX, tol=1e-3)
    @test_throws ArgumentError BoxCode(K, (x, y) -> P3(x, y, 0); bbox=UNIT_BOX, tol=1e-3)
    # a tuple is a density too
    bt = BoxCode(K, (x, y) -> Tuple(stokes2_f(x, y)); bbox=UNIT_BOX, tol=tol)
    @test bt.density == bc.density
    # single precision
    K32 = Stokeslet2D(Float32)
    f32(x, y) = Float32.(stokes2_f(Float64(x), Float64(y)))
    b32 = BoxCode(K32, f32; bbox=(SVector(0f0, 0f0), 1f0), tol=1e-4)
    u32 = volume_potential(b32)
    @test eltype(u32) == Float32 && b32.scale isa Float32
    @test maximum(abs, u32 - nodal(stokes2_u, [Float64.(x) for x in box_nodes(b32)])) < 1e-4 * b32.scale
end

@testset "3D Stokes: a tolerance in, that accuracy out" begin
    K = Stokeslet3D()
    tol = 1e-2
    bc = BoxCode(K, stokes3_f; bbox=UNIT_CUBE, tol=tol, threaded=true)
    @test bc.ncomp == 3 && bc.order == 6 && bc.fmm.method isa CubeKernelIndependent{3} && bc.fmm.method.p == 4
    @test bc.wpow == 2 && bc.clog == 0
    # the S2M of the last level is that of level 3 scaled (before the fold); the L2T is the method's `l2t` of the unit vectors
    let m = bc.fmm.method, tree = bc.fmm.tree, l = nlevels(tree)
        @test _s2m_degree(m) == -1 && l > 3
        @test bc.S2M[l] ≈ _fold_s2m(m, bc.fmm.ops[l], _volume_s2m(m, bc.fmm.ops[l], 6, width(tree, l), Val(3))) rtol = 1e-13
        @test bc.L2T[l] == l2t_by_unit_vectors(m, bc.fmm.ops[l], bc.xhat, width(tree, l))
    end
    X = box_nodes(bc)
    u = volume_potential(bc)
    @test size(u) == (3 * 6^3, length(bc.leaves))
    @test bc.density == nodal(stokes3_f, X)
    ue = nodal(stokes3_u, X)
    @test maximum(abs, u - ue) < tol * bc.scale
    # the scale is of the size of u
    @test 0.2 < bc.scale / maximum(abs, ue) < 5
    # other densities: linear, complex, dual; no allocations
    g = nodal((x, y, z) -> P3(sin(7x) * exp(y), cos(3y) + z, x * z), X)
    ug = volume_potential(bc, g)
    uc = volume_potential(bc, complex.(bc.density, g))
    @test real.(uc) ≈ u rtol = 1e-12
    @test imag.(uc) ≈ ug rtol = 1e-12
    ws = BoxWorkspace(bc)
    u2 = similar(u)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    @test all(==(0), a)
    same, contiguous, e = boxcode_threads_and_fold(bc, ws)
    @test same && contiguous
    @test e < 1e-12
    # the leaf interpolant
    rng = MersenneTwister(5)
    ts = vcat(uniform_points3(rng, 1000), [P3(0.62, 0.57, 0.44) + 0.03 * randn(rng, P3) for _ in 1:300])
    w = evaluate(bc, u, ts)
    @test w isa Vector{P3}
    @test maximum(norm(w[j] - stokes3_u(ts[j]...)) for j in eachindex(ts)) < 10 * tol * bc.scale
    # a method instance at a tighter tolerance, on a low order
    m = CubeKernelIndependent{3}(K; p=6)
    b6 = BoxCode(m, stokes3_f; bbox=UNIT_CUBE, tol=1e-3, order=4, threaded=true)
    u6 = volume_potential(b6)
    @test maximum(abs, u6 - nodal(stokes3_u, box_nodes(b6))) < 1e-3 * b6.scale
end

# An application with a workspace allocates nothing on one thread; on more, its threaded loops' tasks, as many on a
# tree of 8 times the leaves (the spectral M2L boxed a tuple at every entry of every target, 44 MB an application of
# bench/volume's `many` at tol 1e-5 on one thread)
function boxcode_application_allocations(bc)
    ws = BoxWorkspace(bc)
    u = similar(bc.density)
    volume_potential!(u, bc, bc.density, ws)
    return minimum(@allocated(volume_potential!(u, bc, bc.density, ws)) for _ in 1:3)
end
@testset "3D: an application's allocations: $(nameof(typeof(K)))" for (K, f) in ((Laplace3D(), box3_f), (Stokeslet3D(), stokes3_f))
    a = [boxcode_application_allocations(BoxCode(CubeKernelIndependent{3}(K; p=4), f; bbox=UNIT_CUBE, tol=1e-2, order=4,
                                                 min_level=L, max_level=L)) for L in (3, 4)]
    if Threads.nthreads() == 1
        @test a == [0, 0]
    else
        @test a[2] < 3 * a[1]
    end
end

# The truncated basis (`degree = n`): the result is the projection of the tensor box
# code's on the projected density, P·bc(P f), with P = V·A the projection onto the
# Chebyshev coefficients of total degree ≤ n, to rounding: on adaptive trees with
# coarse sources, with the log term in 2D, with the symmetry classes in 3D, for the Stokeslets'
# components. The full set of coefficients is the tensor box code itself. A degree
# refines on the coefficients it keeps, so the tensor box code compared with is built on
# the same tree.
@testset "coefficients of total degree ≤ n: $(name)" for (name, K, f, box, q, n, kw) in (
        ("Laplace 2D, circles", Laplace2D(), box_f, UNIT_BOX, 6, 4, (; tol=1e-6, min_level=4)),
        ("Laplace 2D, squares", Laplace2D(), box_f, UNIT_BOX, 6, 6, (; tol=1e-6, min_level=4, method=SquareKernelIndependent)),
        ("Laplace 3D", Laplace3D(), box3_f, UNIT_CUBE, 5, 5, (; tol=1e-3)),
        ("Stokeslet 2D", Stokeslet2D(), stokes2_f, UNIT_BOX, 6, 5, (; tol=1e-4)),
        ("Stokeslet 3D", Stokeslet3D(), stokes3_f, UNIT_CUBE, 4, 4, (; tol=1e-2)))
    D = length(box[1])
    b1 = BoxCode(K, f; bbox=box, order=q, degree=n, kw...)
    tensor(b) = _boxcode(b.fmm.method, b.fmm.tree, q, b.density, b.tol, 1.0, 0)
    b0 = tensor(b1)
    @test b1.degree == n && b0.degree === nothing && b1.leaves == b0.leaves
    @test any(!isempty(b1.near[cl].tgt) for cl in findall(b1.tables.coarse))
    A, V = coefficient_maps(Val(D), q, n)
    S = coefficient_set(Val(D), q, n)
    @test S[1] == 1 && length(S) == count(I -> sum(Tuple(I)) - D <= n, CartesianIndices(ntuple(_ -> q, D)))
    @test size(A) == (length(S), q^D) && A * V ≈ I
    P = kron(Matrix(1.0I, b0.ncomp, b0.ncomp), V * A)
    u1 = volume_potential(b1)
    ref = P * volume_potential(b0, P * b0.density)
    @test maximum(abs, u1 - ref) <= 1e-12 * maximum(abs, ref)
    # another density, and its derivative through dual numbers
    g = randn(MersenneTwister(3), size(b0.density))
    ug = volume_potential(b1, g)
    @test maximum(abs, ug - P * volume_potential(b0, P * g)) <= 1e-12 * maximum(abs, ug)
    ud = volume_potential(b1, ForwardDiff.Dual{Nothing}.(b1.density, g))
    @test ForwardDiff.value.(ud) ≈ u1 rtol = 1e-12
    @test ForwardDiff.partials.(ud, 1) ≈ ug rtol = 1e-12
    # all the coefficients: the tensor box code, on the tensor code's tree
    bf = BoxCode(K, f; bbox=box, order=q, degree=D * (q - 1), kw...)
    @test bf.leaves == BoxCode(K, f; bbox=box, order=q, kw...).leaves
    u0 = volume_potential(tensor(bf))
    @test maximum(abs, volume_potential(bf) - u0) <= 1e-12 * maximum(abs, u0)
    # no allocations in the stages, nor in the last product
    ws = BoxWorkspace(b1)
    u2 = similar(u1)
    volume_potential!(u2, b1, b1.density, ws)
    @test u2 == u1
    a = boxcode_stage_allocations(b1, ws, ws.U, b1.density)
    a = boxcode_stage_allocations(b1, ws, ws.U, b1.density)
    @test all(==(0), a)
    @test (@allocated mul!(u2, b1.V, ws.U)) == 0
    # on threads, the serial near field: bit for bit by pieces, to rounding by Julia's threads
    U1, U2, U3 = zero(ws.U), zero(ws.U), zero(ws.U)
    _near!(U1, b1, ws; threaded=false)
    _near!(U2, b1, ws; threaded=true, path=:blas)
    _near!(U3, b1, ws; threaded=true, path=:threads)
    @test U1 == U2
    @test maximum(abs, U3 - U1) <= 1e-14 * maximum(abs, U1)
    @test boxcode_products_paths(b1) < 1e-13
    # on a device (KernelAbstractions' CPU backend): every stage on the coefficients, values in and out, the host's
    # to rounding; every list in several chunks; in single precision; after a non-finite density, the clean result
    dbc = DeviceBoxCode(b1)
    @test dbc.co && dbc.nq == size(b1.A, 1) < dbc.nv == size(u1, 1)
    ud = similar(u1)
    @test mrd(volume_potential!(ud, dbc, b1.density), u1) < 1e-13
    @test mrd(volume_potential!(ud, dbc, g), ug) < 1e-13
    dch = DeviceBoxCode(b1; chunk=64, near_chunk=8, near_kernels=true)
    @test mrd(volume_potential!(ud, dch, g), ug) < 1e-13
    d32 = DeviceBoxCode(b1; eltype=Float32)
    @test mrd(volume_potential!(Matrix{Float32}(undef, size(g)), d32, Float32.(g)), ug) < 1e-5
    bad = copy(g); bad[2, 3] = NaN
    @test any(!isfinite, volume_potential!(ud, dbc, bad))
    @test mrd(volume_potential!(ud, dbc, g), ug) < 1e-13
    @test_throws DimensionMismatch volume_potential!(ud, dbc, ws.U)
    @test_throws ArgumentError BoxCode(K, f; bbox=box, order=q, degree=-1, kw...)
end

# A density of one variable has Chebyshev coefficients on that axis only, all of which a
# degree n ≥ q - 1 keeps: its tail is then the tensor code's, the last two per axis, and
# so is its tree (with S's shells alone, n ≥ q saw none of them)
@testset "a degree n ≥ q refines on the axes" begin
    slab(x, y, z) = exp(-(x - 0.3)^2 / 0.004)
    for q in (5, 6)
        t = BoxCode(Laplace3D(), slab; bbox=UNIT_CUBE, tol=1e-4, order=q).leaves
        for n in (q, q + 2)
            @test BoxCode(Laplace3D(), slab; bbox=UNIT_CUBE, tol=1e-4, order=q, degree=n).leaves == t
        end
    end
end

# the tables on the coefficients: every table, the permuted ones included, is A·T·V of
# the table on the values (block diagonal A and V for the Stokeslet's components)
@testset "the tables on the coefficients: $(nameof(typeof(K)))" for (K, D, q, n) in
        ((Laplace3D(), 3, 4, 4), (Stokeslet3D(), 3, 3, 3), (Laplace2D(), 2, 5, 4), (Stokeslet2D(), 2, 4, 3))
    nt = near_tables(K, Val(D), q)
    A, V = coefficient_maps(Val(D), q, n)
    ct = coefficient_tables(nt, A, V)
    C = nt.ncomp
    AC, VC = kron(Matrix(1.0I, C, C), A), kron(Matrix(1.0I, C, C), V)
    ts = findall(!=(0), nt.class)
    @test all(expand_table(ct, t) ≈ AC * expand_table(nt, t) * VC for t in ts)
    @test ct.permuted == nt.permuted && size(ct.nodes) == (C * size(A, 1), size(nt.nodes, 2))
end

@testset "a box code takes the tables of its kernel, order and basis from another alive" begin
    f(x, y, z) = exp(-40 * ((x - 0.4)^2 + (y - 0.55)^2 + (z - 0.5)^2))
    box = (P3(0, 0, 0), 1.0)
    build(n, tol) = BoxCode(CubeKernelIndependent{3}(Laplace3D(); p=4), f; bbox=box, tol=tol, order=5, degree=n)
    b1 = build(6, 1e-3)
    b2 = build(6, 1e-2)
    b3 = build(nothing, 1e-2)
    @test b2.tables.reps === b1.tables.reps          # the same basis: the same tables
    @test b3.tables.reps !== b1.tables.reps          # another basis: its own
    # a box code built without any held is the same
    empty!(FlexibleFMM._TABLES)
    b4 = build(6, 1e-2)
    @test b4.tables.reps !== b2.tables.reps && b4.tables.reps == b2.tables.reps && b4.scale == b2.scale
    @test volume_potential(b4) == volume_potential(b2)
    # released with the last box code that holds them
    held() = (b = build(7, 1e-2); WeakRef(b.tables.reps))
    w = held()
    GC.gc(); GC.gc()
    @test w.value === nothing
end
