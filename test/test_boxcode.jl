# The box code: the tree of a refinement rule, exactness for polynomial densities on
# adaptive trees (fine and coarse tables included), tolerance-driven accuracy against
# exact solutions, and the generic paths (other densities on the same tree, complex
# numbers, Float32, the leaf interpolant with dual targets); in two and in three
# dimensions, and for the Stokeslets; the truncated basis (`degree`) and the black box on the
# host and on the CPU's device. One covering run per method and kernel: Laplace 2D with the circles
# (KI) and the squares (SKI), the Stokeslet 2D with the circles and the black box (BB,
# the generic L2T), Laplace and the Stokeslet in 3D with the cubes; complex densities
# on Laplace 2D, dual densities on the Stokeslet 2D's degree path, Float32 on Laplace 3D.
# The sweeps over tolerances and methods are in test/extended/boxcode_sweeps.jl.
using FlexibleFMM: BoxWorkspace, VolumeS2M, default_order, method_for_tolerance, method_tolerance, near_tables, expand_table,
    _near_gather!, _near_add!, ColumnScale, basis_integrals, _s2m_degree, _volume_s2m, _fold_s2m, _target_columns, l2t, local_length, operator_eltype,
    TableRules, TableWork3, KernelEntry, DensityRule, _potential_mass, _ladder, _refine, _sample!, _moments_inside!, _tensor_apply!, _boxcode,
    _set_densities!, _far!, _near!, upward_pass!, downward_pass!, leaf_points, leaf_tensor_nodes,
    nlevels, nnodes, has_children, center, width, level_width, coefficient_set, coefficient_maps, coefficient_tables

# The near tables of the file, each built once (`BoxCode` builds its own; `_boxcode` takes them)
BX_TABLES = Dict{Tuple{Any,Int,Int},Any}()
bx_tables(K, D, q) = get!(() -> near_tables(K, Val(D), q), BX_TABLES, (K, D, q))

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
# a box code's tree on the unit box at refine_tol t in the basis of `degree`, its leaves' densities and its m, as
# `BoxCode(m, f; order=q, degree, refine_tol=t)` refines and samples them (without building its tables)
function bx_tree_density(f, K, ::Val{D}, q, degree, t) where {D}
    C = FlexibleFMM.ncomp(K, Val(D))
    rule = DensityRule(f, Float64, zero(SVector{D,Float64}), 1.0, q, FlexibleFMM.table_scaling(K, Val(D))[1] - D, t, 3, 20,
                       false, C; degree=degree)
    tree, _ = _refine(rule)
    lv = [i for i in 1:nnodes(tree) if tree.leaf[i]]
    dens = Matrix{Float64}(undef, C * q^D, length(lv))
    for (k, i) in enumerate(lv)
        _sample!(view(dens, :, k), f, rule.xhat, center(tree, i), width(tree, tree.level[i]), C)
    end
    return tree, dens, rule.mass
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
    pts = uniform_points(Xoshiro(1), 500)
    @test !all(Tree(pts; ppl=3).has_source)
end

@testset "tolerance to order and method" begin
    @test default_order.((1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12, 1e-13)) == (8, 8, 10, 12, 16, 16, 16)
    @test default_order.((1e-3, 1e-6, 1e-9, 1e-12), Val(2)) == (8, 12, 16, 16)
    @test default_order.((1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12), Val(3)) == (6, 6, 6, 8, 12, 12)
    tols = (1e-2, 1e-3, 1e-6, 1e-9, 1e-12)
    # every calibrated method delivers the tolerance it was chosen for
    ms = [method_for_tolerance(CubeKernelIndependent{3}, Laplace3D(), tol) for tol in tols]
    @test all(m -> m isa CubeKernelIndependent{3} && iseven(m.p), ms)
    @test all(method_tolerance(m) <= tol * (1 + 1e-9) for (m, tol) in zip(ms, tols))
    @test method_for_tolerance(CubeKernelIndependent{3}, Laplace3D(), 1e-3).p == 4
    @test method_for_tolerance(CubeKernelIndependent{3}, Laplace3D(), 1e-6).p == 8
    K = Laplace2D()
    @test all((m = method_for_tolerance(M, K, tol); m isa M && method_tolerance(m) <= tol * (1 + 1e-9))
              for M in (KernelIndependent, SquareKernelIndependent, BlackBox), tol in tols)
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
    rng = Xoshiro(11)
    nt = bx_tables(K, D, q)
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
    @test e < 1e-15                                     # measured 9.7e-17
end

@testset "the threads' ranges of the near field's add" begin
    # in order, disjoint and covering, each starting at a change of target: no target in two ranges
    tgt = [1, 1, 1, 2, 3, 3, 3, 3, 4, 5, 5, 6, 6, 6, 6, 6, 6, 7]
    n = length(tgt)
    rs = [[_target_columns(tgt, nth, t) for t in 1:nth] for nth in 1:n]
    @test all(r -> reduce(vcat, collect.(r)) == 1:n, rs)
    @test all(r -> all(isempty(c) || first(c) == 1 || tgt[first(c)] != tgt[first(c)-1] for c in r), rs)
    @test _target_columns(fill(4, 10), 3, 1) == 1:10
    @test isempty(_target_columns(fill(4, 10), 3, 2)) && isempty(_target_columns(fill(4, 10), 3, 3))
    @test [_target_columns(collect(1:6), 3, t) for t in 1:3] == [1:2, 3:4, 5:6]
end

# The circles at q = 8 on Gauss–Legendre nodes, the squares on Chebyshev nodes (the
# square method's only box code); the other orders and node kinds, and the black box,
# in test/extended/boxcode_sweeps.jl
@testset "a polynomial density on an adaptive tree is integrated exactly: $(nameof(typeof(m))), order $q, $nodes nodes" for (q, m, nodes, rtol) in
        ((8, KernelIndependent(Laplace2D(); nequiv=64), :legendre, 1e-13), (8, SquareKernelIndependent(Laplace2D(); p=16), :chebyshev, 1e-13))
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
    @test err < rtol * umax                             # measured 1.1e-14 (circles), 9.2e-15 (squares)
end

# A tolerance in, that accuracy out, against the exact solution: the circles at 1e-9 (order 16) and the squares at
# 1e-6 (order 12) on Chebyshev nodes
# (the contract, err < tol·scale, at 1e-9; the squares at 10× their measured error)
@testset "a tolerance in, that accuracy out: $(nameof(M)), $tol" for (M, tol, nodes, bound) in
        ((KernelIndependent, 1e-9, :legendre, 1.0), (SquareKernelIndependent, 1e-6, :chebyshev, 0.2))
    K = Laplace2D()
    ghat = maximum(abs, sum(expand_table(bx_tables(K, 2, 4), 5); dims=2))
    mass = 2 * 8π / exp(1)                               # ∫|f| of the two Gaussians
    bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=tol, method=M, min_level=4, nodes=nodes)
    @test bc.order == default_order(tol) && bc.tol == tol && bc.unresolved == 0 && bc.nodes === nodes
    @test bc.fmm.method isa M
    # the scale is the same number whatever the order: ĝ·∫|f|
    @test bc.scale ≈ ghat * mass rtol = 0.15             # measured 0.078, 0.074
    X = box_nodes(bc)
    u = volume_potential(bc)
    @test size(u) == size(X) == (bc.order^2, length(bc.leaves))
    @test bc.density == [box_f(x[1], x[2]) for x in X]
    @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < bound * tol * bc.scale   # measured 0.093·tol·scale, 0.019·tol·scale
end

@testset "the refinement" begin
    K = Laplace2D()
    # order 8 and 1e-7: at the default order, or with the refinement at √10·1e-6, the
    # floor's boxes already resolve the broad Gaussian
    bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-7, order=8, min_level=4)
    tree = bc.fmm.tree
    # refined at both Gaussians, and deeper at the narrow one, which is nevertheless
    # resolved less finely relative to its own width (its weight in u is the same)
    lev(p) = tree.level[locate(tree, p)]
    @test lev(P2(0.7, 0.6)) > lev(P2(0.4, 0.45)) > lev(P2(0.05, 0.95)) == 4
    wn = width(tree, lev(P2(0.7, 0.6))) / 0.002
    wb = width(tree, lev(P2(0.4, 0.45))) / 0.05
    @test wn > wb
    # f evaluated on threads gives the same tree and the same samples
    bt = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-7, order=8, min_level=4, threaded=true)
    @test bt.fmm.tree.cell == tree.cell && bt.density == bc.density && bt.scale == bc.scale
    # a method instance: the tolerance is what the method delivers
    m = KernelIndependent(K; nequiv=32)
    bi = BoxCode(m, box_f; bbox=UNIT_BOX, min_level=4)
    @test bi.tol == method_tolerance(m) && bi.order == default_order(bi.tol) && bi.fmm.method === m
    X = box_nodes(bi); u = volume_potential(bi)
    @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < bi.tol * bi.scale        # measured 0.11·tol·scale
    # a low order with a tight tolerance is legal: more leaves, same accuracy
    b4 = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, order=6, min_level=4)
    @test length(b4.leaves) > length(bc.leaves)
    X = box_nodes(b4); u = volume_potential(b4)
    @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < 1e-6 * b4.scale         # measured 0.14·tol·scale
    # a density that no order resolves: refinement stops at max_level and says so
    kink(x, y) = sqrt(abs(x - 0.3))
    bk = @test_logs (:warn, r"do not meet the tolerance") BoxCode(K, kink; bbox=UNIT_BOX, tol=1e-9, max_level=7)
    @test bk.unresolved > 0 && nlevels(bk.fmm) == 7
    # the zero density, an integer-valued one, another box
    b0 = BoxCode(K, (x, y) -> 0; bbox=UNIT_BOX, tol=1e-6)
    @test eltype(b0.density) == Float64 && all(iszero, volume_potential(b0)) && nlevels(b0.fmm) == 3
    sh = P2(-3.0, 2.0)
    bs = BoxCode(K, (x, y) -> box_f((x + 3) / 2, (y - 2) / 2) / 4; bbox=(sh, 2.0), tol=1e-6, min_level=4)
    X = box_nodes(bs); u = volume_potential(bs)
    # u(x) = v((x - sh)/2) solves -Δu = f/4 with f the unit-box density at the scaled point
    @test maximum(abs(u[k] - box_u(((X[k] - sh) / 2)...)) for k in eachindex(u)) < 1e-6 * bs.scale   # measured 0.16·tol·scale
    @test_throws ArgumentError BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-15)
    @test_throws ArgumentError BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, min_level=5, max_level=4)
    @test_throws ArgumentError BoxCode(Helmholtz2D(1.0), box_f; bbox=UNIT_BOX, tol=1e-6)
    @test_throws ArgumentError BoxCode(K, (x, y) -> P2(x, y); bbox=UNIT_BOX, tol=1e-6)
    @test_throws ArgumentError BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, method=SphericalHarmonics)
    @test_throws ArgumentError BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, nodes=:lobatto)
    # Float32's floor, before any evaluation of f
    @test_throws ArgumentError BoxCode(Laplace2D(Float32), (x, y) -> 1.0f0; bbox=(SVector(0f0, 0f0), 1f0), tol=1e-7)
end

@testset "a refinement tolerance of its own, and the tolerance ladder" begin
    K = Laplace3D()
    g(x, y, z) = exp(-40 * ((x - 0.4)^2 + (y - 0.55)^2 + (z - 0.5)^2)) + 0.5 * exp(-300 * ((x - 0.7)^2 + (y - 0.3)^2 + (z - 0.6)^2))
    bb = (P3(0, 0, 0), 1.0)
    q = 6
    fresh(t, n) = (r = DensityRule(g, Float64, P3(0, 0, 0), 1.0, q, -1, t, 3, 20, false; degree=n); (_refine(r)..., r))
    # each rung is the tree of a rule of its own at its refine_tol, leaf for leaf, in either basis (the ladder
    # threaded), and f is evaluated once per node of each box sampled
    nev = Threads.Atomic{Int}(0)
    gcount(x, y, z) = (Threads.atomic_add!(nev, 1); g(x, y, z))
    lad = _ladder(gcount, Float64, P3(0, 0, 0), 1.0, q, -1, (1e-4, 1e-2, 1e-3), (nothing, q + 2); threaded=true)
    @test nev[] == q^3 * length(lad.samples)
    @test [(r.degree, r.refine_tol) for r in lad.rungs] == [(n, t) for n in (nothing, q + 2) for t in (1e-4, 1e-3, 1e-2)]
    same = map(lad.rungs) do r
        t, η, rule = fresh(r.refine_tol, r.degree)
        t.cell == r.tree.cell && t.level == r.tree.level && t.leaf == r.tree.leaf && η == r.η && rule.mass == r.mass &&
            r.unresolved == rule.unresolved == 0
    end
    @test all(same)
    @test all(r -> 0 < r.η <= r.refine_tol, lad.rungs)            # an accepted leaf has δ·w² ≤ refine_tol·m
    # BoxCode's tree: by default at 10·tol; another refine_tol moves the tree and nothing else
    bl = BoxCode(K, g; bbox=bb, tol=1e-5, order=q, refine_tol=1e-2)
    @test bl.tol == 1e-5 && bl.fmm.method.p == method_for_tolerance(CubeKernelIndependent{3}, K, 1e-5).p
    r2 = lad.rungs[3]
    @test (r2.degree, r2.refine_tol) == (nothing, 1e-2) && bl.fmm.tree.cell == r2.tree.cell && bl.fmm.tree.leaf == r2.tree.leaf
    @test fresh(10 * 1e-5, nothing)[1].cell == lad.rungs[1].tree.cell && length(bl.leaves) < count(lad.rungs[1].tree.leaf)
    bd = BoxCode(K, g; bbox=bb, tol=1e-5, order=q)
    @test bd.fmm.tree.cell == lad.rungs[1].tree.cell && bd.fmm.tree.leaf == lad.rungs[1].tree.leaf
    @test_throws ArgumentError BoxCode(K, g; bbox=bb, tol=1e-5, refine_tol=0.0)
    @test_throws ArgumentError BoxCode(K, g; bbox=bb, tol=1e-5, refine_tol=NaN)
    # a polynomial both bases hold: no box has a tail or an interpolation error, so every rung is the uniform tree of
    # min_level (level 3: 64 leaves) and η is rounding
    pl = _ladder((x, y, z) -> 1 + x * y - z^2, Float64, P3(0, 0, 0), 1.0, q, -1, (1e-10, 1e-4), (nothing, q + 2))
    @test all(r -> count(r.tree.leaf) == 64 && all(i -> !r.tree.leaf[i] || r.tree.level[i] == 3, 1:nnodes(r.tree)), pl.rungs)
    @test maximum(r -> r.η, pl.rungs) < 1e-15                   # measured 1.2e-16
    # two dimensions (a log kernel: a = 0, m = ∫|f|), against BoxCode's tree at its default refine_tol √10·tol
    l2 = _ladder(box_f, Float64, P2(0, 0), 1.0, 8, 0, (sqrt(10) * 1e-6, 1e-3), (nothing,))
    @test all(l2.rungs) do r
        t, η = _refine(DensityRule(box_f, Float64, P2(0, 0), 1.0, 8, 0, r.refine_tol, 3, 20, false))
        t.cell == r.tree.cell && t.level == r.tree.level && t.leaf == r.tree.leaf && 0 < r.η == η <= r.refine_tol
    end
    @test BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-6, order=8).fmm.tree.cell == l2.rungs[1].tree.cell
end

# One box code of Laplace 2D at 1e-6 (the circles, order 12) for the test sets below
BX_L2 = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-6)

@testset "the leaves' nodes, Gauss–Legendre or Chebyshev" begin
    K = Laplace2D()
    bg = BX_L2
    bch = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, nodes=:chebyshev)
    @test bg.nodes === :legendre && bch.nodes === :chebyshev
    @test occursin("chebyshev nodes", sprint(show, bch)) && !occursin("chebyshev", sprint(show, bg))
    # each on its own nodes, each to the tolerance
    for b in (bg, bch)
        x1 = leaf_points(b.order; nodes=b.nodes)
        @test b.xhat == leaf_tensor_nodes(Val(2), b.order; nodes=b.nodes) && b.xhat[2] == P2(x1[2], x1[1])
        X = box_nodes(b); u = volume_potential(b)
        @test b.density == [box_f(x[1], x[2]) for x in X]
        @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < 1e-6 * b.scale     # measured 0.16·tol·scale, both
        # the interpolant of the potential between the nodes
        ts = [P2(0.1 + 0.8 * rand(Xoshiro(k)), 0.1 + 0.8 * rand(Xoshiro(k + 100))) for k in 1:50]
        @test maximum(abs.(evaluate(b, u, ts) .- [box_u(t...) for t in ts])) < 2e-8 * b.scale  # measured 2.2e-9, 2.0e-9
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
    bc = BX_L2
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
    @test volume_potential(bc, 2 .* bc.density .- 3 .* g) ≈ 2 .* u .- 3 .* ug rtol = 4e-14   # measured 3.8e-15
    # complex densities: the real and imaginary parts separately
    uc = volume_potential(bc, complex.(bc.density, g))
    @test eltype(uc) == ComplexF64
    @test real.(uc) ≈ u rtol = 1e-12
    @test imag.(uc) ≈ ug rtol = 1e-12
    # wrong sizes are refused
    @test_throws DimensionMismatch volume_potential(bc, g[:, 1:end-1])
    @test_throws DimensionMismatch volume_potential!(zeros(2, 2), bc, bc.density, ws)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    @test all(==(0), a)
    same, contiguous, e = boxcode_threads_and_fold(bc, ws)
    @test same && contiguous
    @test e < 2e-14                                     # measured 1.5e-15
end

@testset "the leaf interpolant" begin
    bc = BX_L2
    tol = bc.tol
    u = volume_potential(bc)
    X = box_nodes(bc)
    # at the nodes it returns the nodal values
    @test evaluate(bc, u, vec(X)) ≈ vec(u) rtol = 1e-13                 # measured 1.3e-14
    rng = Xoshiro(5)
    ts = vcat(uniform_points(rng, 2000), [P2(0.7, 0.6) + 0.004 * P2(randn(rng), randn(rng)) for _ in 1:500],
              [P2(0, 0), P2(1, 1), P2(0.5, 0.5), P2(0.25, 1.0)])
    v = evaluate(bc, u, ts)
    @test maximum(abs(v[j] - box_u(ts[j]...)) for j in eachindex(ts)) < 0.5 * tol * bc.scale   # measured 0.041·tol·scale
    out = similar(v)
    @test evaluate!(out, bc, u, ts) == v
    # a matrix of points, complex values, dual targets (the interpolant's derivative)
    @test evaluate(bc, u, reduce(hcat, ts[1:50])) == v[1:50]
    @test evaluate(bc, complex.(u, 2 .* u), ts[1:50]) ≈ complex.(v[1:50], 2 .* v[1:50]) rtol = 1e-13   # measured 0
    x0 = P2(0.41, 0.47)
    dx = ForwardDiff.partials(evaluate(bc, u, [x0 + tdual(0.0, 1.0) * P2(1, 0)])[1], 1)
    ex = -2 * (x0[1] - 0.40) / 0.05^2 * exp(-((x0[1] - 0.40)^2 + (x0[2] - 0.45)^2) / 0.05^2)
    @test dx ≈ ex rtol = 1e-6                                # measured 6.0e-8
    @test_throws ArgumentError evaluate(bc, u, [P2(1.5, 0.5)])
    @test_throws DimensionMismatch evaluate(bc, u[:, 1:end-1], ts)
end

# ---- three dimensions ----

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
    bc = _boxcode(m, tree, q, dens, 1e-9, 1.0, 0; tables=bx_tables(K, 3, q))
    @test bc.leaves == leaves && bc.wpow == 2 && bc.clog == 0
    # the kernel is homogeneous: the S2M of the finer levels is that of level 3, scaled (before the fold)
    @test _s2m_degree(m) == -1
    for l in (4, 6)
        @test bc.S2M[l] ≈ _fold_s2m(m, bc.fmm.ops[l], _volume_s2m(m, bc.fmm.ops[l], q, width(tree, l), Val(3))) rtol = 1e-13   # measured 0: the widths are powers of 2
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
    for c in 1:max(1, length(leaves) ÷ 20):length(leaves), j in 1:23:q^3
        fill!(M, 0.0)
        _moments_inside!(M, K, X[j, c], P3(0.5, 0.5, 0.5), 1.0, r, wk)
        ref = dot(vec(M), C)
        err = max(err, abs(u[j, c] - ref)); umax = max(umax, abs(ref))
    end
    @test err < 5e-9 * umax                             # measured 4.8e-10 (method_tolerance(m) = 4.0e-9)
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
    bc = BoxCode(K, (x, y, z) -> 1.0; bbox=(o, 2.0), tol=1e-3)
    @test laplace_cube_potential(P3(0, 0, 0), P3(0, 0, 0), 1.0) ≈ 2.3800774 / 4π rtol = 1e-7   # measured 1.5e-8: the constant's 8 digits
    @test bc.order == 6 && nlevels(bc.fmm) == 3 && length(bc.leaves) == 64
    # ĝ: the largest potential of the unit density on the unit box at its nodes
    ghat = maximum(laplace_cube_potential(z / 2, P3(0, 0, 0), 1.0) for z in bc.xhat)
    @test bc.scale ≈ 4 * ghat rtol = 3e-13                              # measured 2.6e-14
    X = box_nodes(bc)
    u = volume_potential(bc)
    @test maximum(abs(u[k] - laplace_cube_potential(X[k], o .+ 1.0, 2.0)) for k in eachindex(u)) < 4e-4 * bc.scale   # measured 3.6e-5
end

# One box code of Laplace 3D at 1e-3 (order 6, p = 4) for the two test sets below
BX_L3 = BoxCode(Laplace3D(), box3_f; bbox=UNIT_CUBE, tol=1e-3, threaded=true)

@testset "3D: a tolerance in, that accuracy out" begin
    K = Laplace3D()
    tol = 1e-3
    bc = BX_L3
    @test bc.order == default_order(tol, Val(3)) == 6 && bc.tol == tol && bc.unresolved == 0
    @test bc.fmm.method isa CubeKernelIndependent{3} && bc.fmm.method.p == 4
    X = box_nodes(bc)
    u = volume_potential(bc)
    @test size(u) == size(X) == (bc.order^3, length(bc.leaves))
    @test bc.density == [box3_f(x...) for x in X]
    @test maximum(abs(u[k] - box3_u(X[k]...)) for k in eachindex(u)) < tol * bc.scale    # measured 0.23·tol·scale
    tree = bc.fmm.tree
    lev(p) = tree.level[locate(tree, p)]
    # deeper at the narrow Gaussian; no corner box is more than one level below min_level
    # (each has a colleague that holds a part of a Gaussian)
    @test lev(P3(0.62, 0.57, 0.44)) > lev(P3(0.40, 0.45, 0.52)) > lev(P3(0.05, 0.95, 0.05)) == 4
    # the scale is of the size of u (max|u| = 1)
    @test 0.3 < bc.scale < 3
    # a method instance, another box: u(x) = v((x - sh)/2) solves -Δu = f/4
    sh = P3(-3.0, 2.0, 0.5)
    m = CubeKernelIndependent{3}(K; p=4)
    bs = BoxCode(m, (x, y, z) -> box3_f((x + 3) / 2, (y - 2) / 2, (z - 0.5) / 2) / 4; bbox=(sh, 2.0), threaded=true)
    @test bs.tol == method_tolerance(m) && bs.order == default_order(bs.tol, Val(3)) && bs.fmm.method === m
    X = box_nodes(bs); u = volume_potential(bs)
    @test maximum(abs(u[k] - box3_u(((X[k] - sh) / 2)...)) for k in eachindex(u)) < bs.tol * bs.scale   # measured 0.48·tol·scale
    @test bs.scale ≈ bc.scale rtol = 2e-5                                # measured 2.1e-6
    @test_throws ArgumentError BoxCode(Stokeslet3D(), box3_f; bbox=UNIT_CUBE, tol=1e-3)
    @test_throws ArgumentError BoxCode(Yukawa3D(1.0), box3_f; bbox=UNIT_CUBE, tol=1e-3)
    @test_throws ArgumentError BoxCode(K, box3_f; bbox=UNIT_CUBE, tol=1e-3, method=SphericalHarmonics)
end

@testset "3D: other densities, the interpolant, single precision" begin
    bc = BX_L3
    tol = bc.tol
    X = box_nodes(bc)
    u = volume_potential(bc)
    ws = BoxWorkspace(bc)
    u2 = similar(u)
    volume_potential!(u2, bc, bc.density, ws)
    @test u2 == u
    g = [sin(7x[1]) * exp(x[2]) * (1 + x[3]^2) for x in X]
    ug = volume_potential(bc, g)
    @test volume_potential(bc, 2 .* bc.density .- 3 .* g) ≈ 2 .* u .- 3 .* ug rtol = 1e-14   # measured 8.0e-16
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    @test all(==(0), a)
    same, contiguous, e = boxcode_threads_and_fold(bc, ws)
    @test same && contiguous
    @test e < 3e-14                                     # measured 2.4e-15
    # the buffers of a product are bounded, whatever the tree
    @test length(ws.R) <= max(1 << 24, 64 * size(ws.R, 1))
    # the leaf interpolant
    @test evaluate(bc, u, vec(X)) ≈ vec(u) rtol = 2e-14                 # measured 1.3e-15
    rng = Xoshiro(5)
    ts = vcat(uniform_points3(rng, 2000), [P3(0.62, 0.57, 0.44) + 0.03 * randn(rng, P3) for _ in 1:500],
              [P3(0, 0, 0), P3(1, 1, 1), P3(0.5, 0.5, 0.5), P3(0.25, 1.0, 0.5)])
    v = evaluate(bc, u, ts)
    @test maximum(abs(v[j] - box3_u(ts[j]...)) for j in eachindex(ts)) < 2.5 * tol * bc.scale   # measured 0.23·tol·scale
    @test_throws ArgumentError evaluate(bc, u, [P3(1.5, 0.5, 0.5)])
    # single precision (the host's only Float32 box code: the 2D ones are the device tests')
    K32 = Laplace3D(Float32)
    f32(x, y, z) = Float32(box3_f(Float64(x), Float64(y), Float64(z)))
    b32 = BoxCode(K32, f32; bbox=(SVector(0f0, 0f0, 0f0), 1f0), tol=1e-3)
    @test eltype(b32.density) == Float32 && b32.scale isa Float32 && eltype(b32.tables.reps[1]) == Float32
    u32 = volume_potential(b32)
    @test eltype(u32) == Float32
    X32 = box_nodes(b32)
    @test maximum(abs(u32[k] - box3_u(Float64.(X32[k])...)) for k in eachindex(u32)) < 1e-3 * b32.scale   # measured 0.23·tol·scale
end

# ---- the Stokeslets ----

@testset "the Stokes fields are solutions" begin
    # -Δu + ∇p = f and ∇·u = 0, by automatic differentiation
    x0 = P2(0.43, 0.41)
    lap(F, x) = sum(ForwardDiff.derivative(t -> ForwardDiff.derivative(s -> F(x + s * e), t), 0.0) for e in (P2(1, 0), P2(0, 1)))
    p2(x) = sum(b * exp(-dot(x - c, x - c) / σ^2) for (c, σ, a, b) in STOKES2_GAUSSIANS)
    @test -lap(x -> stokes2_u(x...), x0) + ForwardDiff.gradient(p2, x0) ≈ stokes2_f(x0...) rtol = 2e-15         # measured 1.7e-16
    @test abs(tr(ForwardDiff.jacobian(x -> stokes2_u(x...), x0))) < 2e-15 * norm(ForwardDiff.jacobian(x -> stokes2_u(x...), x0))
    y0 = P3(0.43, 0.41, 0.55)
    lap3(F, x) = sum(ForwardDiff.derivative(t -> ForwardDiff.derivative(s -> F(x + s * e), t), 0.0) for e in (P3(1, 0, 0), P3(0, 1, 0), P3(0, 0, 1)))
    p3(x) = sum(b * exp(-dot(x - c, x - c) / σ^2) for (c, σ, a, b) in STOKES3_GAUSSIANS)
    @test -lap3(x -> stokes3_u(x...), y0) + ForwardDiff.gradient(p3, y0) ≈ stokes3_f(y0...) rtol = 4e-15       # measured 3.2e-16
    @test abs(tr(ForwardDiff.jacobian(x -> stokes3_u(x...), y0))) < 2e-15 * norm(ForwardDiff.jacobian(x -> stokes3_u(x...), y0))   # measured 0, and 1.4e-16 in 2D
end

@testset "Stokes: tolerance to method" begin
    @test all((m = method_for_tolerance(M, K, tol); m isa M && method_tolerance(m) <= tol * (1 + 1e-9))
              for (M, K) in ((KernelIndependent, Stokeslet2D()), (SquareKernelIndependent, Stokeslet2D()), (BlackBox, Stokeslet2D()),
                             (CubeKernelIndependent{3}, Stokeslet3D())), tol in (1e-2, 1e-3, 1e-6, 1e-9, 1e-12))
    # the circles fail for the 2D Stokeslet at 16 points and are never given them
    ns = [method_for_tolerance(KernelIndependent, Stokeslet2D(), tol).nequiv for tol in exp10.(range(-1.5, -3.5; length=41))]
    @test 12 in ns && 20 in ns && !(16 in ns)
    @test method_for_tolerance(SquareKernelIndependent, Stokeslet2D(), 1e-6).p == 8
    @test method_for_tolerance(CubeKernelIndependent{3}, Stokeslet3D(), 1e-6).p == 8
    # the Laplace calibrations are those of other kernels too
    @test method_tolerance(KernelIndependent(Laplace2D(); nequiv=28)) == method_tolerance(KernelIndependent(Yukawa2D(1.0); nequiv=28))
end

@testset "2D Stokes: a tolerance in, that accuracy out; the components, the interpolant, tuples" begin
    K = Stokeslet2D()
    tol = 1e-6
    bc = BoxCode(K, stokes2_f; bbox=UNIT_BOX, tol=tol)
    @test bc.ncomp == 2 && bc.order == default_order(tol) && bc.fmm.method isa KernelIndependent && bc.unresolved == 0
    X = box_nodes(bc)
    u = volume_potential(bc)
    @test size(u) == (2 * bc.order^2, length(bc.leaves))
    @test bc.density == nodal(stokes2_f, X)
    @test maximum(abs, u - nodal(stokes2_u, X)) < 0.5 * tol * bc.scale          # measured 0.053·tol·scale
    g = nodal((x, y) -> P2(sin(7x) * exp(y), cos(3y) + x), X)
    ug = volume_potential(bc, g)
    @test volume_potential(bc, 2 .* bc.density .- 3 .* g) ≈ 2 .* u .- 3 .* ug rtol = 4e-14   # measured 3.6e-15
    # a force in one direction moves the fluid in both: the components are coupled
    g1 = copy(g); g1[end÷2+1:end, :] .= 0
    @test maximum(abs, volume_potential(bc, g1)[end÷2+1:end, :]) > 0.03 * maximum(abs, ug)   # measured 0.32
    # the leaf interpolant: a vector per target
    n = bc.order^2
    v = evaluate(bc, u, vec(X))
    @test v isa Vector{P2}
    @test first.(v) ≈ vec(u[1:n, :]) rtol = 2e-14                       # measured 1.3e-15
    @test last.(v) ≈ vec(u[n+1:end, :]) rtol = 2e-14                    # measured 1.6e-15
    rng = Xoshiro(5)
    ts = vcat(uniform_points(rng, 2000), [P2(0.66, 0.58) + 0.02 * P2(randn(rng), randn(rng)) for _ in 1:500])
    w = evaluate(bc, u, ts)
    @test maximum(norm(w[j] - stokes2_u(ts[j]...)) for j in eachindex(ts)) < 0.5 * tol * bc.scale   # measured 0.042·tol·scale
    @test_throws ArgumentError evaluate!(zeros(length(ts)), bc, u, ts)
    @test_throws DimensionMismatch volume_potential(bc, g[1:n, :])
    # the density has the kernel's components
    @test_throws ArgumentError BoxCode(K, (x, y) -> 1.0; bbox=UNIT_BOX, tol=1e-3)
    @test_throws ArgumentError BoxCode(K, (x, y) -> P3(x, y, 0); bbox=UNIT_BOX, tol=1e-3)
    # a tuple is a density too
    bt = BoxCode(K, (x, y) -> Tuple(stokes2_f(x, y)); bbox=UNIT_BOX, tol=tol)
    @test bt.density == bc.density
end

@testset "2D Stokes: a multipole longer than a parent's children's data" begin
    # S2M writes the multipoles: 2·64 + 1 rows (the point source's) against the 4·2·4² of
    # a parent's children's data at order 4; the workspace must hold the longer
    m = KernelIndependent(Stokeslet2D(); nequiv=64)
    @test FlexibleFMM.multipole_length(m) > 4 * 2 * 4^2
    bc = BoxCode(m, stokes2_f; bbox=UNIT_BOX, tol=1e-5, order=4)
    u = volume_potential(bc)
    @test maximum(abs, u - nodal(stokes2_u, box_nodes(bc))) < 4e-7 * bc.scale   # measured 3.7e-8
end

# the black box: the box code's only run of the generic L2T (`_volume_l2t` of the method's `l2t`), with two
# components
@testset "2D Stokes: a polynomial density on an adaptive tree is integrated exactly" begin
    # as for the Laplace kernel: the reference is the root box integrated directly, entry by entry of the kernel
    K = Stokeslet2D()
    q = 8
    m = BlackBox(K; p=14)
    tree = Tree(forced_rule(P2(0.3141, 0.6535), 8), P2(0, 0), 1.0; ghosts=false)
    g(t) = 2t - 1
    f(x, y) = P2((0.3 - 0.2g(x) + 0.5g(x)^3) * (1 + 0.7g(y)^(q - 1)), g(x)^(q - 1) * g(y)^2 - 0.4g(x) * g(y))
    leaves = findall(tree.leaf)
    X = [center(tree, i) + width(tree, tree.level[i]) / 2 * z for z in leaf_tensor_nodes(Val(2), q), i in leaves]
    bc = _boxcode(m, tree, q, nodal(f, X), 1e-12, 1.0, 0)
    # the translations' compression at the box code's floor (0.3·tol: the method's cutoff not given)
    @test isnan(m.tol) && bc.fmm.method.floor == FlexibleFMM._BB_CUT * 1e-12 && FlexibleFMM._BB_CUT == 0.3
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
    @test err < 6e-12 * umax                            # measured 5.7e-13 (method_tolerance(m) = 6.3e-11)
    @test all(!isempty(nl.tgt) for nl in bc.near)
    # the black box on a device (KernelAbstractions' CPU backend), the host's to rounding: the plan's compressed
    # translations and tensor passes, the box code's leaf steps (no pseudo-inverse); every list in chunks by the
    # GPUs' kernels; the translations by pairs of parents (forced: where the slots have `_BB_PAIR_MIN` pairs on
    # average) in one batch and in several, and by the sibling groups and lists. In 3D, with a degree and a Float64
    # plan in Float32: test/extended/device_boxcode_blackbox.jl
    dbc = DeviceBoxCode(bc)
    @test dbc.blocks === nothing && !dbc.plan.pinv
    g = randn(Xoshiro(17), size(bc.density))
    ug = volume_potential(bc, g)
    ud = similar(u)
    e = max(mrd(volume_potential!(ud, dbc, bc.density), u), mrd(volume_potential!(ud, dbc, g), ug))
    e = max(e, mrd(volume_potential!(ud, DeviceBoxCode(bc; chunk=64, near_chunk=16, near_kernels=true), g), ug))
    pm = FlexibleFMM._BB_PAIR_MIN[]
    dp, dpb = try
        FlexibleFMM._BB_PAIR_MIN[] = 0
        d1 = DeviceBoxCode(bc)
        FlexibleFMM._BB_PAIR_LB[] = 4                   # the pairs in several batches
        d1, DeviceBoxCode(bc)
    finally
        FlexibleFMM._BB_PAIR_MIN[] = pm
        FlexibleFMM._BB_PAIR_LB[] = 0
    end
    b = dp.plan.blocks
    @test any(!isnothing, b.pairs) && all(isempty, b.groups) && all(isnothing, b.lists)
    @test any(pr -> pr !== nothing && length(pr.kb) > 1, dpb.plan.blocks.pairs)
    dg = DeviceBoxCode(bc; pairs=false)
    @test all(isnothing, dg.plan.blocks.pairs)
    e = max(e, mrd(volume_potential!(ud, dp, g), ug), mrd(volume_potential!(ud, dpb, g), ug), mrd(volume_potential!(ud, dg, g), ug))
    @test e < 2e-13  # measured 1.7e-14
end

@testset "3D Stokes: a tolerance in, that accuracy out" begin
    K = Stokeslet3D()
    tol = 1e-2
    q = 4
    bc = BoxCode(K, stokes3_f; bbox=UNIT_CUBE, tol=tol, order=q, threaded=true)
    @test bc.ncomp == 3 && bc.order == q && bc.fmm.method isa CubeKernelIndependent{3} &&
          bc.fmm.method.p == method_for_tolerance(CubeKernelIndependent{3}, K, tol).p
    @test bc.wpow == 2 && bc.clog == 0
    # the S2M of the last level is that of level 3 scaled (before the fold); the L2T is the method's `l2t` of the unit vectors
    let m = bc.fmm.method, tree = bc.fmm.tree, l = nlevels(tree)
        @test _s2m_degree(m) == -1 && l > 3
        @test bc.S2M[l] ≈ _fold_s2m(m, bc.fmm.ops[l], _volume_s2m(m, bc.fmm.ops[l], q, width(tree, l), Val(3))) rtol = 1e-13   # measured 0: the widths are powers of 2
        @test bc.L2T[l] == l2t_by_unit_vectors(m, bc.fmm.ops[l], bc.xhat, width(tree, l))
    end
    X = box_nodes(bc)
    u = volume_potential(bc)
    @test size(u) == (3 * q^3, length(bc.leaves))
    @test bc.density == nodal(stokes3_f, X)
    ue = nodal(stokes3_u, X)
    @test maximum(abs, u - ue) < tol * bc.scale         # measured 0.094·tol·scale
    # the scale is of the size of u
    @test 0.2 < bc.scale / maximum(abs, ue) < 5
    # the leaf interpolant
    rng = Xoshiro(5)
    ts = vcat(uniform_points3(rng, 1000), [P3(0.62, 0.57, 0.44) + 0.03 * randn(rng, P3) for _ in 1:300])
    w = evaluate(bc, u, ts)
    @test w isa Vector{P3}
    @test maximum(norm(w[j] - stokes3_u(ts[j]...)) for j in eachindex(ts)) < 10 * tol * bc.scale   # measured 0.75·tol·scale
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
# the same tree. Two runs: the Stokeslet in 2D (BoxCode's degree; the tables in full,
# the log term of the second component, `u[b+1, j]` with b > 0; dual densities; the
# device in Float64, in chunks and in Float32) and in 3D (the classes' permutations
# with the signs of the coefficients of three components; the device in Float64).
# Laplace's single-component degree runs are the planner's (test_plan.jl).
function degree_checks(b1, b0, q, n, D)
    A, V = coefficient_maps(Val(D), q, n)
    S = coefficient_set(Val(D), q, n)
    P = kron(Matrix(1.0I, b0.ncomp, b0.ncomp), V * A)
    u1 = volume_potential(b1)
    ref = P * volume_potential(b0, P * b0.density)
    g = randn(Xoshiro(3), size(b0.density))
    ug = volume_potential(b1, g)
    return (; A, V, S, P, u1, g, ug, e=maximum(abs, u1 - ref) / maximum(abs, ref),
            eg=maximum(abs, ug - P * volume_potential(b0, P * g)) / maximum(abs, ug))
end

@testset "coefficients of total degree ≤ n: Stokeslet 2D" begin
    K, f, box, q, n, D = Stokeslet2D(), stokes2_f, UNIT_BOX, 6, 5, 2
    tol = 1e-4
    b1 = BoxCode(K, f; bbox=box, order=q, degree=n, tol=tol)
    tensor(b) = _boxcode(b.fmm.method, b.fmm.tree, q, b.density, b.tol, 1.0, 0; tables=bx_tables(K, D, q))
    b0 = tensor(b1)
    @test b1.degree == n && b0.degree === nothing && b1.leaves == b0.leaves
    @test any(!isempty(b1.near[cl].tgt) for cl in findall(b1.tables.coarse))
    c = degree_checks(b1, b0, q, n, D)
    @test c.S[1] == 1 && length(c.S) == count(I -> sum(Tuple(I)) - D <= n, CartesianIndices(ntuple(_ -> q, D)))
    @test size(c.A) == (length(c.S), q^D) && c.A * c.V ≈ I
    @test c.e <= 2e-14                                  # measured 1.8e-15
    @test c.eg <= 2e-14                                 # measured 2.0e-15
    u1, g, ug = c.u1, c.g, c.ug
    # its derivative through dual numbers
    ud = volume_potential(b1, tdual.(b1.density, g))
    @test ForwardDiff.value.(ud) ≈ u1 rtol = 1e-14                      # measured 0
    @test ForwardDiff.partials.(ud, 1) ≈ ug rtol = 1e-14                # measured 0
    # all the coefficients: the tensor box code, on the tensor code's tree
    bf = BoxCode(K, f; bbox=box, order=q, degree=D * (q - 1), tol=tol)
    lad = _ladder(f, Float64, box..., q, 0, (sqrt(10) * tol,), (nothing, D * (q - 1)); ncomp=2)
    @test lad.rungs[1].tree.cell == lad.rungs[2].tree.cell == bf.fmm.tree.cell
    u0 = volume_potential(tensor(bf))
    @test maximum(abs, volume_potential(bf) - u0) <= 2e-14 * maximum(abs, u0)   # measured 2.1e-15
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
    @test mrd(volume_potential!(ud, dbc, b1.density), u1) < 3e-14          # measured 2.2e-15
    @test mrd(volume_potential!(ud, dbc, g), ug) < 3e-14                   # measured 2.4e-15
    # the GPUs' near field (the kernels; the CPU backend takes the near field by threads), every list in chunks
    dch = DeviceBoxCode(b1; chunk=64, near_chunk=8, near_kernels=true)
    @test dch.threads === nothing && (dbc.threads !== nothing) == FlexibleFMM._host_by_threads(:auto)
    @test mrd(volume_potential!(ud, dch, g), ug) < 3e-14                   # measured 2.4e-15
    d32 = DeviceBoxCode(b1; eltype=Float32)
    @test mrd(volume_potential!(Matrix{Float32}(undef, size(g)), d32, Float32.(g)), ug) < 7e-6   # measured 6.5e-7
    bad = copy(g); bad[2, 3] = NaN
    @test any(!isfinite, volume_potential!(ud, dbc, bad))
    @test mrd(volume_potential!(ud, dbc, g), ug) < 3e-14                   # measured 2.4e-15
    @test_throws DimensionMismatch volume_potential!(ud, dbc, ws.U)
    @test_throws ArgumentError BoxCode(K, f; bbox=box, order=q, degree=-1, tol=tol)
end

@testset "coefficients of total degree ≤ n: Stokeslet 3D" begin
    K, f, q, n, D = Stokeslet3D(), stokes3_f, 4, 4, 3
    tol = 1e-2
    m = method_for_tolerance(CubeKernelIndependent{3}, K, tol)
    nt = bx_tables(K, D, q)
    tree, dens, mass = bx_tree_density(f, K, Val(3), q, n, 10 * tol)
    b1 = _boxcode(m, tree, q, dens, tol, mass, 0; degree=n, tables=nt)
    b0 = _boxcode(m, tree, q, dens, tol, mass, 0; tables=nt)
    @test b1.degree == n && b0.degree === nothing && b1.leaves == b0.leaves && b1.tables.permuted
    @test any(!isempty(b1.near[cl].tgt) for cl in findall(b1.tables.coarse))
    c = degree_checks(b1, b0, q, n, D)
    @test c.e <= 2e-14                                  # measured 1.9e-15
    @test c.eg <= 2e-14                                 # measured 1.9e-15
    # all the coefficients: the tensor box code
    tf, df, mf = bx_tree_density(f, K, Val(3), q, D * (q - 1), 10 * tol)
    bf = _boxcode(m, tf, q, df, tol, mf, 0; degree=D * (q - 1), tables=nt)
    u0 = volume_potential(_boxcode(m, tf, q, df, tol, mf, 0; tables=nt))
    @test maximum(abs, volume_potential(bf) - u0) <= 2e-14 * maximum(abs, u0)   # measured 1.5e-15
    # on threads, the serial near field through the classes' permutations: bit for bit by pieces, to rounding by
    # Julia's threads (the products summed in another order)
    ws = BoxWorkspace(b1)
    _set_densities!(ws, b1, c.g)
    U1, U2, U3 = zero(ws.U), zero(ws.U), zero(ws.U)
    _near!(U1, b1, ws; threaded=false)
    _near!(U2, b1, ws; threaded=true, path=:blas)
    _near!(U3, b1, ws; threaded=true, path=:threads)
    @test U1 == U2
    @test maximum(abs, U3 - U1) <= 1e-14 * maximum(abs, U1)
    # on the CPU's device, in Float64
    dbc = DeviceBoxCode(b1)
    @test dbc.co && dbc.nq == size(b1.A, 1) < dbc.nv == size(c.u1, 1)
    ud = similar(c.u1)
    @test mrd(volume_potential!(ud, dbc, c.g), c.ug) < 2e-14               # measured 1.5e-15
end

# A density of one variable has Chebyshev coefficients on that axis only, all of which a
# degree n ≥ q - 1 keeps: its tail is then the tensor code's, the last two per axis, and
# so is its tree (with S's shells alone, n ≥ q saw none of them)
@testset "a degree n ≥ q refines on the axes" begin
    slab(x, y, z) = exp(-(x - 0.3)^2 / 0.004)
    q = 6
    lad = _ladder(slab, Float64, P3(0, 0, 0), 1.0, q, -1, (1e-3,), (nothing, q, q + 2))
    t = lad.rungs[1].tree
    @test all(r -> r.tree.cell == t.cell && r.tree.leaf == t.leaf, lad.rungs[2:3]) && nlevels(t) > 3
end

# the tables on the coefficients: every table, the permuted ones included, is A·T·V of
# the table on the values (block diagonal A and V for the Stokeslet's components)
@testset "the tables on the coefficients: $(nameof(typeof(K)))" for (K, D, q, n) in
        ((Laplace3D(), 3, 4, 4), (Stokeslet3D(), 3, 3, 3), (Laplace2D(), 2, 5, 4), (Stokeslet2D(), 2, 4, 3))
    nt = bx_tables(K, D, q)
    A, V = coefficient_maps(Val(D), q, n)
    ct = coefficient_tables(nt, A, V)
    C = nt.ncomp
    AC, VC = kron(Matrix(1.0I, C, C), A), kron(Matrix(1.0I, C, C), V)
    ts = findall(!=(0), nt.class)
    @test maximum(t -> maximum(abs, expand_table(ct, t) - AC * expand_table(nt, t) * VC) / maximum(abs, expand_table(ct, t)), ts) < 1e-14   # measured 9.5e-16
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
