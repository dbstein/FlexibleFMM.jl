# The box code: the tree of a refinement rule, exactness for polynomial densities on
# adaptive trees (ghosts and fine tables included), tolerance-driven accuracy against
# exact solutions for every method, and the generic paths (other densities on the
# same tree, complex and dual numbers, Float32, the leaf interpolant).
using FlexibleFMM: BoxWorkspace, VolumeS2M, default_order, method_for_tolerance, method_tolerance, near_tables,
    TableRules, _moments_inside!, _boxcode, _set_densities!, _far!, _near!, upward_pass!, downward_pass!,
    chebyshev_points, chebyshev_vandermonde_inverse, nlevels, nnodes, has_children, center, width, level_width

# u = Σ a·exp(-|x - c|²/σ²) and f = -Δu; in free space u is the volume potential of f
# (every Gaussian is below 1e-16 at the boundary of the unit square)
const BOX_GAUSSIANS = ((P2(0.40, 0.45), 0.05, 1.0), (P2(0.70, 0.60), 0.002, 1.0))
box_u(x, y) = sum(a * exp(-((x - c[1])^2 + (y - c[2])^2) / σ^2) for (c, σ, a) in BOX_GAUSSIANS)
box_f(x, y) = sum(a * (4 / σ^2 - 4 * ((x - c[1])^2 + (y - c[2])^2) / σ^4) * exp(-((x - c[1])^2 + (y - c[2])^2) / σ^2)
                  for (c, σ, a) in BOX_GAUSSIANS)
const UNIT_BOX = (P2(0, 0), 1.0)
# refinement towards a point down to level `depth`: restriction, ghosts and fine tables all occur
forced_rule(p0, depth) = (l, cells) -> [c for c in eachindex(cells) if l < 3 || (l < depth && maximum(abs.((cells[c] .+ 0.5) .* level_width(1.0, l) .- p0)) < 1.2 * level_width(1.0, l))]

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
    # a uniform tree and a single box
    tu = Tree((l, cells) -> l < 4 ? collect(eachindex(cells)) : Int[], P2(0, 0), 1.0)
    @test nnodes(tu) == 1 + 4 + 16 + 64 && count(tu.ghost) == 0
    t1 = Tree((l, cells) -> Int[], P2(0, 0), 2.0)
    @test nnodes(t1) == 1 && t1.leaf[1]
    @test_throws ArgumentError Tree((l, cells) -> [2, 1], P2(0, 0), 1.0)
    @test_throws ArgumentError Tree((l, cells) -> collect(eachindex(cells)), P2(0, 0), 1.0; max_levels=5)
    @test_throws ArgumentError Tree((l, cells) -> Int[], P2(0, 0), 0.0)
    # a point tree is unchanged by the keyword it does not pass
    pts = uniform_points(MersenneTwister(1), 500)
    @test !all(Tree(pts; ppl=3).has_source)
end

@testset "tolerance to order and method" begin
    @test default_order.((1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12, 1e-13)) == (4, 4, 6, 8, 12, 16, 16)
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

@testset "a polynomial density on an adaptive tree is integrated exactly: $(nameof(typeof(m))), order $q" for (q, m, rtol) in
        ((8, KernelIndependent(Laplace2D(); nequiv=64), 2e-14), (12, KernelIndependent(Laplace2D(); nequiv=64), 2e-14),
         (8, SquareKernelIndependent(Laplace2D(); p=16), 2e-14), (8, BlackBox(Laplace2D(); p=14), 2e-13))
    # One polynomial of degree < q on the whole box: every leaf and every ghost represents
    # it exactly, so the answer does not depend on the tree, and the reference is the root
    # box integrated directly at the target, with neither tree nor translations.
    K = Laplace2D()
    tree = Tree(forced_rule(P2(0.3141, 0.6535), 8), P2(0, 0), 1.0)
    f(x, y) = (0.3 - 0.2 * (2x - 1) + 0.5 * (2x - 1)^3 - 0.4 * (2x - 1)^(q - 1)) * (1 + 0.7 * (2y - 1)^(q - 1)) +
              (2x - 1)^(q - 1) * (2y - 1)^2
    leaves = findall(tree.leaf)
    xh = chebyshev_points(q)
    dens = Matrix{Float64}(undef, q^2, length(leaves))
    for (c, i) in enumerate(leaves), b in 1:q, a in 1:q
        x = center(tree, i) + width(tree, tree.level[i]) / 2 * P2(xh[a], xh[b])
        dens[a + (b - 1) * q, c] = f(x[1], x[2])
    end
    bc = _boxcode(m, tree, q, dens, 1e-12, 1.0, 0)
    @test bc.leaves == leaves
    u = volume_potential(bc)
    X = box_nodes(bc)
    r = TableRules(q)
    C = r.VI * [f(0.5 + 0.5 * xh[a], 0.5 + 0.5 * xh[b]) for a in 1:q, b in 1:q] * transpose(r.VI)
    M = zeros(q, q)
    err = 0.0; umax = 0.0
    for c in 1:max(1, length(leaves) ÷ 40):length(leaves), j in 1:5:q^2
        _moments_inside!(M, K, log_scaling(K), X[j, c], P2(0.5, 0.5), 1.0, r, zeros(q), zeros(q))
        ref = dot(M, C)
        err = max(err, abs(u[j, c] - ref)); umax = max(umax, abs(ref))
    end
    @test err < rtol * umax
    # the density of every ghost is that polynomial too
    ws = BoxWorkspace(bc)
    _set_densities!(ws, bc, bc.density)
    g = findfirst(tree.ghost)
    xg = [center(tree, g) + width(tree, tree.level[g]) / 2 * z for z in bc.xhat]
    @test ws.F[:, g] ≈ [f(z[1], z[2]) for z in xg] rtol = 1e-12
end

@testset "a tolerance in, that accuracy out: $(nameof(M))" for M in (KernelIndependent, SquareKernelIndependent, BlackBox)
    K = Laplace2D()
    ghat = maximum(abs, sum(near_tables(K, Val(2), 4)[1][5]; dims=2))
    mass = 2 * 8π / exp(1)                               # ∫|f| of the two Gaussians
    for tol in (1e-3, 1e-6, 1e-9)
        bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=tol, method=M, min_level=6)
        @test bc.order == default_order(tol) && bc.tol == tol && bc.unresolved == 0
        @test bc.fmm.method isa M
        # the scale is the same number whatever the order: ĝ·∫|f|
        @test bc.scale ≈ ghat * mass rtol = 0.15
        X = box_nodes(bc)
        u = volume_potential(bc)
        @test size(u) == size(X) == (bc.order^2, length(bc.leaves))
        @test bc.density == [box_f(x[1], x[2]) for x in X]
        @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < tol * bc.scale
    end
end

@testset "the refinement" begin
    K = Laplace2D()
    bc = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, min_level=6)
    tree = bc.fmm.tree
    # refined at both Gaussians, and deeper at the narrow one, which is nevertheless
    # resolved less finely relative to its own width (its weight in u is the same)
    lev(p) = tree.level[locate(tree, p)]
    @test lev(P2(0.7, 0.6)) > lev(P2(0.4, 0.45)) > lev(P2(0.05, 0.95)) == 6
    wn = width(tree, lev(P2(0.7, 0.6))) / 0.002
    wb = width(tree, lev(P2(0.4, 0.45))) / 0.05
    @test wn > wb
    # f evaluated on threads gives the same tree and the same samples
    bt = BoxCode(K, box_f; bbox=UNIT_BOX, tol=1e-6, min_level=6, threaded=true)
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
end

# allocations of the stages the box code adds to the passes, measured inside a function
function boxcode_stage_allocations(bc, ws, u, fv)
    v = VolumeS2M(bc, ws)
    pM = zeros(eltype(ws.F), size(bc.S2M[end], 1), length(bc.fmm.tree.level_range[end]))
    L = nlevels(bc.fmm)
    return (@allocated(_set_densities!(ws, bc, fv)), @allocated(v(pM, ws.state, bc.fmm, L)),
            @allocated(_far!(u, bc, ws)), @allocated(_near!(u, bc, ws)))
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
