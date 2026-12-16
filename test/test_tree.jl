using FlexibleFMM: Tree, nlevels, nnodes, npoints, center, width, has_children, children,
    locate, locate!, bucket_by_node, square_bbox, child_slot, child_offsets,
    colleague_offsets, self_colleague_slot, is_far_offset, m2l_table_index, npairs, pair_range


rng = MersenneTwister(3)

@testset "invariants on $name" for (name, gen) in pairs(DISTRIBUTIONS)
    for (N, ppl) in ((300, 4), (2000, 20))
        pts = gen(rng, N)
        tree = Tree(pts; ppl=ppl)
        check_tree_invariants(tree, pts)
    end
end

@testset "ghosts actually occur" begin
    pts = mixed_points(rng, 2000)
    tree = Tree(pts; ppl=8)
    @test count(tree.ghost) > 0
    @test count(tree.xlist) > 0
    @test nlevels(tree) >= 5
end

@testset "edge cases" begin
    # N ≤ ppl: a single node
    pts = uniform_points(rng, 10)
    tree = Tree(pts; ppl=10)
    @test nlevels(tree) == 1 && nnodes(tree) == 1
    @test tree.leaf[1] && !has_children(tree, 1)
    @test all(tree.point_node .== 1)
    @test all(locate(tree, p) == 1 for p in pts)
    check_tree_invariants(tree, pts)
    # exactly two levels: four quadrant clusters of ppl points each
    ppl = 6
    pts = vec([P2(0.25 + 0.5a, 0.25 + 0.5b) + 0.01 * P2(randn(rng), randn(rng))
               for a in 0:1, b in 0:1, _ in 1:ppl])
    tree = Tree(pts; ppl=ppl, bbox=(P2(0, 0), 1.0))
    @test nlevels(tree) == 2 && nnodes(tree) == 5
    @test count(tree.ghost) == 0
    check_tree_invariants(tree, pts)
    # one quadrant: sparse levels, xlist at level 2
    pts = one_quadrant_points(rng, 500)
    tree = Tree(pts; ppl=5, bbox=(P2(0, 0), 1.0))
    check_tree_invariants(tree, pts)
    # the three empty quadrants are refined by level restriction (they are two or more
    # levels shallower than the populated one), so ghosts appear deeper, not on level 2
    @test length(tree.level_range[2]) == 4
    @test count(tree.has_source[tree.level_range[2]]) == 1
    @test all(has_children(tree, i) for i in tree.level_range[2])
    @test count(tree.ghost) > 0
    # coincident points refine forever: max_levels guard
    @test_throws ArgumentError Tree(duplicate_points(20); ppl=5, max_levels=10)
    @test_throws ArgumentError Tree(P2[]; ppl=5)
    @test_throws ArgumentError Tree(pts; ppl=0)
    # points outside an explicit box
    @test_throws ArgumentError Tree(pts; ppl=5, bbox=(P2(0.5, 0.5), 1.0))
    # matrix input
    M = reduce(hcat, pts)
    tm = Tree(M; ppl=5, bbox=(P2(0, 0), 1.0))
    @test tm.perm == tree.perm && tm.cell == tree.cell
end

@testset "square_bbox and box edges" begin
    pts = [P2(0.1, 0.2), P2(0.9, 0.3), P2(0.5, 0.25)]
    origin, W0 = square_bbox(pts)
    @test W0 == 0.8
    @test origin ≈ P2(0.1, 0.25 - 0.4)
    @test square_bbox([P2(0.3, 0.3)]) == (P2(-0.2, -0.2), 1.0)
    for pts in (uniform_points(rng, 50), circle_points(rng, 50), [P2(1e-3, 7.0), P2(1e-3, 7.5)])
        o, w = square_bbox(pts)
        @test all(all(o .<= x .<= o .+ w) for x in pts)
        @test w <= maximum(reduce((a, b) -> max.(a, b), pts) - reduce((a, b) -> min.(a, b), pts)) * (1 + 1e-14)
    end
    # points exactly on all four edges and corners are accepted and located
    pts = vcat(uniform_points(rng, 200), [P2(0, 0), P2(1, 0), P2(0, 1), P2(1, 1), P2(0.5, 0), P2(1, 0.5), P2(0, 0.37)])
    tree = Tree(pts; ppl=5, bbox=(P2(0, 0), 1.0))
    check_tree_invariants(tree, pts)
    @test_throws ArgumentError locate(tree, P2(1.0 + 1e-12, 0.5))
    @test_throws ArgumentError locate(tree, P2(0.5, -1e-12))
    # a point on an internal box edge goes to the lower child, consistently with the builder:
    # its leaf's box is open below and closed above (lo < q ≤ hi; the edges are exact here,
    # in binary fractions of the unit box), and an identical point given to the builder
    # lands in the same leaf
    edge = [P2(0.5, 0.5), P2(0.5, 0.3), P2(0.25, 0.75), P2(0.375, 0.5)]
    pe = vcat(uniform_points(rng, 300), edge)
    t = Tree(pe; ppl=4, bbox=(P2(0, 0), 1.0))
    check_tree_invariants(t, pe)
    ip = invperm(t.perm)
    leaves = [locate(t, q) for q in edge]
    @test leaves == [t.point_node[ip[300 + k]] for k in eachindex(edge)]
    lo(i) = t.origin + SVector{2,Float64}(t.cell[i]) * width(t, t.level[i])
    @test all(all(lo(i) .< q .<= lo(i) .+ width(t, t.level[i])) for (i, q) in zip(leaves, edge))
    @test minimum(t.level[leaves]) >= 4         # the rule applied at three splits or more
end

@testset "locate! and bucketing" begin
    pts = uniform_points(rng, 1000)
    tree = Tree(pts; ppl=10, bbox=(P2(0, 0), 1.0))
    targets = uniform_points(rng, 500)
    nodes = locate(tree, targets)
    @test nodes == [locate(tree, x) for x in targets]
    @test all(tree.leaf[nodes])
    order, ptr = bucket_by_node(nodes, nnodes(tree))
    @test sort(order) == 1:500
    @test all(all(nodes[order[q]] == i for q in ptr[i]:ptr[i+1]-1) for i in 1:nnodes(tree))
    @test ptr[end] == 501
    locate(tree, targets[1])
    @test @allocated(locate(tree, targets[1])) == 0
end

@testset "determinism" begin
    pts = mixed_points(rng, 3000)
    t1 = Tree(pts; ppl=7)
    t2 = Tree(pts; ppl=7)
    @test t1.perm == t2.perm && t1.cell == t2.cell && t1.colleagues == t2.colleagues
    @test string(t1) == string(t2)
    @test occursin("ghosts", string(t1))
end

@testset "review: bounding boxes of bad points" begin
    @test_throws ArgumentError square_bbox([SVector(NaN, 0.0)])
    @test_throws ArgumentError square_bbox([SVector(Inf, 0.0), SVector(0.0, 0.0)])
    @test_throws ArgumentError square_bbox([SVector(1e308, 0.0), SVector(-1e308, 0.0)])
    o, W = square_bbox([SVector(1e308, 0.0), SVector(1.1e308, 0.0)])   # the midpoint does not overflow
    @test isfinite(W) && all(isfinite, o)
end

@testset "the builder's threaded phases give the serial result" begin
    # the chunk-parallel counting sort of the large nodes is forced onto small ranges
    # and the tree compared field by field with the serial sort's (and the lists).
    # With one thread both builds take the serial sort (builder.jl, `_sort_range!`), so
    # this checks something only when run with several threads, as the clean run does.
    # The forced threshold makes the size irrelevant: the root's 4000 points go in
    # 4·nthreads chunks.
    using FlexibleFMM: _PARALLEL_SORT_MIN
    same(a, b) = all(getfield(a, f) == getfield(b, f) for f in fieldnames(typeof(a)) if f !== :ilists)   # the lists: below, field by field
    for (pts, ppl) in ((mixed_points(MersenneTwister(21), 4000), 8), (mixed_points3(MersenneTwister(22), 4000), 8))
        box = (zero(eltype(pts)), 1.0)
        ref = Tree(pts; ppl=ppl, bbox=box)
        _PARALLEL_SORT_MIN[] = 0
        try
            t = Tree(pts; ppl=ppl, bbox=box)
            @test same(t, ref) && all(same(a, b) for (a, b) in zip(t.ilists, ref.ilists))
            @test Tree(pts; ppl=ppl, bbox=box).perm == ref.perm
        finally
            _PARALLEL_SORT_MIN[] = 100_000
        end
    end
end
