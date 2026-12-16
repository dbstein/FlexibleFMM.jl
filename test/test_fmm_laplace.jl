# End to end with the 2D Laplace kernel: the FMM against direct sums for the
# kernel-independent method on circles (run A) and the black box (run B), with charges
# and (charge, dipole) tuples, potentials and gradients; then trees of one and two levels,
# user boxes and matrix input, state reuse, and `empty_leaves=false` with groups. Each run
# is small but deep (`mixed_points`: a circle, a tight cluster and a sparse background),
# with its tolerance about 10× the error it measures. The trees of the other distributions
# are checked without a kernel in test_tree.jl and test_coverage.jl; the order and
# distribution sweeps are in test/extended/2d_order_sweep.jl.
using FlexibleFMM: nlevels, evaluate_target, s2m!, l2t, center, expansion_length, pair_range, _point_lists

rng = Xoshiro(6)
# one black box for the file, its operators built once (every tree here has the unit root box)
bb_laplace = BlackBox(Laplace2D(); p=14)
bb_laplace_cache = OperatorCache(bb_laplace)

# bytes allocated by the hot bodies, on a state whose group g has (charge, dipole) tuples:
# the evaluation at a target, the S2M of a leaf and the local's gradient
function check_noalloc(f, st, g)
    x = P2(0.37, 0.61)
    i = locate(f.tree, x)
    na = 0
    for out in (Potential(), Gradient())
        evaluate_target(f, st, x, i, 0, out)
        na += @allocated evaluate_target(f, st, x, i, 0, out)
    end
    node = first(i for i in f.s2m_nodes[end] if !isempty(f.tree.gpoints[g][i]))
    r = f.tree.gpoints[g][node]
    col = zeros(eltype(st.multipoles), expansion_length(f.method))
    xs = view(st.sources[g], r); ts = view(st.τ[g], r); c = center(f.tree, node)
    s2m!(col, f.method, f.ops[end], xs, ts, c)
    na += @allocated s2m!(col, f.method, f.ops[end], xs, ts, c)
    l2t(f.method, f.ops[end], col, P2(0.01, 0.02), Gradient())
    na += @allocated l2t(f.method, f.ops[end], col, P2(0.01, 0.02), Gradient())
    return na
end

@testset "A: KI nequiv=60, charges and (charge, dipole) tuples, potential and gradient" begin
    # the kernel-independent method's real path: four targets at once (evaluate.jl), the
    # per-offset M2L, the locals of the real leaves only
    K = Laplace2D()
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    tup = [(τ[i], Dipole(randn(rng, P2))) for i in 1:N]
    tg = uniform_points(rng, 200)
    idx = spread_idx(N)
    f = FMM(KernelIndependent(K; nequiv=60), pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    st = build_expansions(f, pts, τ)
    stt = build_expansions(f, pts, tup)
    # charges: at the rounding floor, so that a small error in a translation shows
    @test max(mrd(evaluate(f, st, tg), direct(K, pts, τ, tg)),
              mrd(evaluate_at_sources(f, st)[idx], direct_self_at(K, pts, τ, idx))) < 1e-13    # measured 7.3e-15
    @test max(mrd(evaluate(f, stt, tg), direct(K, pts, tup, tg)),
              mrd(evaluate_at_sources(f, stt)[idx], direct_self_at(K, pts, tup, idx))) < 1e-11  # measured 8.0e-13
    G = Gradient()
    eg = max(mrd(evaluate(f, st, tg; output=G), direct(K, pts, τ, tg; output=G)),
             mrd(evaluate_at_sources(f, st; output=G)[idx], direct_self_at(K, pts, τ, idx; output=G)),
             mrd(evaluate(f, stt, tg; output=G), direct(K, pts, tup, tg; output=G)),
             mrd(evaluate_at_sources(f, stt; output=G)[idx], direct_self_at(K, pts, tup, idx; output=G)))
    @test eg < 4e-12                                  # measured 3.5e-13
    # the downward pass writes the locals of the real leaves alone
    t = f.tree
    @test all(l -> all(i -> t.leaf[i], f.leaf_nodes[l]), eachindex(f.leaf_nodes)) && sum(length, f.leaf_nodes) == count(t.leaf)
    nonleaf = findall(!, t.leaf)
    @test !isempty(nonleaf) && all(i -> iszero(view(st.locals, :, i)), nonleaf)
    @test any(i -> !iszero(view(st.locals, :, i)), f.leaf_nodes[end])
    @test check_noalloc(f, stt, 1) == 0
end

# the direct sum at the points `idx` of group g from every group with densities, the
# point's own term excluded
function groups_direct_at(K, groups, dens, g, idx; output=Potential())
    return sum(h -> h == g ? direct_self_at(K, groups[h], dens[h], idx; output=output) :
                              direct(K, groups[h], dens[h], groups[g][idx]; output=output),
               filter(h -> dens[h] !== nothing, eachindex(groups)))
end

@testset "B: black box p=14, three groups (charges, (charge, dipole) tuples, targets alone)" begin
    # the black box's moments of dipoles and tuples (`_row_add`), its gradient with one
    # component, its compressed translations by class lists; the groups: a point's own
    # term is excluded in its own group only, and a group without densities adds nothing
    K = Laplace2D()
    pts = mixed_points(rng, 1500)
    groups = (pts[1:2:end], pts[2:2:end], uniform_points(rng, 300))
    n1, n2 = length(groups[1]), length(groups[2])
    dens = (randn(rng, n1), [(randn(rng), Dipole(randn(rng, P2))) for _ in 1:n2], nothing)
    tg = uniform_points(rng, 200)
    f = FMM(bb_laplace, groups; ppl=10, bbox=(P2(0, 0), 1.0), cache=bb_laplace_cache)
    @test nlevels(f) >= 8
    st = build_expansions(f, groups, dens)
    G = Gradient()
    ep = max(mrd(evaluate(f, st, tg), sum(h -> direct(K, groups[h], dens[h], tg), 1:2)),
             maximum(g -> mrd(evaluate_at_sources(f, st, g)[spread_idx(length(groups[g]))],
                              groups_direct_at(K, groups, dens, g, spread_idx(length(groups[g])))), 1:3))
    @test ep < 2e-9                                   # measured 2.1e-10
    eg = max(mrd(evaluate(f, st, tg; output=G), sum(h -> direct(K, groups[h], dens[h], tg; output=G), 1:2)),
             maximum(g -> mrd(evaluate_at_sources(f, st, g; output=G)[spread_idx(length(groups[g]))],
                              groups_direct_at(K, groups, dens, g, spread_idx(length(groups[g])); output=G)), 1:3))
    @test eg < 3e-9                                   # measured 2.8e-10
    @test check_noalloc(f, st, 2) == 0
end

@testset "tiny trees: one and two levels" begin
    # no far field below three levels: the FMM is the direct sum to rounding
    K = Laplace2D()
    pts = uniform_points(rng, 30)
    τ = randn(rng, 30)
    tup = [(τ[i], Dipole(randn(rng, P2))) for i in 1:30]
    targets = [P2(0.3, 0.3), P2(0.9, 0.1)]
    mk = KernelIndependent(K; nequiv=60)
    worst = 0.0
    for (m, d, cache) in ((mk, τ, OperatorCache(mk)), (bb_laplace, tup, bb_laplace_cache)), (ppl, L) in ((50, 1), (10, 2))
        f = FMM(m, pts; ppl=ppl, bbox=(P2(0, 0), 1.0), cache=cache)
        @test nlevels(f) == L
        st = build_expansions(f, pts, d)
        worst = max(worst, mrd(evaluate_at_sources(f, st), direct_self(K, pts, d)), mrd(evaluate(f, st, targets), direct(K, pts, d, targets)))
    end
    @test worst < 1e-14                               # measured 4.2e-16: rounding
end

@testset "user boxes, random widths, matrix input" begin
    # root widths other than 1; W = 3.1 puts level 3 at 0.775, next to the KI Laplace
    # degeneracy w = 2/(4-√2) (kifmm.jl), which the truncated pseudo-inverse absorbs
    K = Laplace2D()
    N = 800
    pts = circle_points(rng, N; center=P2(0, 0), radius=1.0)
    τ = randn(rng, N)
    targets = [3 * P2(rand(rng) - 0.5, rand(rng) - 0.5) for _ in 1:200]
    m = KernelIndependent(K; nequiv=60)
    uref = direct(K, pts, τ, targets)
    usref = direct_self(K, pts, τ)
    worst = 0.0
    for W in (3.1, 4.0, 5.7, 9.3)
        f = FMM(m, pts; ppl=30, bbox=(P2(-W / 2, -W / 2), W))
        st = build_expansions(f, pts, τ)
        worst = max(worst, mrd(evaluate(f, st, targets), uref), mrd(evaluate_at_sources(f, st), usref))
    end
    @test worst < 5e-12                               # measured 4.4e-13
    M = reduce(hcat, pts)
    f = FMM(m, M; ppl=30, bbox=(P2(-2, -2), 4.0))
    st = build_expansions(f, M, τ)
    @test mrd(evaluate(f, st, reduce(hcat, targets)), uref) < 5e-12   # measured 4.4e-13
end

@testset "state reuse and errors" begin
    K = Laplace2D()
    m = KernelIndependent(K; nequiv=40)
    N = 1000
    pts = uniform_points(rng, N)
    f = FMM(m, pts; ppl=30, bbox=(P2(0, 0), 1.0))
    τ1 = randn(rng, N); τ2 = randn(rng, N)
    st = build_expansions(f, pts, τ1)
    u1 = evaluate_at_sources(f, st)
    build_expansions!(st, f, pts, τ2)
    u2 = evaluate_at_sources(f, st)
    @test u2 == evaluate_at_sources(f, build_expansions(f, pts, τ2))
    @test !(u1 ≈ u2)
    @test_throws DimensionMismatch build_expansions(f, pts, randn(rng, 10))
    @test_throws ArgumentError evaluate(f, st, [P2(2.0, 2.0)])
    st12 = build_expansions(f, pts, τ1 .+ 2τ2)
    @test mrd(evaluate_at_sources(f, st12), u1 .+ 2u2) < 2e-14   # measured 1.9e-15
    @test occursin("FMM", string(f))
end

@testset "empty_leaves=false: no translations to the leaves without points (black box, three groups)" begin
    # B's method and density types: the class lists of the restricted interaction lists
    # (`_class_lists`), and a point of any group, also of the group without densities,
    # makes its leaf one with points (`_point_lists`)
    K = Laplace2D()
    pts = mixed_points(rng, 1500)
    groups = (pts[1:2:end], pts[2:2:end], uniform_points(rng, 300))
    n1, n2 = length(groups[1]), length(groups[2])
    dens = (randn(rng, n1), [(randn(rng), Dipole(randn(rng, P2))) for _ in 1:n2], nothing)
    targets = uniform_points(rng, 2000)
    f = FMM(bb_laplace, groups; ppl=10, bbox=(P2(0, 0), 1.0), cache=bb_laplace_cache)
    t = f.tree
    haspts(i) = !isempty(t.points[i])
    st = build_expansions(f, groups, dens)
    sk = build_expansions(f, groups, dens; empty_leaves=false)
    # the lists: the tree's pairs whose target has points, in both views and in the same order
    lists, leaves, nopts = _point_lists(sk, f)
    byoffset(il) = [(il.tgt[q], il.src[q], fi) for fi in 1:length(il.offset_ptr)-1 for q in pair_range(il, fi)]
    bytarget(il) = [(il.torder[q], il.tsrc[k], il.tfar[k]) for q in eachindex(il.torder) for k in il.tptr[q]:il.tptr[q+1]-1]
    @test all(byoffset(pl) == filter(p -> haspts(p[1]), byoffset(il)) for (il, pl) in zip(t.ilists, lists))
    @test all(bytarget(pl) == filter(p -> haspts(p[1]), bytarget(il)) for (il, pl) in zip(t.ilists, lists))
    @test sum(length(pl.tgt) for pl in lists) < sum(length(il.tgt) for il in t.ilists)
    @test leaves == [filter(haspts, ls) for ls in f.leaf_nodes]
    @test !isempty(nopts) && all(i -> t.leaf[i] && !haspts(i) && t.level[i] >= 3, nopts)
    # a leaf whose only points are of the group without densities is translated
    @test any(i -> !isempty(t.gpoints[3][i]) && isempty(t.gpoints[1][i]) && isempty(t.gpoints[2][i]), reduce(vcat, leaves))
    # at the points of every group: as with every leaf translated
    @test all(g -> isapprox(evaluate_at_sources(f, sk, g), evaluate_at_sources(f, st, g); rtol = 1e-13), 1:3)
    @test all(i -> all(isnan, view(sk.locals, :, i)), nopts)
    # the locals of the leaves with points: equal here (Apple Silicon OpenBLAS); with a BLAS
    # whose rounding depends on a column's place in a product, ~1e-16, since the black box's
    # locals are its Chebyshev coefficients (the KI method's equivalent densities amplify a
    # 1e-16 change of their check data to 7e-10: the old KI version of this check failed so)
    lp = reduce(vcat, leaves)
    @test sk.locals[:, lp] ≈ st.locals[:, lp] rtol = 1e-13
    # elsewhere: NaN in the leaves without points, the rest as with every leaf translated
    e = [locate(t, x) in nopts for x in targets]
    ut, uk = evaluate(f, st, targets), evaluate(f, sk, targets)
    @test any(e) && all(isnan, uk[e]) && !any(isnan, uk[.!e])
    @test uk[.!e] ≈ ut[.!e] rtol = 1e-13
    # the state again with the default: every leaf translated, as in a new state (the
    # class lists once came from a cache that ignored the list they were built from)
    build_expansions!(sk, f, groups, dens)
    @test !any(isnan, sk.locals) && evaluate(f, sk, targets) == ut
end
