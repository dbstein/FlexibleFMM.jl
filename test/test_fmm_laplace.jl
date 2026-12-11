# End-to-end: FMM against direct O(N²) sums with real kernels, for both methods
# (the black-box method runs through the driver with no driver changes).
using FlexibleFMM: nlevels, nnodes

rng = MersenneTwister(6)

function fmm_vs_direct(m, pts, τ, targets; ppl=40, bbox=nothing)
    K = m.kernel
    f = FMM(m, pts; ppl=ppl, bbox=bbox)
    st = build_expansions(f, pts, τ)
    us = evaluate_at_sources(f, st)
    ut = evaluate(f, st, targets)
    es = max_relative_diff(us, direct_self(K, pts, τ))
    et = max_relative_diff(ut, direct(K, pts, τ, targets))
    return f, es, et
end

methods_for(K) = (("KI nequiv=60", KernelIndependent(K; nequiv=60), 1e-7),
                  ("BB p=14", BlackBox(K; p=14), 1e-7))

@testset "Laplace, $name, $mname" for (name, gen) in pairs(DISTRIBUTIONS),
                                      (mname, m, tol) in methods_for(Laplace2D())
    N = 6000
    pts = gen(rng, N)
    τ = randn(rng, N)
    targets = uniform_points(rng, 3000)
    f, es, et = fmm_vs_direct(m, pts, τ, targets; bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 3
    @test es < tol
    @test et < tol
end

@testset "non-symmetric kernel end to end, $mname" for (mname, m, tol) in methods_for(LaplaceDipoleTest(0.8))
    N = 5000
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    targets = uniform_points(rng, 2000)
    f, es, et = fmm_vs_direct(m, pts, τ, targets; bbox=(P2(0, 0), 1.0), ppl=20)
    @test es < tol && et < tol
end

@testset "accuracy improves with the expansion order" begin
    N = 4000
    pts = uniform_points(rng, N)
    τ = randn(rng, N)
    targets = uniform_points(rng, 1000)
    e = [fmm_vs_direct(KernelIndependent(Laplace2D(); nequiv=n), pts, τ, targets; bbox=(P2(0, 0), 1.0))[3]
         for n in (24, 48, 96)]
    @test e[1] > 30e[2] > 30e[3]
    @test e[3] < 1e-11
    e = [fmm_vs_direct(BlackBox(Laplace2D(); p=p), pts, τ, targets; bbox=(P2(0, 0), 1.0))[3]
         for p in (6, 10, 16)]
    @test e[1] > 10e[2] > 10e[3]
    @test e[3] < 1e-9
end

@testset "tiny trees: one and two levels, $mname" for (mname, m, tol) in methods_for(Laplace2D())
    K = Laplace2D()
    pts = uniform_points(rng, 30)
    τ = randn(rng, 30)
    f = FMM(m, pts; ppl=50, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) == 1
    st = build_expansions(f, pts, τ)
    @test evaluate_at_sources(f, st) ≈ direct_self(K, pts, τ)
    targets = [P2(0.3, 0.3), P2(0.9, 0.1)]
    @test evaluate(f, st, targets) ≈ direct(K, pts, τ, targets)
    f2 = FMM(m, pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f2) >= 2
    st2 = build_expansions(f2, pts, τ)
    @test evaluate_at_sources(f2, st2) ≈ direct_self(K, pts, τ)
end

@testset "user boxes, random widths, matrix input" begin
    K = Laplace2D()
    N = 3000
    pts = circle_points(rng, N; center=P2(0, 0), radius=1.0)
    τ = randn(rng, N)
    targets = [3 * P2(rand(rng) - 0.5, rand(rng) - 0.5) for _ in 1:1000]
    for W in (3.1, 4.0, 5.7, 9.3)
        f, es, et = fmm_vs_direct(KernelIndependent(K; nequiv=60), pts, τ, targets;
                                  bbox=(P2(-W / 2, -W / 2), W), ppl=30)
        @test es < 1e-7 && et < 1e-7
    end
    M = reduce(hcat, pts)
    m = KernelIndependent(K; nequiv=60)
    f = FMM(m, M; ppl=30, bbox=(P2(-2, -2), 4.0))
    st = build_expansions(f, M, τ)
    @test max_relative_diff(evaluate(f, st, reduce(hcat, targets)), direct(K, pts, τ, targets)) < 1e-7
end

@testset "state reuse and errors" begin
    K = Laplace2D()
    m = KernelIndependent(K; nequiv=40)
    pts = uniform_points(rng, 2000)
    f = FMM(m, pts; ppl=30, bbox=(P2(0, 0), 1.0))
    τ1 = randn(rng, 2000); τ2 = randn(rng, 2000)
    st = build_expansions(f, pts, τ1)
    u1 = evaluate_at_sources(f, st)
    build_expansions!(st, f, pts, τ2)
    u2 = evaluate_at_sources(f, st)
    @test max_relative_diff(u2, direct_self(K, pts, τ2)) < 1e-7
    @test !(u1 ≈ u2)
    @test_throws DimensionMismatch build_expansions(f, pts, randn(rng, 10))
    @test_throws ArgumentError evaluate(f, st, [P2(2.0, 2.0)])
    st1 = build_expansions(f, pts, τ1)
    st12 = build_expansions(f, pts, τ1 .+ 2τ2)
    @test evaluate_at_sources(f, st12) ≈ evaluate_at_sources(f, st1) .+ 2u2
    @test occursin("FMM", string(f))
end

@testset "locals of the real leaves only" begin
    rngl = MersenneTwister(91)
    pts = mixed_points(rngl, 6000)
    τ = randn(rngl, 6000)
    f = FMM(KernelIndependent(Laplace2D(); nequiv=40), pts; ppl=30, bbox=(P2(0, 0), 1.0))
    st = build_expansions(f, pts, τ)
    t = f.tree
    @test all(l -> all(i -> t.leaf[i], f.leaf_nodes[l]), 1:length(f.leaf_nodes))
    @test sum(length, f.leaf_nodes) == count(t.leaf)
    nonleaf = [i for i in 1:length(t.leaf) if !t.leaf[i]]
    @test !isempty(nonleaf) && all(i -> all(iszero, view(st.locals, :, i)), nonleaf)
    @test any(i -> !all(iszero, view(st.locals, :, i)), f.leaf_nodes[end])
    targets = [rand(rngl, P2) for _ in 1:500]
    @test mrd(evaluate(f, st, targets), direct(Laplace2D(), pts, τ, targets)) < 1e-9
    @test mrd(evaluate_at_sources(f, st), direct_self(Laplace2D(), pts, τ)) < 1e-9
end

@testset "empty_leaves=false: no translations to the leaves without points, $mname" for (mname, m, pts, targets, o) in (
        ("KI 2D", KernelIndependent(Laplace2D(); nequiv=40), mixed_points(MersenneTwister(92), 6000),
         uniform_points(MersenneTwister(93), 3000), P2(0, 0)),
        ("cube 3D", CubeKernelIndependent{3}(Laplace3D(); p=6), mixed_points3(MersenneTwister(92), 6000),
         uniform_points3(MersenneTwister(93), 3000), P3(0, 0, 0)))
    rngl = MersenneTwister(94)
    N = length(pts)
    τ = randn(rngl, N)
    f = FMM(m, pts; ppl=30, bbox=(o, 1.0))
    t = f.tree
    haspts(i) = !isempty(t.points[i])
    st = build_expansions(f, pts, τ)
    sk = build_expansions(f, pts, τ; empty_leaves=false)
    # the lists: the tree's pairs whose target has points, in both views and in the same order
    lists, leaves, nopts = FlexibleFMM._point_lists(sk, f)
    byoffset(il) = [(il.tgt[q], il.src[q], fi) for fi in 1:length(il.offset_ptr)-1 for q in FlexibleFMM.pair_range(il, fi)]
    bytarget(il) = [(il.torder[q], il.tsrc[k], il.tfar[k]) for q in eachindex(il.torder) for k in il.tptr[q]:il.tptr[q+1]-1]
    @test all(byoffset(pl) == filter(p -> haspts(p[1]), byoffset(il)) for (il, pl) in zip(t.ilists, lists))
    @test all(bytarget(pl) == filter(p -> haspts(p[1]), bytarget(il)) for (il, pl) in zip(t.ilists, lists))
    @test sum(length(pl.tgt) for pl in lists) < sum(length(il.tgt) for il in t.ilists)
    @test leaves == [filter(haspts, ls) for ls in f.leaf_nodes]
    @test !isempty(nopts) && all(i -> t.leaf[i] && !haspts(i) && t.level[i] >= 3, nopts)
    # at the points: as with every leaf translated; the locals of the leaves without points NaN
    @test evaluate_at_sources(f, sk) ≈ evaluate_at_sources(f, st) rtol = 1e-13
    @test all(i -> all(isnan, view(sk.locals, :, i)), nopts)
    lp = reduce(vcat, leaves)
    @test sk.locals[:, lp] ≈ st.locals[:, lp] rtol = 1e-13
    # elsewhere: NaN in the leaves without points, the rest as with every leaf translated
    e = [locate(t, x) in nopts for x in targets]
    ut, uk = evaluate(f, st, targets), evaluate(f, sk, targets)
    @test any(e) && all(isnan, uk[e]) && !any(isnan, uk[.!e])
    @test uk[.!e] ≈ ut[.!e] rtol = 1e-13
    # dual densities through the skipped translations
    w = randn(rngl, N)
    ud = evaluate_at_sources(f, build_expansions(f, pts, ForwardDiff.Dual{:e}.(τ, w); empty_leaves=false))
    @test ForwardDiff.value.(ud) ≈ evaluate_at_sources(f, st) rtol = 1e-12
    @test ForwardDiff.partials.(ud, 1) ≈ evaluate_at_sources(f, build_expansions(f, pts, w)) rtol = 1e-12
    # the state again with the default: every leaf translated
    build_expansions!(sk, f, pts, τ)
    @test !any(isnan, sk.locals) && evaluate(f, sk, targets) == ut
end

@testset "empty_leaves=false with a target-only group" begin
    rngl = MersenneTwister(95)
    pts, tg = mixed_points3(rngl, 4000), uniform_points3(rngl, 2000)
    τ = randn(rngl, 4000)
    f = FMM(CubeKernelIndependent{3}(Laplace3D(); p=6), (pts, tg); ppl=30, bbox=(P3(0, 0, 0), 1.0))
    st = build_expansions(f, (pts, tg), (τ, nothing))
    sk = build_expansions(f, (pts, tg), (τ, nothing); empty_leaves=false)
    # a leaf with targets of the second group alone has points: it is translated
    @test any(i -> !isempty(f.tree.gpoints[2][i]) && isempty(f.tree.gpoints[1][i]), reduce(vcat, f.leaf_nodes))
    @test all(g -> evaluate_at_sources(f, sk, g) ≈ evaluate_at_sources(f, st, g), 1:2)
end
