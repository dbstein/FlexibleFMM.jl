# Measured 24 s in a fresh session after testutils, 7 s a second time (4 threads, load ~50-130). Main-suite cover: runs A and B, test_fmm_laplace.jl.
# The 2D Laplace FMM over expansion orders and point distributions. Main-suite coverage:
# runs A (KI nequiv=60) and B (black box p=14) in test_fmm_laplace.jl, one high-order run per
# method at a tight tolerance on the deepest distribution (`mixed_points`); the trees of
# every distribution are checked without a kernel in test_tree.jl and test_coverage.jl;
# the convergence of the operators in the order in test_operators_kifmm.jl and
# test_operators_bbfmm.jl. The black box's orders here (6, 10, 16) are types of their own.
using FlexibleFMM: nlevels

rng = Xoshiro(61)

function sweep_error(m, pts, τ, tg, idx)
    K = m.kernel
    f = FMM(m, pts; ppl=20, bbox=(P2(0, 0), 1.0))
    st = build_expansions(f, pts, τ)
    return nlevels(f), max(mrd(evaluate(f, st, tg), direct(K, pts, τ, tg)),
                           mrd(evaluate_at_sources(f, st)[idx], direct_self_at(K, pts, τ, idx)))
end

@testset "accuracy improves with the expansion order" begin
    N = 3000
    pts = uniform_points(rng, N)
    τ = randn(rng, N)
    tg = uniform_points(rng, 300)
    idx = round.(Int, range(1, N; length=300))
    e = [sweep_error(KernelIndependent(Laplace2D(); nequiv=n), pts, τ, tg, idx)[2] for n in (24, 48, 96)]
    @test e[1] > 30e[2] > 30e[3]
    @test e[3] < 7e-14                                # measured 6.8e-15
    e = [sweep_error(BlackBox(Laplace2D(); p=p), pts, τ, tg, idx)[2] for p in (6, 10, 16)]
    @test e[1] > 10e[2] > 10e[3]
    @test e[3] < 5e-12                                # measured 4.2e-13
end

@testset "Laplace, $name" for (name, gen) in pairs(DISTRIBUTIONS)
    N = 3000
    pts = gen(rng, N)
    τ = randn(rng, N)
    tg = uniform_points(rng, 300)
    idx = round.(Int, range(1, N; length=300))
    # measured: KI at most 4.5e-13 (line), the black box 5.5e-11 (line)
    for (m, tol) in ((KernelIndependent(Laplace2D(); nequiv=60), 5e-12), (BlackBox(Laplace2D(); p=14), 6e-10))
        L, e = sweep_error(m, pts, τ, tg, idx)
        @test L >= 3
        @test e < tol
    end
end
