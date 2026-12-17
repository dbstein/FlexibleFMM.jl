# Kernel-independent operators in isolation. The worst-case translation error is
# about (r1/r2)^N = 0.547^N with N points per circle (1e-8 at N = 32, 2e-12 at
# N = 48, rounding floor ~1e-14 near N = 64); the checks below run at N = 60, near the
# floor, with tolerances at about 10 times the errors measured there.
using FlexibleFMM: KernelIndependent, level_operators, pinv_rtol, FactoredPinv, apply!,
    conditioning, OperatorCache, fit_box!, get_operators!, has_base_width

rng = MersenneTwister(5)

# real, non-symmetric and complex operators; kifmm.jl has no branch on Yukawa. Measured
# here 1.0e-12, 3.2e-11, 1.9e-13 (up to 1.2e-12, 4.4e-11, 5.5e-13 over three other seeds).
@testset "M2L on all 40 offsets: $(name)" for (name, K, tol) in (
        ("Laplace", Laplace2D(), 1e-11),
        ("Laplace dipole test (non-symmetric)", LaplaceDipoleTest(0.7), 4e-10),
        ("Helmholtz", Helmholtz2D(4.0), 5e-12))
    check_m2l_all_offsets(rng, KernelIndependent(K; nequiv=60), 0.37, tol)
end

# geometric down to the rounding floor: measured 3.0e-4, 5.0e-8, 2.2e-14, 8.2e-15 (over
# four other seeds, ratios of 2300 to 23000 from 16 to 32, of 2.7e5 or more from 32 to 64,
# and at most 9.4e-15 at 100)
@testset "convergence in nequiv" begin
    e = [maximum(m2l_errors(rng, KernelIndependent(Laplace2D(); nequiv=n), 0.5)) for n in (16, 32, 64, 100)]
    @test e[1] > 1e3 * e[2] > 1e8 * e[3]
    @test e[4] < 1e-13
end

# rounding: measured (M2M, L2L) 7.0e-16, 1.6e-15; 7.8e-15, 3.7e-15; 1.5e-15, 3.5e-15 (up
# to 3.1e-14, 6.9e-15, 4.8e-15 over three other seeds)
@testset "M2M and L2L: $(name)" for (name, K, tol) in (("Laplace", Laplace2D(), 3e-13),
        ("non-symmetric", LaplaceDipoleTest(0.4), 8e-14), ("Helmholtz", Helmholtz2D(3.0), 5e-14))
    m = KernelIndependent(K; nequiv=60)
    check_m2m(rng, m, 0.61, tol)
    check_l2l(rng, m, 0.61, tol)
end

@testset "pseudo-inverse and conditioning" begin
    A = randn(rng, 8, 8)
    P = pinv_rtol(A, 1e-14)
    @test FlexibleFMM.rank(P) == 8 && norm(Matrix(P) * A - I) < 1e-10
    x = randn(rng, 8, 3)
    @test apply!(similar(x), P, x, similar(x)) ≈ A \ x
    @test apply!(zeros(8), P, x[:, 1], zeros(8)) ≈ A \ x[:, 1]
    B = randn(rng, ComplexF64, 6, 6)
    P = pinv_rtol(B, 1e-14)
    @test norm(Matrix(P) * B - I) < 1e-10
    C = A[:, 1:3] * A[1:3, :]
    P = pinv_rtol(C, 1e-10)
    @test FlexibleFMM.rank(P) == 3
    @test norm(C * Matrix(P) * C - C) < 1e-10
    # Laplace scale degeneracy: the monopole check potential vanishes at r2 = 1
    m = KernelIndependent(Laplace2D(); nequiv=50)
    wdeg = 2 / (4 - sqrt(2))
    @test conditioning(level_operators(m, wdeg))[1] < 1e-10
    for w in (0.5, 0.6, 1.0, 1.3)
        c = conditioning(level_operators(m, w))
        @test c[1] > 1e-8 && c[2] > 1e-8
        @test c[3] == 0 && c[4] == 0
    end
end

@testset "allocation-free bodies" begin
    for K in (Laplace2D(), Helmholtz2D(2.0))
        check_allocation_free(rng, KernelIndependent(K; nequiv=40), 0.3)
    end
end

@testset "operator cache and box fitting" begin
    m = KernelIndependent(Laplace2D(); nequiv=20)
    c = OperatorCache(m)
    @test !has_base_width(c)
    pts = uniform_points(rng, 50)
    o, W, e = fit_box!(c, pts, (P2(0, 0), 1.0))
    @test (o, W, e) == (P2(0, 0), 1.0, 0) && c.W0 == 1.0
    o2, W2, e2 = fit_box!(c, 0.9 .* pts, (P2(0, 0), 0.9))
    @test W2 == 1.0 && e2 == 0 && all(o2 .<= 0)
    o3, W3, e3 = fit_box!(c, pts, (P2(-0.2, -0.2), 1.6))
    @test W3 == 2.0 && e3 == 1 && all(o3 .<= -0.2) && all(o3 .+ W3 .>= 1.4)
    o4, W4, e4 = fit_box!(c, 0.1 .* pts, (P2(0, 0), 0.25))
    @test W4 == 0.25 && e4 == -2
    @test_throws ArgumentError fit_box!(c, pts, (P2(0.5, 0.5), 1.0))
    nbad = 0
    for _ in 1:20
        q = circle_points(rng, 30; center=P2(5rand(rng), 5rand(rng)), radius=0.3 + rand(rng))
        o5, W5, e5 = fit_box!(c, q, nothing)
        nbad += !(all(all(o5 .<= x .<= o5 .+ W5) for x in q) && W5 == ldexp(c.W0, e5))
    end
    @test nbad == 0
    @test length(c) == 0
    a = get_operators!(c, 0); b = get_operators!(c, 0)
    @test a === b && length(c) == 1
    @test get_operators!(c, -3).width == 0.125
end
