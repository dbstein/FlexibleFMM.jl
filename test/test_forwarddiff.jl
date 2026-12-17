# Differentiability (run E): with a fixed tree the FMM is a generic function of the source
# positions, the densities and the target positions, so duals with one partial give
# directional derivatives. The kernel-independent method's S2M and L2T are the code that
# sees them; the references are direct sums on the same duals. The black box's dual run is
# in test/extended/2d_dual.jl; the square method's, which branches on dual expansions, in
# test_cubeki.jl. Helmholtz with duals on KI and BB reaches no code beyond this run and
# test_fmm_complex.jl's.
using FlexibleFMM: nlevels

rng = Xoshiro(11)

@testset "E: KI nequiv=60, Laplace: dual positions and densities, dual targets" begin
    K = Laplace2D()
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    V = [randn(rng, P2) for _ in 1:N]           # the sources' direction
    w = randn(rng, N)                           # the densities' direction
    tg = uniform_points(rng, 200)
    W = [randn(rng, P2) for _ in 1:200]         # the targets' direction
    idx = round.(Int, range(1, N; length=200))
    f = FMM(KernelIndependent(K; nequiv=60), pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    # sources and densities together: u(t) = Σ K(s_j + εV_j, t)(τ_j + εw_j)
    sd = [SVector(tdual(p[1], v[1]), tdual(p[2], v[2])) for (p, v) in zip(pts, V)]
    τd = tdual.(τ, w)
    st = build_expansions(f, sd, τd)
    @test eltype(st.multipoles) == TDual
    u, uref = evaluate(f, st, tg), direct(K, sd, τd, tg)
    us, usref = evaluate_at_sources(f, st)[idx], direct_self_at(K, sd, τd, idx)
    @test eltype(u) == eltype(us) == TDual
    @test max(mrd(dvals(u), dvals(uref)), mrd(dvals(us), dvals(usref))) < 3e-13       # measured 2.6e-14
    @test max(mrd(dparts(u), dparts(uref)), mrd(dparts(us), dparts(usref))) < 7e-12   # measured 6.5e-13
    # targets: d/dε u(t + εW)
    st0 = build_expansions(f, pts, τ)
    td = [SVector(tdual(t[1], v[1]), tdual(t[2], v[2])) for (t, v) in zip(tg, W)]
    ut, utref = evaluate(f, st0, td), direct(K, pts, τ, td)
    @test eltype(ut) == TDual
    @test max(mrd(dvals(ut), dvals(utref)), mrd(dparts(ut), dparts(utref))) < 1e-12     # measured 7.8e-14
end
