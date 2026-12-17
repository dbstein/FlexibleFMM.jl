# End to end with a complex kernel, Helmholtz at k = 10 on the unit box: the kernel-
# independent method (run C: charges and (charge, dipole) tuples, potential and gradient,
# at the sources with the complex self term masked) and the black box (run D: its complex
# compression, operators built per level). k·W = 10 is the low-frequency regime the
# methods are built for: expansions live on levels ≥ 3 (widths ≤ W/4), below the first
# check-map resonance at k·w ≈ 3.40 (kifmm.jl). The wavenumber scan is in
# test/extended/2d_helmholtz_scan.jl. Not repeated here, since no method code branches on
# them: Yukawa end to end (its KI pipeline is test_rings.jl's, checked against an
# analytic solution; its BB operators take Laplace's path, test_operators_bbfmm.jl) and complex
# densities with a real kernel on KI and BB (generic products; the square method, which
# branches on them, keeps them in test_cubeki.jl).
using FlexibleFMM: nlevels, operator_eltype

rng = Xoshiro(9)

@testset "C: KI nequiv=60, Helmholtz k=10, charges and (charge, dipole) tuples" begin
    K = Helmholtz2D(10.0)
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    tup = [(τ[i], Dipole(randn(rng, P2))) for i in 1:N]
    tg = uniform_points(rng, 200)
    idx = spread_idx(N)
    m = KernelIndependent(K; nequiv=60)
    f = FMM(m, pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    st = build_expansions(f, pts, τ)
    stt = build_expansions(f, pts, tup)
    @test eltype(st.multipoles) == operator_eltype(m) == ComplexF64
    ep = max(mrd(evaluate(f, st, tg), direct(K, pts, τ, tg)),
             mrd(evaluate_at_sources(f, st)[idx], direct_self_at(K, pts, τ, idx)),
             mrd(evaluate(f, stt, tg), direct(K, pts, tup, tg)),
             mrd(evaluate_at_sources(f, stt)[idx], direct_self_at(K, pts, tup, idx)))
    @test ep < 1e-11                                  # measured 7.5e-13
    G = Gradient()
    eg = max(mrd(evaluate(f, st, tg; output=G), direct(K, pts, τ, tg; output=G)),
             mrd(evaluate_at_sources(f, stt; output=G)[idx], direct_self_at(K, pts, tup, idx; output=G)))
    @test eg < 1.5e-11                                # measured 1.3e-12
end

@testset "D: black box p=14, Helmholtz k=10, charges" begin
    K = Helmholtz2D(10.0)
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    tg = uniform_points(rng, 200)
    idx = spread_idx(N)
    m = BlackBox(K; p=14)
    f = FMM(m, pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    st = build_expansions(f, pts, τ)
    @test eltype(st.multipoles) == operator_eltype(m) == ComplexF64
    e = max(mrd(evaluate(f, st, tg), direct(K, pts, τ, tg)),
            mrd(evaluate_at_sources(f, st)[idx], direct_self_at(K, pts, τ, idx)))
    @test e < 1e-10                                   # measured 1.1e-11
end
