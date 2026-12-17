# Measured: 72 s first run in a fresh session after testutils.jl (96 threads of a Genoa node).
# The black box's Stokeslet with one extension, end to end against direct sums on clustered
# sources: stresslets alone (`stresslets=true`, `_BBStokes{1}`: translations of 3 rows by 4
# columns) and the pressure alone (`pressure=true`, `_BBStokes{2}`: 4 rows by 3 columns), each
# with the densities and outputs it takes, at p = 4 and 6. Run when the black box's operators
# change (src/operators/bbfmm.jl). Main-suite coverage, test_3d.jl: both extensions (R6, square
# translations of 4 components), and the refusals without them (R5).
using FlexibleFMM: nlevels

@testset "the black box's Stokeslet with one extension: $(name), p = $p" for (name, st, pr) in
        (("stresslets alone", true, false), ("the pressure alone", false, true)), p in (4, 6)
    rng = Xoshiro(233)
    KS = Stokeslet3D()
    N = 1500
    pts = mixed_points3(rng, N)
    idx = 1:(N ÷ 200):N
    tg = uniform_points3(rng, 200)
    m = BlackBox{3}(KS; p=p, stresslets=st, pressure=pr)
    @test FlexibleFMM._bb_x(m) == st + 2pr
    @test FlexibleFMM.supports_density(m, Stresslet{3,Float64}) == st && FlexibleFMM.supports_output(m, Pressure()) == pr
    f = FMM(m, pts; ppl=40, bbox=(P3(0, 0, 0), 1.0))
    @test nlevels(f) >= 5
    f3 = [randn(rng, P3) for _ in 1:N]
    τ = st ? [(f3[i], Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Rotlet(randn(rng, P3)), Doublet(randn(rng, P3)))
              for i in 1:N] : [(f3[i], Rotlet(randn(rng, P3)), Doublet(randn(rng, P3))) for i in 1:N]
    s = build_expansions(f, pts, τ)
    e = max(mrd(evaluate_at_sources(f, s)[idx], direct_self_at(KS, pts, τ, idx)), mrd(evaluate(f, s, tg), direct(KS, pts, τ, tg)),
            mrd(evaluate(f, s, tg; output=Gradient()), direct(KS, pts, τ, tg; output=Gradient())))
    if pr
        # the pressure against the velocity gradient (the same units): the rotlets' and doublets' pressure is zero, and
        # without the source column (the pressure alone) it comes from the interpolated kernel's derivatives, accurate
        # against their gradient, not against the forces' pressure (on these clustered points 16 times that at p = 4)
        gs = maximum(opnorm, direct_self_at(KS, pts, τ, idx; output=Gradient()))
        gt = maximum(opnorm, direct(KS, pts, τ, tg; output=Gradient()))
        e = max(e, maximum(abs, evaluate_at_sources(f, s; output=Pressure())[idx] - direct_self_at(KS, pts, τ, idx; output=Pressure())) / gs,
                maximum(abs, evaluate(f, s, tg; output=Pressure()) - direct(KS, pts, τ, tg; output=Pressure())) / gt)
    else
        @test_throws ArgumentError evaluate(f, s, tg; output=Pressure())
    end
    st || @test_throws ArgumentError build_expansions(f, pts, [Stresslet(randn(rng, P3), normalize(randn(rng, P3))) for _ in 1:N])
    @test e < (p == 4 ? 6e-2 : 2e-3)  # measured 6.8e-4, 5.7e-3 (p = 4), 3.4e-5, 1.7e-4 (p = 6), in order
end
