# Single precision: kernels with Float32 constants keep their precision (and so do duals
# over Float32), and the kernel-independent method end to end in Float32 (run G): Float32
# tree, operators and expansions, and the pseudo-inverse truncation at the Float32
# default. References are Float64 direct sums. The black box, Helmholtz, Yukawa, duals
# over Float32 and the FastMath policy in Float32 end to end are in
# test/extended/2d_float32.jl: no method code branches on Float32 with those (the
# FastMath bodies are checked in test_kernels.jl).
using FlexibleFMM: floattype, kernel_eltype, nlevels, conditioning, operator_eltype

const P2f = SVector{2,Float32}
rng = Xoshiro(13)
to64(x::SVector{2,Float32}) = SVector{2,Float64}(x)

@testset "precision is preserved by the kernels" begin
    s = P2f(0.1, 0.2); t = P2f(0.7, -0.3)
    @test Laplace2D(Float32)(s, t) isa Float32
    @test Helmholtz2D(3f0)(s, t) isa ComplexF32
    @test Yukawa2D(2f0)(s, t) isa Float32
    @test LaplaceDipoleTest(0.5f0)(s, t) isa Float32
    @test floattype(Laplace2D(Float32)) == Float32 && floattype(Helmholtz2D(3f0)) == Float32
    @test kernel_eltype(Laplace2D(Float32), P2f, P2f) == Float32
    # against Float64 at points 1e-3 to 1.4 apart (values below 2 in modulus): the Bessel kernels in Float32
    worst = 0.0
    for _ in 1:100
        a, b = rand(rng, P2f), rand(rng, P2f)
        norm(a - b) > 1f-3 || continue
        for (Kf, K) in ((Laplace2D(Float32), Laplace2D()), (Helmholtz2D(3f0), Helmholtz2D(3.0)), (Yukawa2D(2f0), Yukawa2D(2.0)))
            worst = max(worst, abs(Kf(a, b) - K(to64(a), to64(b))))
        end
    end
    @test worst < 6e-7                                # measured 6.0e-8
    # duals keep the precision too
    sd = SVector(tdual(0.1f0, 1f0), tdual(0.2f0, 1f0))
    Df = eltype(sd)
    @test all(K -> K(sd, t) isa Df, (Laplace2D(Float32), Yukawa2D(2f0), LaplaceDipoleTest(0.5f0)))
    @test Helmholtz2D(3f0)(sd, t) isa Complex{Df}
    # dipoles and gradients
    K = Laplace2D(Float32)
    df = Dipole(P2f(0.3, -0.5))
    @test source_field(K, s, t, df) isa Float32
    @test target_field(K, s, t, 1f0, Gradient()) isa P2f
    @test target_field(K, s, t, df, Gradient()) isa P2f
end

@testset "G: KI nequiv=40 in Float32, Laplace" begin
    K = Laplace2D(Float32)
    N = 1500
    pts = P2f.(mixed_points(rng, N))
    τ = randn(rng, Float32, N)
    tg = P2f.(uniform_points(rng, 200))
    idx = round.(Int, range(1, N; length=200))
    m = KernelIndependent(K; nequiv=40)
    f = FMM(m, pts; ppl=10, bbox=(P2f(0, 0), 1f0))
    @test f.tree.W0 isa Float32 && f.tree.origin isa P2f
    @test nlevels(f) >= 8
    @test eltype(f.ops[3].M2M) == operator_eltype(m) == Float32
    @test conditioning(f.ops[3])[3] > 0        # in single precision the default truncation drops modes
    st = build_expansions(f, pts, τ)
    @test eltype(st.multipoles) == Float32
    us = evaluate_at_sources(f, st)
    ut = evaluate(f, st, tg)
    @test eltype(us) == eltype(ut) == Float32
    p64, τ64 = to64.(pts), Float64.(τ)
    e = max(mrd(us[idx], direct_self_at(Laplace2D(), p64, τ64, idx)), mrd(ut, direct(Laplace2D(), p64, τ64, to64.(tg))))
    @test e < 1e-5                                    # measured 8.6e-7
end
