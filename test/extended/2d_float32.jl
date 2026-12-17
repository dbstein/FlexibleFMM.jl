# Measured 48 s in a fresh session after testutils, 23 s a second time (4 threads, load ~100). Main-suite cover: run G, test_float32.jl.
# Single precision beyond run G: the black box in Float32 with dipoles and gradients (run
# H), the KI method with Float32 dipoles and gradients, Helmholtz and Yukawa in Float32,
# duals over Float32 (what a Metal GPU would run), and the FastMath policy end to end in
# Float32 (the 3D cube method, whose operators are built from the fast kernel, and the
# Stokes harmonics). Main-suite coverage: run G (test_float32.jl, KI Laplace in Float32:
# Float32 trees, operators, expansions and the pseudo-inverse truncation); the Float32
# kernels and the FastMath bodies in test_float32.jl and test_kernels.jl; the 3D Float32
# runs in the 3D files.
using FlexibleFMM: nlevels, operator_eltype

const P2f = SVector{2,Float32}
rng = Xoshiro(63)
to64(x::SVector{2,Float32}) = SVector{2,Float64}(x)
to64(K::Laplace2D) = Laplace2D()
to64(K::Helmholtz2D) = Helmholtz2D(Float64(K.k))
to64(K::Yukawa2D) = Yukawa2D(Float64(K.k))

# Uniform points (six levels): the black box's dipole moments carry the factor 2/w, and in
# Float32 its error with dipoles grew with the depth (3.6e-5 at six levels, 9e-4 at twelve,
# on `mixed_points`; 2e-6 at both in Float64), the charges' did not. Tolerances (potential,
# gradient) at about 10× the measured (2.2e-5, 2.3e-7), (1.8e-6, 2.7e-7), 7.9e-7, 1.5e-6.
@testset "Float32 FMM, $(name)" for (name, m, dens, tol) in (
        ("H: Laplace BB8, dipoles", BlackBox(Laplace2D(Float32); p=8), :dipole, (2e-4, 3e-6)),
        ("Laplace KI40, dipoles", KernelIndependent(Laplace2D(Float32); nequiv=40), :dipole, (2e-5, 3e-6)),
        ("Helmholtz KI40", KernelIndependent(Helmholtz2D(5f0); nequiv=40), :charge, (8e-6, nothing)),
        ("Yukawa BB8", BlackBox(Yukawa2D(3f0); p=8), :charge, (1.5e-5, nothing)))
    N = 1500
    pts = P2f.(uniform_points(rng, N))
    τ = dens === :charge ? randn(rng, Float32, N) : [Dipole(randn(rng, P2f)) for _ in 1:N]
    tg = P2f.(uniform_points(rng, 200))
    idx = round.(Int, range(1, N; length=200))
    f = FMM(m, pts; ppl=10, bbox=(P2f(0, 0), 1f0))
    @test f.tree.W0 isa Float32 && nlevels(f) >= 5
    @test real(eltype(f.ops[3].M2M)) == Float32 && eltype(f.ops[3].M2M) == operator_eltype(m)
    st = build_expansions(f, pts, τ)
    @test real(eltype(st.multipoles)) == Float32
    K64 = to64(m.kernel)
    p64 = to64.(pts)
    τ64 = dens === :charge ? Float64.(τ) : [Dipole(SVector{2,Float64}(d.d)) for d in τ]
    us, ut = evaluate_at_sources(f, st), evaluate(f, st, tg)
    @test real(eltype(us)) == real(eltype(ut)) == Float32
    e = max(mrd(us[idx], direct_self_at(K64, p64, τ64, idx)), mrd(ut, direct(K64, p64, τ64, to64.(tg))))
    @test e < tol[1]
    if dens === :dipole
        ug = evaluate(f, st, tg; output=Gradient())
        @test eltype(ug) == P2f
        @test mrd(ug, direct(K64, p64, τ64, to64.(tg); output=Gradient())) < tol[2]
    end
end

@testset "Dual{Float32} positions through the KI FMM" begin
    N = 1500
    pts = P2f.(uniform_points(rng, N))
    V = [randn(rng, P2f) for _ in 1:N]
    τ = randn(rng, Float32, N)
    tg = P2f.(uniform_points(rng, 200))
    f = FMM(KernelIndependent(Laplace2D(Float32); nequiv=40), pts; ppl=10, bbox=(P2f(0, 0), 1f0))
    sd = [SVector(tdual(p[1], v[1]), tdual(p[2], v[2])) for (p, v) in zip(pts, V)]
    st = build_expansions(f, sd, τ)
    @test eltype(st.multipoles) == eltype(eltype(sd))
    u = evaluate(f, st, tg)
    @test eltype(u) == eltype(eltype(sd))
    sd64 = [SVector(tdual(Float64(p[1]), Float64(v[1])), tdual(Float64(p[2]), Float64(v[2]))) for (p, v) in zip(pts, V)]
    uref = direct(Laplace2D(), sd64, Float64.(τ), to64.(tg))
    @test mrd(ForwardDiff.value.(u), ForwardDiff.value.(uref)) < 1.5e-5            # measured 1.3e-6
    @test mrd(ForwardDiff.partials.(u, 1), ForwardDiff.partials.(uref, 1)) < 2e-6  # measured 1.7e-7
end

@testset "the FastMath policy end to end, Float32, 3D" begin
    N = 5000
    pts = SVector{3,Float32}.(sphere_points(rng, N))
    τ = [randn(rng, SVector{3,Float32}) for _ in 1:N]
    box = (zero(SVector{3,Float32}), 1f0)
    u = map((Stokeslet3D(Float32), fastmath(Stokeslet3D(Float32)))) do K
        f = FMM(StokesHarmonics(K; p=8), pts; ppl=50, bbox=box)
        evaluate_at_sources(f, build_expansions(f, pts, τ))
    end
    @test mrd(u[1], u[2]) < 6e-7                    # measured 6.1e-8 and 2.9e-8: the relaxed near field and S2M/L2T
    τs = randn(rng, Float32, N)                     # the cube method builds its operators with the fast kernel too
    fc = FMM(CubeKernelIndependent{3}(fastmath(Laplace3D(Float32)); p=6), pts; ppl=50, bbox=box)
    uc = evaluate_at_sources(fc, build_expansions(fc, pts, τs))
    idx = round.(Int, range(1, N; length=300))
    @test mrd(uc[idx], direct_self_at(Laplace3D(Float32), pts, τs, idx)) < 8e-6   # measured 7.6e-7 and 6.1e-7
end
