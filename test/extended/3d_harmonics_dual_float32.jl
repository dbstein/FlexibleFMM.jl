# Measured: 16 s in a fresh session after testutils.jl (first run, 4 threads, a loaded machine).
# The harmonic methods' other element types: the Stokes harmonics in Float32 (R11) and
# the Yukawa harmonics with dual positions (R15, whose radial weights take `_yk_value`
# through a dual). The main suite runs Float32 through the spherical harmonics
# (test_harmonics.jl, R9), dual positions through the Stokes harmonics
# (test_harmonics_stokes.jl, R12), and a dual target through the Yukawa harmonics' local
# expansion (test_harmonics_yukawa.jl, R14).
let
    rng = Xoshiro(88)
    vals(u) = [ForwardDiff.value.(x) for x in u]
    parts(u) = [ForwardDiff.partials.(x, 1) for x in u]
    @testset "Stokes harmonics in Float32" begin
        KS = Stokeslet3D()
        N = 3000
        pts = helix_points(rng, N); fs = [randn(rng, P3) for _ in 1:N]
        ptsf = [SVector{3,Float32}(x) for x in pts]; τf = [SVector{3,Float32}(x) for x in fs]
        ff = FMM(StokesHarmonics(Stokeslet3D(Float32); p=16), ptsf; ppl=40, bbox=(SVector{3,Float32}(0, 0, 0), 1f0))
        stf = build_expansions(ff, ptsf, τf)
        uf = evaluate_at_sources(ff, stf)
        @test eltype(uf) == SVector{3,Float32}
        idx = 1:10:N
        @test mrd(uf[idx], direct_self_at(KS, pts, fs, idx)) < 1e-3
    end
    @testset "Yukawa harmonics with dual positions" begin
        K = Yukawa3D(3.0)
        N = 2000
        pts = helix_points(rng, N)
        sd = [tdual.(p, randn(rng, P3)) for p in pts]
        τ = [(randn(rng), Dipole(randn(rng, P3))) for _ in 1:N]
        targets = uniform_points3(rng, 300)
        f = FMM(SphericalHarmonics(K; p=16), pts; ppl=30, bbox=(P3(0, 0, 0), 1.0))
        st = build_expansions(f, sd, τ)
        u = evaluate(f, st, targets)
        uref = direct(K, sd, τ, targets)
        @test mrd(vals(u), vals(uref)) < 1e-4
        @test mrd(parts(u), parts(uref)) < 1e-3
    end
end
