# Measured: 35 s in a fresh session after testutils.jl (first run, 4 threads, a loaded machine).
# Dual positions and Float32 through the 3D cube method (R3′): Laplace with dual sources
# against the dual direct sum, the slender-body pattern (stokeslets and doublets at dual
# positions, self evaluation), and Laplace in Float32. The code is dimension-generic:
# the main suite runs Dual positions through the kernel-independent methods in 2D
# (test_forwarddiff.jl, test_cubeki.jl) and through the Stokes harmonics in 3D
# (test_harmonics_stokes.jl, R12), Float32 through the kernel-independent method in 2D
# (test_float32.jl, run G; the square method's in test/extended/2d_square.jl) and
# through the spherical harmonics in 3D (test_harmonics.jl, R9).
let
    rng = Xoshiro(339)
    K3 = Laplace3D(); KS3 = Stokeslet3D()
    box = (P3(0, 0, 0), 1.0)
    vals(u) = [ForwardDiff.value.(x) for x in u]
    parts(u) = [ForwardDiff.partials.(x, 1) for x in u]
    @testset "dual positions through the 3D cube" begin
        N = 2000
        pts = helix_points(rng, N)
        sd = [tdual.(p, randn(rng, P3)) for p in pts]
        targets = uniform_points3(rng, 400)
        τ = randn(rng, N)
        f = FMM(CubeKernelIndependent{3}(K3; p=8, d=0.1), pts; ppl=30, bbox=box)
        st = build_expansions(f, sd, τ)
        u = evaluate(f, st, targets)
        uref = direct(K3, sd, τ, targets)
        @test mrd(vals(u), vals(uref)) < 1e-6
        @test mrd(parts(u), parts(uref)) < 1e-5
        # the slender-body pattern: stokeslets and doublets at dual positions, self evaluation
        τs = [(randn(rng, P3), Doublet(0.01 * randn(rng, P3))) for _ in 1:N]
        fS = FMM(CubeKernelIndependent{3}(KS3; p=8, d=0.1), pts; ppl=30, bbox=box)
        stS = build_expansions(fS, sd, τs)
        idx = 1:10:N
        us = evaluate_at_sources(fS, stS)[idx]
        usref = direct_self_at(KS3, sd, τs, idx)
        @test mrd(vals(us), vals(usref)) < 1e-5
        @test mrd(parts(us), parts(usref)) < 1e-4
    end
    @testset "Float32 through the 3D cube" begin
        Kf = Laplace3D(Float32)
        N = 3000
        pts = [SVector{3,Float32}(p) for p in uniform_points3(rng, N)]
        τ = randn(rng, Float32, N)
        targets = [SVector{3,Float32}(p) for p in uniform_points3(rng, 500)]
        f = FMM(CubeKernelIndependent{3}(Kf; p=6, d=0.1), pts; ppl=30, bbox=(SVector{3,Float32}(0, 0, 0), 1f0))
        st = build_expansions(f, pts, τ)
        @test eltype(st.multipoles) == Float32
        u = evaluate(f, st, targets)
        @test eltype(u) == Float32
        @test mrd(u, direct(Kf, pts, τ, targets)) < 1e-3
    end
end
