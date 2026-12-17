# Measured 20 s in a fresh session after testutils, 2 s a second time (4 threads, load ~40-130). Main-suite cover: runs I and L and the spectral-versus-dense checks, test_cubeki.jl.
# The square method beyond runs I and L: Helmholtz with dual positions (run J: complex dual
# expansions, `_cassemble(Complex{Dual})`), the non-symmetric kernel end to end (run K), a
# homogeneous kernel's rescaled tables and Float32 (run M), and the worst-case translation
# error over p and the margin d against the circle method. Main-suite coverage: runs I and L
# in test_cubeki.jl (the spectral M2L with real and complex transforms, one and two parts,
# one and two components); the parts round trip of `Complex{Dual}` and the spectral M2L of
# Helmholtz and of the non-symmetric kernel against the dense matrix, also in test_cubeki.jl;
# the homogeneous kernels' rescaling with KI in test_homogeneous.jl.
using FlexibleFMM: SquareKernelIndependent, level_operators, far_offsets, partial_local_length, apply!, l2t, nlevels

rng = Xoshiro(65)

# the harmonic x-dipole kernel of test_homogeneous.jl (homogeneous of degree -1), as defined there
struct HomogeneousDipole2D <: FlexibleFMM.AbstractKernel end
@inline function (::HomogeneousDipole2D)(s::SVector{2}, t::SVector{2})
    d = t - s
    return d[1] / (2π * sum(abs2, d))
end
FlexibleFMM.homogeneity(::HomogeneousDipole2D) = -1

@testset "J: square p=10, Helmholtz k=5, dual positions" begin
    K = Helmholtz2D(5.0)
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    tg = uniform_points(rng, 200)
    f = FMM(SquareKernelIndependent(K; p=10, d=0.1), pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    sd = [SVector(tdual(p[1], v[1]), tdual(p[2], v[2])) for (p, v) in zip(pts, [randn(rng, P2) for _ in 1:N])]
    st = build_expansions(f, sd, τ)
    @test eltype(st.multipoles) == Complex{TDual}
    u, uref = evaluate(f, st, tg), direct(K, sd, τ, tg)
    cpart(z) = ForwardDiff.partials(real(z), 1) + im * ForwardDiff.partials(imag(z), 1)
    cval(z) = ForwardDiff.value(real(z)) + im * ForwardDiff.value(imag(z))
    @test mrd(cval.(u), cval.(uref)) < 2e-9           # measured 2.1e-10
    @test mrd(cpart.(u), cpart.(uref)) < 1e-7         # measured 1.0e-8
end

@testset "K: square p=10, the non-symmetric kernel" begin
    K = LaplaceDipoleTest(0.8)
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    tg = uniform_points(rng, 200)
    idx = round.(Int, range(1, N; length=200))
    f = FMM(SquareKernelIndependent(K; p=10, d=0.1), pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    st = build_expansions(f, pts, τ)
    @test max(mrd(evaluate(f, st, tg), direct(K, pts, τ, tg)), mrd(evaluate_at_sources(f, st)[idx], direct_self_at(K, pts, τ, idx))) < 4e-8   # measured 3.9e-9
end

@testset "M: shared operators for a homogeneous kernel, Float32, determinism" begin
    m = SquareKernelIndependent(HomogeneousDipole2D(); p=8, d=0.1)
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    tg = uniform_points(rng, 200)
    f = FMM(m, pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test all(f.ops[l].M2L[3].tr[1] === f.ops[1].M2L[3].tr[1] for l in 2:nlevels(f))
    st = build_expansions(f, pts, τ)
    @test mrd(evaluate(f, st, tg), direct(HomogeneousDipole2D(), pts, τ, tg)) < 3e-7   # measured 3.4e-8
    @test evaluate(f, st, tg) == evaluate(f, build_expansions(f, pts, τ), tg)
    mf = SquareKernelIndependent(Laplace2D(Float32); p=8, d=0.1)
    ptsf = SVector{2,Float32}.(pts)
    ff = FMM(mf, ptsf; ppl=10, bbox=(SVector{2,Float32}(0, 0), 1f0))
    stf = build_expansions(ff, ptsf, Float32.(τ))
    uf = evaluate(ff, stf, SVector{2,Float32}.(tg))
    @test eltype(uf) == Float32
    @test mrd(uf, direct(Laplace2D(), SVector{2,Float64}.(ptsf), Float64.(Float32.(τ)), SVector{2,Float64}.(SVector{2,Float32}.(tg)))) < 1e-5   # measured 1.1e-6
end

@testset "accuracy against the margin and against circles" begin
    # worst case: a unit charge at the near corner of the source box at offset (2, 0),
    # targets on the facing edge of the target box
    K = Laplace2D()
    w = 1.0
    off = SVector(2, 0)
    cs = SVector{2,Float64}(off) * w
    xs = [cs + P2(-0.5w, 0.5w)]; τ = [1.0]
    ts = [P2(0.5w, 0.5w), P2(0.5w, 0.0), P2(0.5w, -0.5w), P2(0.25w, 0.5w)]
    uex = direct(K, xs, τ, ts)
    function worst(m)
        ops = level_operators(m, w)
        f = findfirst(==(off), far_offsets(Val(2)))
        M = multipole_of(m, ops, xs, τ, cs)
        pL = zeros(partial_local_length(m)); apply!(pL, ops.M2L[f], M)
        L = local_of(m, ops, pL)
        return maximum(abs.([l2t(m, ops, L, t) for t in ts] .- uex)) / maximum(abs.(uex))
    end
    rows = String[]
    nbad = 0
    for p in (6, 8, 10, 12)
        N = 4p - 4
        eg = [worst(SquareKernelIndependent(K; p=p, d=d)) for d in (0.05, 0.1, 0.2)]
        ec = worst(KernelIndependent(K; nequiv=N))
        push!(rows, "p = $p ($N points): square d=0.05 $(round(eg[1], sigdigits=2)), d=0.1 $(round(eg[2], sigdigits=2)), d=0.2 $(round(eg[3], sigdigits=2)); circles $(round(ec, sigdigits=2))")
        nbad += !(eg[2] < 10 * ec + 1e-13)     # the square is not much worse than the circle at equal point count
    end
    @info "Laplace worst-case translation error, square surfaces (pc = 2p) vs circles\n" * join(rows, "\n")
    @test nbad == 0
end
