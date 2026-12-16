# Measured: 76 s first run in a fresh session after testutils.jl, 7.2 s second (12 threads).
# The device passes beyond the main suite's smoke set; run when device code changes:
# a kernel without rotational covariance (one dense operator per far offset, the square method and
# circles), the black box's exact translations by class (Laplace 3D, charges and dipoles) and its
# compressed ones in 3D, the black box in 2D (complex densities, compressions per level), the cube
# method for the Stokeslet (three components by class, low rank per tolerance) and for Yukawa 3D
# (operators and ranks per level; the `Zc` bug, broken), and circles and squares in 2D (the log
# law of the levels' translations, the classes of 26 and 25 points).
# Main-suite coverage, test_device_passes.jl: the class path with the classes' signed permutations
# (the cube, Laplace); the black box's device kernels, three components and its compressed
# translations (Stokes 3D); complex expansions (complex densities on the cube). In 2D, the log law's
# merged levels on circles run in test_device_boxcode.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_device_passes.jl"))   # passes_against_host, BOX3
using FlexibleFMM: nlevels, covariant, BBCompressedM2L, BlockM2L
rng = Xoshiro(145)
const BOX2 = (P2(0, 0), 1.0)
stokes_tuples(rng, n) = [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3))) for _ in 1:n]

# The known failure of the old test_device_passes.jl:179 ("review: covariance, per-level ranks, complex densities"):
# it compared the device with the host for KernelIndependent(LaplaceDipoleTest(0.8); nequiv=24), where the host
# itself is wrong (5.7e18 relative to the direct sum: the upward pseudo-inverse has condition 1.1e12 and the
# multipoles reach 3e12 for unit densities; KI breaks down for this kernel at 24–26 equivalent points, and for c = 0.4
# at 16–30). Device and host differed by 1.1e-10 there, as the host differs from itself on the points in reverse
# order (7e-11 to 1.5e-10 over four seeds). At nequiv = 32 the host is accurate (5.9e-8), so the comparison means
# something; the host is anchored to the direct sum at 100 sources.
@testset "a kernel without rotational covariance: one operator per offset" begin
    @test covariant(Laplace3D()) && covariant(Stokeslet3D()) && covariant(Yukawa3D(2.0)) && covariant(Laplace2D())
    @test !covariant(LaplaceDipoleTest(0.8)) && !covariant((s, t) -> 1.0)
    K = LaplaceDipoleTest(0.8)
    N = 700
    pts = uniform_points(rng, N)
    τ = randn(rng, N)
    idx = 1:7:N
    for m in (SquareKernelIndependent(K; p=8), KernelIndependent(K; nequiv=32))
        name = m isa KernelIndependent ? "circles" : "squares"
        f = FMM(m, pts; ppl=30, bbox=(P2(0, 0), 1.0))
        st = build_expansions(f, pts, τ)
        uh = evaluate_at_sources(f, st)
        @test mrd(uh[idx], direct_self_at(K, pts, τ, idx)) < 5e-7  # measured 4.5e-8 (squares), 5.1e-8 (circles)
        plan = DevicePlan(f)
        @test length(plan.M2Lc[3]) == 40
        ds = (sources=st.sources[1], τ=st.τ[1])
        device_build_expansions!(plan, ds; sorted=true)
        e_up = max(mrd(vec(plan.multipoles), vec(st.multipoles)), mrd(vec(plan.plocals), vec(st.plocals)))
        @test e_up < 2e-11  # measured 1.4e-12 (squares), 5.9e-14 (circles)
        u = device_matvec!(zeros(N), plan, ds; sorted=true)
        @test mrd(u, uh) < 2e-15  # measured 1.3e-16 (both)
    end
end

# The black box in 2D: Helmholtz2D does not compile on POCL (its Hankel functions call C: `besselj0`, `bessely0`;
# the limitation of Yukawa2D's `besselk`), so the complex expansions come from complex densities on Laplace 2D,
# whose log kernel has no homogeneity: its compressions are per level.
@testset "black box: $(name)" for (name, m, dens) in (
        ("Laplace 3D, compressed", BlackBox{3}(Laplace3D(); p=5), n -> randn(rng, n)),
        ("Laplace 3D, charges and dipoles, exact translations by class", BlackBox{3}(Laplace3D(); p=5, tol=0),
         n -> [(randn(rng), Dipole(randn(rng, P3))) for _ in 1:n]),
        ("Laplace 2D, complex densities, compressions per level", BlackBox(Laplace2D(); p=14), n -> randn(rng, ComplexF64, n)))
    D = FlexibleFMM.dimension(m)
    N = 1500
    pts = D == 3 ? mixed_points3(rng, N) : mixed_points(rng, N)
    τ = dens(N)
    f = FMM(m, pts; ppl=10, bbox=(zero(eltype(pts)), 1.0))
    @test nlevels(f) >= 5
    st = build_expansions(f, pts, τ)
    plan = DevicePlan(f; eltype=eltype(st.multipoles))
    @test FlexibleFMM._bb_compressed(m) == (plan.blocks isa BBCompressedM2L)
    FlexibleFMM._bb_compressed(m) || @test length(plan.M2Lc[3]) == length(f.ops[3].extra.reps)
    D == 2 && @test !plan.merged && length(unique(plan.blocks.set[3:end])) > 1
    ds = (sources=st.sources[1], τ=st.τ[1])
    device_build_expansions!(plan, ds; sorted=true)
    e = max(mrd(vec(plan.multipoles), vec(st.multipoles)), mrd(vec(plan.locals), vec(st.locals)))
    uh = evaluate_at_sources(f, st)
    e = max(e, mrd(device_matvec!(similar(uh), plan, ds; sorted=true), uh))
    @test e < 2e-13  # measured 2.4e-15, 7.7e-15, 1.6e-14 (in order)
end

@testset "cube, Stokes 3D: three components, by parent pairs and compressed, low rank" begin
    N = 1200
    pts = mixed_points3(rng, N)
    τ = stokes_tuples(rng, N)
    m = CubeKernelIndependent{3}(Stokeslet3D(); p=5)
    f = FMM(m, pts; ppl=10, bbox=BOX3)
    @test nlevels(f) >= 5
    st = build_expansions(f, pts, τ)
    uh = evaluate_at_sources(f, st)
    ds = (sources=st.sources[1], τ=st.τ[1])
    pc, pb = DevicePlan(f), DevicePlan(f; compress=false)
    @test pc.blocks isa BBCompressedM2L && pb.blocks isa BlockM2L
    rc, rb = passes_against_host(pc, f, st, uh), passes_against_host(pb, f, st, uh)
    @test rc.skipped && rb.skipped
    @test max(rc.e_up, rb.e_up) < 1e-12  # measured 6.3e-14
    @test max(rc.e_loc, rb.e_loc) < 5e-11  # measured 5.0e-12
    @test max(rc.e_u, rb.e_u) < 1e-14  # measured 8.0e-16
    # low-rank class operators with three components, computed once per tolerance in the cache
    pa = DevicePlan(f; tol=1e-6, compress=false)
    n = size(st.multipoles, 1)
    @test maximum(size(B, 1) for B in pa.M2Lb[3]) / n < 0.5  # measured 0.42
    ua = device_matvec!(similar(uh), pa, ds; sorted=true)
    @test mrd(ua, uh) < 1e-5  # measured 9.0e-7
    pa2 = DevicePlan(f; tol=1e-6, compress=false)
    pq = DevicePlan(f; tol=1e-4, compress=false)
    @test pa2.M2Lb[3][1] === pa.M2Lb[3][1] && pq.M2Lb[3][1] !== pa.M2Lb[3][1]
    @test device_matvec!(similar(uh), pa2, ds; sorted=true) == ua
end

@testset "cube, Yukawa 3D: operators and ranks per level" begin
    N = 1500
    pts = mixed_points3(rng, N)
    τ = randn(rng, N)
    f = FMM(CubeKernelIndependent{3}(Yukawa3D(20.0); p=4), pts; ppl=10, bbox=BOX3)
    @test nlevels(f) >= 5
    st = build_expansions(f, pts, τ)
    uh = evaluate_at_sources(f, st)
    ds = (sources=st.sources[1], τ=st.τ[1])
    # compressed per level (each level's own bases: `_gemm_add!` of the expansions), and by class per level
    pc, pb = DevicePlan(f), DevicePlan(f; compress=false)
    @test !pc.merged && !pb.merged && pc.blocks isa BBCompressedM2L && pb.blocks === nothing
    @test length(unique(pc.blocks.set[3:end])) > 1 && pb.M2Lc[4] !== pb.M2Lc[3]
    rc, rb = passes_against_host(pc, f, st, uh), passes_against_host(pb, f, st, uh)
    @test rc.skipped && rb.skipped
    @test max(rc.e_up, rb.e_up) < 2e-13  # measured 1.1e-14
    @test max(rc.e_loc, rb.e_loc) < 1e-11  # measured 8.2e-13
    @test max(rc.e_u, rb.e_u) < 1e-14  # measured 9.9e-16
    # low rank, the ranks of a class differing across the levels. Broken: the workspace of a (class, chunk length)
    # has the most rows of its levels (`Zc`), and `_device_m2l!` multiplies into all of them, so a level of a lower
    # rank throws a DimensionMismatch (a bug of src/device_passes.jl, reported)
    pl = DevicePlan(f; tol=1e-5, compress=false)
    @test length(unique(size(pl.M2Lb[l][1], 1) for l in 3:nlevels(f))) > 1
    @test_broken mrd(device_matvec!(similar(uh), pl, ds; sorted=true), uh) < 1e-4
end

# (Yukawa2D on circles is not run on the device: on POCL its kernel's `besselk` calls C, which the device
# compiler cannot take; docs/notes.)
@testset "2D, Laplace, circles and squares: the log law of the levels' translations, the classes of the circles" begin
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    τc = randn(rng, ComplexF64, N)
    C = log_scaling(Laplace2D())
    # the law, of the operators built per level: M2L(w) = M2L(w₃) + C·log(w/w₃)·𝟙𝟙ᵀ; the default: the operators of
    # level 3 with a column of ones, and one list for all levels; complex densities through the log term
    # (the square method's host translations are spectral: its partial locals agree to their rounding)
    # measured: up 5.2e-13 and 9.0e-11, loc 5.8e-12 and 6.6e-10, u 1.7e-15 and 2.6e-15
    for (name, m, uptol, loctol) in ((:circles, KernelIndependent(Laplace2D(); nequiv=24), 5e-12, 6e-11),
                                     (:squares, SquareKernelIndependent(Laplace2D(); p=8), 1e-9, 7e-9))
        f = FMM(m, pts; ppl=10, bbox=BOX2)
        L = nlevels(f)
        @test L >= 5
        pl = DevicePlan(f; merge_levels=false)
        @test !pl.merged && all(!isempty, pl.chunks[3:L]) && length(pl.M2Lc[3]) == 7
        elaw = maximum(maximum(abs, pl.M2Lc[l][c] .- (pl.M2Lc[3][c] .+ C * log(f.ops[l].width / f.ops[3].width))) /
                       maximum(abs, pl.M2Lc[3][c]) for l in 4:L, c in eachindex(pl.M2Lc[3]))
        @test elaw < 4e-14  # measured 4.0e-15
        pm = DevicePlan(f)
        @test pm.merged && all(isempty, pm.chunks[4:L])
        @test all(pm.M2Lc[3][c] == hcat(pl.M2Lc[3][c], ones(size(pl.M2Lc[3][c], 1))) for c in eachindex(pl.M2Lc[3]))
        st = build_expansions(f, pts, τ)
        uh = evaluate_at_sources(f, st)
        r = passes_against_host(pm, f, st, uh)
        @test r.skipped
        @test r.e_up < uptol
        @test r.e_loc < loctol
        @test r.e_u < 3e-14
        ds = (sources=st.sources[1], τ=st.τ[1])
        device_build_expansions!(pl, ds; sorted=true)
        device_build_expansions!(pm, ds; sorted=true)
        up = device_matvec!(similar(τ), pl, ds; sorted=true)
        um = device_matvec!(similar(τ), pm, ds; sorted=true)
        @test max(mrd(vec(pm.plocals), vec(pl.plocals)), mrd(um, up)) < 2e-14  # measured 1.7e-15
        stc = build_expansions(f, pts, τc)
        uc = device_matvec!(similar(τc), DevicePlan(f; eltype=ComplexF64), (sources=stc.sources[1], τ=stc.τ[1]); sorted=true)
        @test mrd(uc, evaluate_at_sources(f, stc)) < 1e-14  # measured 1.1e-15
        # per level where the law does not serve: low-rank factors
        @test !DevicePlan(f; tol=1e-6).merged
    end
    # circles: one operator per class of the elements that permute their points (24: the full group, 26: the axis
    # reflections, 25: the y reflection); every pair through its class's signed permutations
    for (n, ncl) in ((26, 12), (25, 22))
        f = FMM(KernelIndependent(Laplace2D(); nequiv=n), pts; ppl=10, bbox=BOX2)
        st = build_expansions(f, pts, τ)
        pm = DevicePlan(f)
        @test length(pm.M2Lc[3]) == ncl
        r = passes_against_host(pm, f, st, evaluate_at_sources(f, st))
        @test r.skipped
        @test r.e_up < 1e-11  # measured 8.9e-13
        @test r.e_loc < 1e-10  # measured 1.1e-11
        @test r.e_u < 2e-14  # measured 1.7e-15
    end
end
