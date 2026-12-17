# Measured: 48 s first run in a fresh session after testutils.jl, 3.8 s second (12 threads).
# The harmonic device passes beyond the main suite's smoke set; run when device code changes: in
# Float32 (the compression's cut at the precision of Float32, `_device_cut`, and the full-rank
# bases of `_bb_full`), the far-field data and flags of the other methods' plans, and the Stokes
# harmonics, dense and low rank (the coupling of the four expansions, groups, three outputs).
# Main-suite coverage: the harmonic passes for Laplace in Float64, compressed, by class and low
# rank, and the Stokes harmonics' compressed plan (the coupling, the pressure at targets), in
# test_device_harmonics.jl; the Float32 device kernels in test_device.jl (evaluation);
# the cube method's and the black box's plans in test_device_passes.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_device_harmonics.jl"))   # BOXH, relmax
using FlexibleFMM: DeviceSurface
rng = Xoshiro(146)

@testset "Float32, and the other methods' far-field data" begin
    N = 1500
    pts = [SVector{3,Float32}(x) for x in mixed_points3(rng, N)]
    τ = randn(rng, Float32, N)
    f = FMM(SphericalHarmonics(Laplace3D(Float32); p=12), pts; ppl=10, bbox=(SVector{3,Float32}(0, 0, 0), 1f0))
    st = build_expansions(f, pts, τ)
    plan = DevicePlan(f)
    @test eltype(plan.multipoles) == Float32 && plan.blocks isa FlexibleFMM.BBCompressedM2L
    out = device_matvec!(zeros(Float32, N), plan, (sources=st.sources[1], τ=st.τ[1]); sorted=true)
    @test mrd(out, evaluate_at_sources(f, st)) < 5e-6  # measured 4.2e-7
    fc = FMM(CubeKernelIndependent{3}(Laplace3D(); p=6), P3.(pts); ppl=10, bbox=(P3(0, 0, 0), 1.0))
    planc = DevicePlan(fc)
    @test planc.dev.far isa DeviceSurface && planc.pinv && planc.nb == 1
    fb = FMM(BlackBox(Laplace2D(); p=14), uniform_points(rng, 500); ppl=30, bbox=(P2(0, 0), 1.0))
    @test DevicePlan(fb).dev.far isa FlexibleFMM.DeviceChebyshev
end

@testset "Stokes harmonics, dense p = 8: the coupling of the four expansions, groups, three outputs" begin
    N = 1000
    pts = mixed_points3(rng, N)
    τ = [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3))) for _ in 1:N]
    targets = uniform_points3(rng, 200)
    m = StokesHarmonics(Stokeslet3D(); p=8)
    f = FMM(m, pts; ppl=10, bbox=BOXH)
    @test nlevels(f) >= 5
    st = build_expansions(f, pts, τ)
    uh = evaluate_at_sources(f, st)
    ds = (sources=st.sources[1], τ=st.τ[1])
    e_l = 0.0
    # the class lists, the four blocks as columns of each pair and the coupling Ψ̂ += o·Φ̂ at the scatter
    pc = DevicePlan(f; compress=false)
    @test pc.nb == 4 && !isempty(pc.Gc) && all(size(G) == ((m.p + 1)^2, 4len) for (len, G) in pc.Gc)
    device_build_expansions!(pc, ds; sorted=true)
    e_l = max(e_l, relmax(pc.locals, st.locals))
    # compressed (the default): the blocks as columns of the groups and of the lists by offset, the coupling split
    # at the parent in the groups (Ψ_s + (s − P)·Φ_s gathered, − (t − P)·Φ̂_t stored) and the offset's in the
    # lists; through the groups (forced on) and through the lists alone
    try
        FlexibleFMM._BB_GROUP_FILL[] = 1e-9
        pg = DevicePlan(f)
        @test pg.blocks isa BBCompressedM2L && pg.blocks.nb == 4 && any(!isempty, pg.blocks.groups)
        device_build_expansions!(pg, ds; sorted=true)
        e_l = max(e_l, relmax(pg.locals, st.locals))
    finally
        FlexibleFMM._BB_GROUP_FILL[] = 0.4
    end
    pl = DevicePlan(f; block_m2l=false)
    @test all(isempty, pl.blocks.groups)
    device_build_expansions!(pl, ds; sorted=true)
    e_l = max(e_l, relmax(pl.locals, st.locals))
    plan = DevicePlan(f)
    @test plan.blocks isa BBCompressedM2L
    device_build_expansions!(plan, ds; sorted=true)
    @test relmax(plan.multipoles, st.multipoles) < 2e-15  # measured 1.7e-16
    e_l = max(e_l, relmax(plan.locals, st.locals))
    @test e_l < 8e-15  # measured 8.2e-16
    # at other targets: velocity, pressure and velocity gradient
    nodes = Int32.(locate(f.tree, targets))
    dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
    e_t = 0.0
    for (output, T) in ((Potential(), P3), (Pressure(), Float64), (Gradient(), SMatrix{3,3,Float64,9}))
        u = evaluate!(zeros(T, 200), plan.dev, dsl, targets, nodes; output=output)
        e_t = max(e_t, mrd(u, evaluate(f, st, targets; output=output)))
    end
    @test e_t < 2e-15  # measured 1.3e-16
    # the matvec, from inputs in the tree's order and in the original order
    e_u = max(mrd(device_matvec!(zeros(P3, N), plan, ds; sorted=true), uh),
              mrd(device_matvec!(zeros(P3, N), plan, (sources=pts, τ=τ)), uh))
    @test e_u < 1e-15  # measured 1.0e-16
    # plans built with one cache share the dense M2M and L2L of the levels
    p2 = DevicePlan(f)
    @test all(l -> p2.M2M[l] === plan.M2M[l] && p2.L2L[l] === plan.L2L[l], 1:plan.nlevels)
end

@testset "Stokes harmonics, low rank p = 8: by class (`M2Lb`)" begin
    N = 1000
    pts = mixed_points3(rng, N)
    τ = [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3))) for _ in 1:N]
    f = FMM(StokesHarmonics(Stokeslet3D(); p=8, tol=1e-9), pts; ppl=10, bbox=BOXH)
    st = build_expansions(f, pts, τ)
    ds = (sources=st.sources[1], τ=st.τ[1])
    plan = DevicePlan(f; compress=false)
    @test plan.nb == 4 && !isempty(plan.M2Lb[3]) && plan.blocks === nothing
    device_build_expansions!(plan, ds; sorted=true)
    @test relmax(plan.locals, st.locals) < 4e-15  # measured 3.6e-16
    # measured 2.1e-18 (the largest values agree bitwise); the bound is a reordering's roundoff
    @test mrd(device_matvec!(zeros(P3, N), plan, ds; sorted=true), evaluate_at_sources(f, st)) < 1e-15
end
