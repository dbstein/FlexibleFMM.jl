# The device passes and evaluation of the harmonic methods on KernelAbstractions' CPU backend
# (POCL), against the host driver on the same tree: the multipoles of the device S2M (by local
# memory on POCL, `_s2m_harmonic_local_kernel!`), the locals, the matvec (the evaluation by
# leaves) and the evaluation at other targets (`_evaluate_harmonic_kernel!`: potential and
# gradient), with the class representatives dense and low rank: the main suite's smoke set, the
# spherical harmonics for Laplace, and the Stokes harmonics' default plan (the coupling of the four
# expansions, the pressure at targets). One order (p = 8) for all runs: the local S2M kernel takes
# it as a type parameter. In test/extended/device_harmonics.jl, to run when device code changes:
# the Stokes harmonics by class, through the groups and low rank, their velocity and velocity
# gradient at targets, and the Float32 run.
using FlexibleFMM: DeviceHarmonic, BBCompressedM2L, nlevels
rng = Xoshiro(46)
const BOXH = (P3(0, 0, 0), 1.0)
relmax(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "spherical harmonics, Laplace, dense p = 8: compressed and by class; at targets; dipoles" begin
    N = 1500
    pts = mixed_points3(rng, N)
    τ = randn(rng, N)
    targets = uniform_points3(rng, 200)
    f = FMM(SphericalHarmonics(Laplace3D(); p=8), pts; ppl=20, bbox=BOXH)
    @test nlevels(f) >= 5
    # leaves of more points than the local S2M's slices of a leaf's sources (14 at p = 8; slice k takes the points
    # k, k + 14, ...): every slice filled, and their sum over all of them
    @test maximum(length, f.tree.points[f.tree.leaf]) > FlexibleFMM._s2m_harmonic_shape(8, 1, Float64)[1]
    st = build_expansions(f, pts, τ)
    uh = evaluate_at_sources(f, st)
    ds = (sources=st.sources[1], τ=st.τ[1])
    nodes = Int32.(locate(f.tree, targets))
    e_m, e_l, e_u, e_t = 0.0, 0.0, 0.0, 0.0
    # compress: the translations compressed on shared bases (`BBCompressedM2L`, the default), or by class
    for compress in (true, false)
        plan = DevicePlan(f; compress=compress)
        @test plan.dev.far isa DeviceHarmonic && !plan.pinv && plan.nb == 1
        @test compress ? plan.blocks isa BBCompressedM2L : length(plan.M2Lc[3]) == 34 && plan.blocks === nothing
        device_build_expansions!(plan, ds; sorted=true)
        e_m = max(e_m, relmax(plan.multipoles, st.multipoles))
        e_l = max(e_l, relmax(plan.locals, st.locals))
        dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
        e_t = max(e_t, mrd(evaluate!(zeros(200), plan.dev, dsl, targets, nodes), evaluate(f, st, targets)),
                  mrd(evaluate!(zeros(P3, 200), plan.dev, dsl, targets, nodes; output=Gradient()),
                      evaluate(f, st, targets; output=Gradient())))
        # with the locals of the leaves without points
        e_u = max(e_u, mrd(device_matvec!(zeros(N), plan, ds; sorted=true, empty_leaves=true), uh))
    end
    @test e_m < 6e-16  # measured 5.4e-17
    @test e_l < 8e-15  # measured 7.9e-16
    @test e_u < 9e-15  # measured 8.4e-16
    @test e_t < 7e-15  # measured 7.0e-16
    # dipoles through the device S2M
    τd = [(randn(rng), Dipole(randn(rng, P3))) for _ in 1:N]
    std = build_expansions(f, pts, τd)
    ed = mrd(device_matvec!(zeros(N), DevicePlan(f), (sources=std.sources[1], τ=std.τ[1]); sorted=true), evaluate_at_sources(f, std))
    @test ed < 1.5e-15  # measured 1.2e-16
    # plans built with one cache share the class representatives' device copies, and the levels' M2M and L2L
    p1 = DevicePlan(f; compress=false)
    nd = length(f.cache.device)
    p2 = DevicePlan(f; compress=false)
    @test length(f.cache.device) == nd && all(p2.M2Lc[3] .=== p1.M2Lc[3]) &&
          all(l -> p2.M2M[l] === p1.M2M[l] && p2.L2L[l] === p1.L2L[l], 1:p1.nlevels)
end

@testset "spherical harmonics, Laplace, low rank p = 8: by class (`M2Lb`) and compressed" begin
    N = 1500
    pts = mixed_points3(rng, N)
    τ = randn(rng, N)
    f = FMM(SphericalHarmonics(Laplace3D(); p=8, tol=1e-9), pts; ppl=10, bbox=BOXH)
    st = build_expansions(f, pts, τ)
    uh = evaluate_at_sources(f, st)
    ds = (sources=st.sources[1], τ=st.τ[1])
    e_l, e_u = 0.0, 0.0
    for compress in (false, true)
        plan = DevicePlan(f; compress=compress)
        @test compress ? plan.blocks isa BBCompressedM2L : length(plan.M2Lb[3]) == 34 && plan.blocks === nothing
        device_build_expansions!(plan, ds; sorted=true)
        e_l = max(e_l, relmax(plan.locals, st.locals))
        e_u = max(e_u, mrd(device_matvec!(zeros(N), plan, ds; sorted=true), uh))
    end
    @test e_l < 1.5e-14  # measured 1.5e-15
    @test e_u < 8e-15  # measured 7.9e-16
end

@testset "Stokes harmonics, dense p = 8, compressed: the coupling of the four expansions; the pressure at targets" begin
    N = 1000
    pts = mixed_points3(rng, N)
    τ = [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3))) for _ in 1:N]
    targets = uniform_points3(rng, 200)
    f = FMM(StokesHarmonics(Stokeslet3D(); p=8), pts; ppl=10, bbox=BOXH)
    @test nlevels(f) >= 5
    st = build_expansions(f, pts, τ)
    ds = (sources=st.sources[1], τ=st.τ[1])
    plan = DevicePlan(f)
    @test plan.nb == 4 && plan.blocks isa BBCompressedM2L
    device_build_expansions!(plan, ds; sorted=true)
    @test relmax(plan.multipoles, st.multipoles) < 2e-15  # measured 1.7e-16
    @test relmax(plan.locals, st.locals) < 6e-15  # measured 5.4e-16
    dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
    up = evaluate!(zeros(200), plan.dev, dsl, targets, Int32.(locate(f.tree, targets)); output=Pressure())
    @test mrd(up, evaluate(f, st, targets; output=Pressure())) < 2e-16  # measured 1.8e-17
    @test mrd(device_matvec!(zeros(P3, N), plan, ds; sorted=true), evaluate_at_sources(f, st)) < 1.5e-16  # measured 1.3e-17
end
