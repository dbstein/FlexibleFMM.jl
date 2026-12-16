# Measured: 21 s first run in a fresh session after testutils.jl, 2.2 s second (4 threads).
# The device evaluator with three components (the cube method, Stokes 3D: velocity, pressure,
# velocity gradient of a (stokeslet, stresslet, doublet) density) and in 2D (circles), at
# targets and at the sources, against the host's. Main-suite coverage: the same kernel
# (`_evaluate_kernel!`) for the cube method in 3D in test_device.jl; three components through
# the device passes and the evaluation by leaves in test_device_passes.jl (the black box,
# Stokes 3D); the device passes on circles in 2D in test_device_boxcode.jl (Laplace 2D).
using FlexibleFMM: locate, nlevels
rng = Xoshiro(144)

@testset "device evaluation, $(name)" for (name, dens, m) in (
        ("Stokes 3D", n -> [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3))) for _ in 1:n],
         CubeKernelIndependent{3}(Stokeslet3D(); p=6)),
        ("Laplace 2D, circles", n -> randn(rng, n), KernelIndependent(Laplace2D(); nequiv=30)))
    D = FlexibleFMM.dimension(m)
    N = 1000
    pts = D == 3 ? mixed_points3(rng, N) : mixed_points(rng, N)
    τ = dens(N)
    tg = D == 3 ? uniform_points3(rng, 200) : uniform_points(rng, 200)
    f = FMM(m, pts; ppl=10, bbox=(zero(eltype(pts)), 1.0))
    @test nlevels(f) >= 5
    st = build_expansions(f, pts, τ)
    dev = DeviceEvaluator(f)
    ds = device_state(st)
    nodes = Int32.(locate(f.tree, tg))
    outputs = m.kernel isa Stokeslet3D ? (Potential(), Pressure(), Gradient()) : (Potential(), Gradient())
    worst = 0.0
    for out in outputs
        ref = evaluate(f, st, tg; output=out)
        u = similar(ref)
        evaluate!(u, dev, ds, tg, nodes; output=out)
        refs = evaluate_at_sources(f, st; output=out)
        us = similar(refs)
        evaluate_at_sources!(us, dev, ds; output=out)
        worst = max(worst, mrd(u, ref), mrd(us, refs))
    end
    @test worst < 2.5e-14  # measured 2.4e-15 (Stokes 3D), 3.0e-16 (Laplace 2D)
end
