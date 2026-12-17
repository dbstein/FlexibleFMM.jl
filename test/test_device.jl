# Device evaluation on KernelAbstractions' CPU backend (POCL): the kernel of a work-item per
# target (`_evaluate_kernel!`) at targets and at the sources, against the threaded host
# evaluation on the same tree, for the cube method in Float64, Float32 and with dual
# positions; the index tables in Int32; POCL's sincos, on the host and compiled by POCL. The evaluation by leaves
# (`_evaluate_leaves_kernel!`) runs in `device_matvec!` (test_device_passes.jl); the
# evaluator with three components and in 2D is in test/extended/device_evaluation.jl.
using FlexibleFMM: locate, nlevels, @kernel, @index, @Const, CPU, synchronize
rng = Xoshiro(44)

@testset "device evaluation, Laplace 3D: at targets and at the sources, potential and gradient" begin
    N = 1000
    pts = mixed_points3(rng, N)
    τ = randn(rng, N)
    tg = uniform_points3(rng, 200)
    f = FMM(CubeKernelIndependent{3}(Laplace3D(); p=6), pts; ppl=10, bbox=(P3(0, 0, 0), 1.0))
    @test nlevels(f) >= 5
    st = build_expansions(f, pts, τ)
    dev = DeviceEvaluator(f)                      # `to = identity`: the CPU backend
    @test eltype(dev.colleagues) == Int32 && eltype(dev.gplo) == Int32 && eltype(dev.gpoint_node[1]) == Int32 &&
          eltype(dev.gperm[1]) == Int32
    ds = device_state(st)
    nodes = Int32.(locate(f.tree, tg))
    worst = 0.0
    for out in (Potential(), Gradient())
        ref = evaluate(f, st, tg; output=out)
        u = similar(ref)
        evaluate!(u, dev, ds, tg, nodes; output=out)
        refs = evaluate_at_sources(f, st; output=out)
        us = similar(refs)
        evaluate_at_sources!(us, dev, ds; output=out)
        worst = max(worst, mrd(u, ref), mrd(us, refs))
    end
    @test worst < 1e-14  # measured 1.1e-15
    @test_throws DimensionMismatch evaluate!(similar(tg, Float64, 10), dev, ds, tg, nodes)
end

@testset "device evaluation in Float32 and with dual positions" begin
    N = 1000
    pts = uniform_points3(rng, N)
    τ = randn(rng, N)
    tg = uniform_points3(rng, 200)
    # Float32 kernel and points
    pts32 = SVector{3,Float32}.(pts)
    tg32 = SVector{3,Float32}.(tg)
    f = FMM(CubeKernelIndependent{3}(Laplace3D(Float32); p=6), pts32; ppl=10, bbox=(zero(SVector{3,Float32}), 1f0))
    @test nlevels(f) >= 4
    st = build_expansions(f, pts32, Float32.(τ))
    u = zeros(Float32, 200)
    evaluate!(u, DeviceEvaluator(f), device_state(st), tg32, Int32.(locate(f.tree, tg32)))
    e32 = mrd(u, evaluate(f, st, tg32))
    @test e32 < 4e-6  # measured 3.6e-7
    # dual sources: directional derivatives through the kernel
    V = [randn(rng, P3) for _ in 1:N]
    sd = [SVector(tdual(p[1], v[1]), tdual(p[2], v[2]), tdual(p[3], v[3])) for (p, v) in zip(pts, V)]
    f = FMM(CubeKernelIndependent{3}(Laplace3D(); p=6), pts; ppl=10, bbox=(P3(0, 0, 0), 1.0))
    st = build_expansions(f, sd, τ)
    dev = DeviceEvaluator(f)
    ds = device_state(st)
    ref = evaluate(f, st, tg)
    u = similar(ref)
    evaluate!(u, dev, ds, tg, Int32.(locate(f.tree, tg)))
    refs = evaluate_at_sources(f, st)
    us = similar(refs)
    evaluate_at_sources!(us, dev, ds)
    @test eltype(u) == TDual && any(!iszero, dparts(u))
    edual = max(mrd(dvals(u), dvals(ref)), mrd(dparts(u), dparts(ref)), mrd(dvals(us), dvals(refs)), mrd(dparts(us), dparts(refs)))
    @test edual < 1e-14  # measured 0 (the Float64 run: 1.1e-15)
end

@kernel function ksincos_kernel!(s, c, @Const(x))
    i = @index(Global)
    @inbounds s[i], c[i] = FlexibleFMM._ksincos(x[i])
end

# POCL's `_ksincos` (src/device.jl): Base's `sincos` bit for bit across its reduction's branches (multiples of π/4 and
# π/2, Cody–Waite's ranges, `sin` and `cos` from 2²⁰·π/2), signed zeros, NaN and ±Inf
@testset "Base's sincos without Payne–Hanek" begin
    r = Xoshiro(45)
    xs = vcat(randn(r, 10^5) .* 30, rand(r, 10^5) .* 17, randn(r, 10^4) .* 1e5, randn(r, 10^4) .* 1e8, (-200:200) .* (π / 4),
              [nextfloat(π / 4), prevfloat(π / 4), 0.0, -0.0, 1e-300, 2.0^20 * π / 2 * (1 - 1e-6), 2.0^20 * π / 2,
               2.0^20 * π / 2 * (1 + 1e-6), 1e300, NaN])
    @test all(x -> isequal(FlexibleFMM._sincos_medium(x), sincos(x)), xs)
    @test all(x -> isequal(FlexibleFMM._sincos_medium(-x), sincos(-x)), xs)
    @test_throws DomainError FlexibleFMM._sincos_medium(Inf)
    @test_throws DomainError FlexibleFMM._sincos_medium(-Inf)
    # compiled by POCL in a kernel, through the overlay: Base's bit for bit below 2²⁰·π/2 (POCL's builtin `sincos`
    # differs from Base's at 17% of these), POCL's builtin `sin` and `cos` above (OpenCL's bound 4 ulp; measured 1)
    xk = filter(isfinite, xs)
    sk, ck = similar(xk), similar(xk)
    ksincos_kernel!(CPU(), 256)(sk, ck, xk; ndrange=length(xk))
    synchronize(CPU())
    med = [Base.Math.poshighword(x) < 0x413921fb for x in xk]
    @test all(i -> isequal((sk[i], ck[i]), sincos(xk[i])), findall(med))
    @test all(i -> abs(sk[i] - sin(xk[i])) <= 4eps(sin(xk[i])) && abs(ck[i] - cos(xk[i])) <= 4eps(cos(xk[i])), findall(.!med))
end
