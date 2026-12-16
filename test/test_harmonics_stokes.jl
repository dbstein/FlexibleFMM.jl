# The Stokes harmonic method: derivative coefficient sets against automatic
# differentiation, the operators on all 316 offsets, the dense block forms, and the FMM
# end to end:
#   R10  p = 16: stokeslets, and (stokeslet, stresslet, doublet); velocity, pressure,
#        gradient; the `:harmonics` Stokes plan
#   R12  dual positions (the slender-body pattern on a helix)
# Float32 is in extended/3d_harmonics_dual_float32.jl.
using FlexibleFMM: StokesHarmonics, SphericalHarmonics, level_operators, order, l2t, apply!,
    far_offsets, multipole_length, partial_local_length, nlevels, m2m_apply!, l2l_apply!, child_offsets

rng = Xoshiro(34)
const KSH = Stokeslet3D()
stokes_tuples_h(rng, K, n) = [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3))) for _ in 1:n]

@testset "derivatives of the local expansions" begin
    p = 9
    m = StokesHarmonics(KSH; p=p)
    @test order(m) == p && multipole_length(m) == 4 * (p + 1)^2
    sh = SphericalHarmonics(Laplace3D(); p=p)
    e = 0.0; ediv = 0.0
    for w in (1.0, 0.3)
        ops = level_operators(m, w)
        L = randn(rng, 4 * (p + 1)^2)
        x = P3(0.2, -0.3, 0.1) * w
        u(y) = l2t(m, ops, L, y)
        G = l2t(m, ops, L, x, Gradient())
        e = max(e, norm(G - ForwardDiff.jacobian(u, x)) / norm(G))
        ediv = max(ediv, abs(tr(G)) / norm(G))                 # the velocity of the representation is divergence free
        # the scalar gradient of harmonics.jl agrees with the coefficient route
        Ls = randn(rng, (p + 1)^2)
        g = l2t(sh, ops, Ls, x, Gradient())
        e = max(e, norm(g - ForwardDiff.gradient(y -> l2t(sh, ops, Ls, y), x)) / norm(g))
    end
    @test e < 6e-15 && ediv < 3.5e-16                                      # measured 6.0e-16, 3.5e-17
    @test_throws ArgumentError StokesHarmonics(KSH; p=0)
end

@testset "operators on all 316 offsets, p = 16" begin
    m = StokesHarmonics(KSH; p=16)
    check_m2l_all_offsets(rng, m, 0.5, 2.1e-4)                            # stokeslets; measured 2.1e-5
    check_m2l_all_offsets(rng, m, 0.5, 1.8e-3; density=stokes_tuples_h)        # measured 1.8e-4
    check_m2m(rng, m, 0.5, 3.2e-7; density=stokes_tuples_h)                # measured 3.2e-8
    check_l2l(rng, m, 0.5, 1.1e-7; density=stokes_tuples_h)                # measured 1.1e-8
    check_allocation_free(rng, m, 0.5; m2l=false)
end

# R10: N = 1500 points that force ghosts and level restriction; references at 200 of
# them and at 200 targets
const BOXSH = (P3(0, 0, 0), 1.0)
mSH16 = StokesHarmonics(KSH; p=16)
cacheSH = OperatorCache(mSH16)
NSH = 1500
ptsSH = mixed_points3(rng, NSH)
idxSH = 1:(NSH ÷ 200):NSH
tgSH = uniform_points3(rng, 200)

@testset "FMM end to end (R10)" begin
    f = FMM(mSH16, ptsSH; ppl=40, bbox=BOXSH, cache=cacheSH)
    @test nlevels(f) >= 5 && any(f.tree.ghost)
    # tolerances (sources, targets) per output; measured: stokeslets 1.5e-6, 7.9e-7 (velocity),
    # 1.9e-7, 3.7e-7 (pressure), 6.6e-6, 1.8e-6 (gradient); tuples 3.4e-7, 6.3e-8; 5.0e-7, 1.1e-7;
    # 2.1e-7, 4.8e-8
    for (τ, tols) in (([randn(rng, P3) for _ in 1:NSH], ((1.5e-5, 8e-6), (2e-6, 3.7e-6), (6.6e-5, 1.8e-5))),
                      (stokes_tuples_h(rng, KSH, NSH), ((3.4e-6, 6.3e-7), (5e-6, 1.1e-6), (2.1e-6, 4.8e-7))))
        st = build_expansions(f, ptsSH, τ)
        for (out, tol) in zip((Potential(), Pressure(), Gradient()), tols)
            es = mrd(evaluate_at_sources(f, st; output=out)[idxSH], direct_self_at(KSH, ptsSH, τ, idxSH; output=out))
            et = mrd(evaluate(f, st, tgSH; output=out), direct(KSH, ptsSH, τ, tgSH; output=out))
            @test es < tol[1] && et < tol[2]
        end
    end
    @test_throws ArgumentError build_expansions(f, ptsSH, [Rotlet(randn(rng, P3)) for _ in 1:NSH])
    @test_throws ArgumentError build_expansions(f, ptsSH, randn(rng, NSH))
    @test_throws ArgumentError build_expansions(f, ptsSH, [randn(rng, SVector{3,ComplexF64}) for _ in 1:NSH])   # real densities only
end

@testset "the Stokes plan, :harmonics (R10)" begin
    N = 600
    pts = helix_points(rng, N); tg = uniform_points3(rng, 200)
    fs = [randn(rng, P3) for _ in 1:N]; ss = [randn(rng, P3) for _ in 1:N]; nu = [normalize(randn(rng, P3)) for _ in 1:N]
    g = [0.01 * randn(rng, P3) for _ in 1:N]
    plan = StokesFMMPlan(pts; targets=tg, method=:harmonics, ppl=20, cache=cacheSH)
    @test plan.fmm.method isa StokesHarmonics && order(plan.fmm.method) == 16 && nlevels(plan.fmm) >= 4
    u = zeros(P3, 200)
    stokes_fmm_eval!(u, plan; stokeslets=fs, stresslets=ss, stressvecs=nu, doublets=g)    # the tuples of R10's type
    τ = [(fs[i], Stresslet(ss[i], nu[i]), Doublet(g[i])) for i in 1:N]
    e = mrd(u, direct(KSH, pts, τ, tg))
    @test e < 2.7e-6                                                       # measured 2.7e-7
end

@testset "dual positions, the slender-body pattern (R12)" begin
    N = 1000
    pts = helix_points(rng, N)
    sd = [tdual.(p, randn(rng, P3)) for p in pts]
    τ = [(randn(rng, P3), Doublet(0.01 * randn(rng, P3))) for _ in 1:N]
    f = FMM(StokesHarmonics(KSH; p=12), pts; ppl=30, bbox=BOXSH)
    @test nlevels(f) >= 5
    st = build_expansions(f, sd, τ)
    idx = 1:(N ÷ 200):N
    us = evaluate_at_sources(f, st)[idx]
    usref = direct_self_at(KSH, sd, τ, idx)
    vals(u) = [ForwardDiff.value.(x) for x in u]
    parts(u) = [ForwardDiff.partials.(x, 1) for x in u]
    ev = mrd(vals(us), vals(usref)); ep = mrd(parts(us), parts(usref))
    @test ev < 1.6e-9 && ep < 6e-11                                        # measured 1.6e-10, 5.8e-12
end

@testset "low-rank translations" begin
    m = StokesHarmonics(KSH; p=16, tol=1e-7)
    @test m isa StokesHarmonics{<:Stokeslet3D,Float64,FlexibleFMM.LowRankM2L{Float64}}
    ops = ops_at(m, 0.5)                                       # the check's: one build, about 3 s
    @test ops.M2L[1] isa FlexibleFMM.HarmonicStokesM2L{Float64,FlexibleFMM.PermutedM2L{FlexibleFMM.LowRankM2L{Float64}}}
    @test length(ops.extra.reps) == 34
    @test FlexibleFMM.workspace_rows(ops.M2L[1]) == FlexibleFMM.workspace_rows(ops.M2L[1].op) > 0
    check_m2l_all_offsets(rng, m, 0.5, 1.6e-3; density=stokes_tuples_h)        # measured 1.6e-4
    # the plan's route to the compressed operators (p = 6: its own build is cheap)
    pts = uniform_points3(rng, 300)
    plan = StokesFMMPlan(pts; method=:harmonics, p=6, tol=1e-7, ppl=40)
    @test plan.fmm.method isa StokesHarmonics{<:Stokeslet3D,Float64,FlexibleFMM.LowRankM2L{Float64}}
end

@testset "block M2M and L2L" begin
    m = StokesHarmonics(KSH; p=6)
    ops = level_operators(m, 0.7)
    N = 49
    @test size(ops.M2M) == (N, 8N) && size(ops.L2L) == (8N, N)
    # the dense forms (what the device plan uploads), assembled from the scalar blocks
    M2M, L2L = FlexibleFMM._stokes_dense_operators(ops, N)
    @test size(M2M) == (4N, 32N) && size(L2L) == (32N, 4N)
    @test M2M[1:N, 1:N] == ops.M2M[:, 1:N] && M2M[3N+1:4N, 3N+1:4N] == ops.M2M[:, 1:N] / 2
    ng = 5
    B = randn(rng, 32N, ng); G = randn(rng, 4N, ng)
    work = zeros(4N, 8ng)                                     # the children's block, as the driver provides
    @test m2m_apply!(zeros(4N, ng), m, ops, B, 0.7, work) ≈ 0.7 * M2M * B
    @test l2l_apply!(zeros(32N, ng), m, ops, G, 1.3, work) ≈ 1.3 * L2L * G
    # the views the driver hands to the GEMMs are strided
    st = zeros(100 * 32N)
    out = reshape(view(st, 1:32N*ng), 32N, ng)
    @test view(out, 1:N, :) isa StridedMatrix && reshape(view(work, 1:4N*ng), N, 4ng) isa StridedMatrix
end

@testset "nested threading" begin
    N = 500
    pts = uniform_points3(rng, N)
    f = FMM(StokesHarmonics(KSH; p=6), pts; ppl=30, bbox=BOXSH)
    # independent states built inside an outer threaded loop
    τs = [[randn(rng, P3) for _ in 1:N] for _ in 1:4]
    refs = [evaluate_at_sources(f, build_expansions(f, pts, τ)) for τ in τs]
    outs = Vector{Vector{P3}}(undef, 4)
    Threads.@threads for k in 1:4
        outs[k] = evaluate_at_sources(f, build_expansions(f, pts, τs[k]))
    end
    @test all(mrd(outs[k], refs[k]) < 1e-12 for k in 1:4)
end
