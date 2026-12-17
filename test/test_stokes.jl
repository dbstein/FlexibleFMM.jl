# Stokes in 2D: the kernel and its singularities (identities checked by automatic
# differentiation), block assembly, both methods through the operator checks, end to end
# with every singularity and output each method takes (runs N: kernel independent, with the
# flux source and the pinned pressure; O: black box, with its stokeslet, doublet and rotlet
# moments), and the JellySim-shaped plan API on those density types (run P). The API with
# duals and in Float32, and the slender-body pattern (dual positions through a KI
# stokeslet+doublet FMM), are in test/extended/2d_stokes_api.jl; the square method's Stokes
# run, with dual positions, is in test_cubeki.jl.
using FlexibleFMM: ncomp, nlevels, locate, evaluate_target, expansion_length,
    multipole_length, local_length, partial_local_length, operator_eltype, conditioning,
    level_operators

rng = Xoshiro(15)
const K2 = Stokeslet2D()

randvec(rng, n) = [P2(randn(rng), randn(rng)) for _ in 1:n]
randunit(rng, n) = [normalize(P2(randn(rng), randn(rng))) for _ in 1:n]

# velocity u(t), pressure p(t) and the Stokes residual μ∇²u - ∇p, by ForwardDiff
function stokes_residual(K, s, τ, t)
    u(tt) = source_field(K, s, tt, τ)
    p(tt) = target_field(K, s, tt, τ, Pressure())
    J = ForwardDiff.jacobian(u, t)
    lap = SVector(tr(ForwardDiff.hessian(tt -> u(tt)[1], t)), tr(ForwardDiff.hessian(tt -> u(tt)[2], t)))
    return tr(J), lap - ForwardDiff.gradient(p, t)
end

@testset "Stokes singularities satisfy the Stokes equations" begin
    s = P2(0.1, 0.2); t = P2(0.7, -0.3)
    f = P2(0.4, -1.1); ν = normalize(P2(0.3, 0.8)); g = P2(-0.6, 0.2)
    @test ncomp(K2, Val(2)) == 2
    @test K2(s, t) isa SMatrix{2,2,Float64}
    @test K2(s, t) ≈ transpose(K2(s, t))
    @test K2(s, t) ≈ K2(t, s)
    ediv = eres = egrad = 0.0
    for τ in (f, Stresslet(f, ν), Doublet(g), Rotlet(0.7), (f, Stresslet(f, ν), Doublet(g), Rotlet(0.7)))
        div, res = stokes_residual(K2, s, τ, t)
        J = ForwardDiff.jacobian(tt -> source_field(K2, s, tt, τ), t)
        ediv, eres = max(ediv, abs(div)), max(eres, norm(res))
        egrad = max(egrad, norm(target_field(K2, s, t, τ, Gradient()) - J) / norm(J))   # the gradient output
    end
    @test ediv < 1e-15                                # measured 5.6e-17
    @test eres < 2e-14                                # measured 2.1e-15
    @test egrad < 2e-15                               # measured 1.8e-16
    # the stokeslet pressure kernel
    @test target_field(K2, s, t, f, Pressure()) ≈ sum(pressure_kernel(K2, s, t) .* f)
    # the doublet is half the Laplacian of the Stokeslet and the rotlet an antisymmetric derivative
    Gfun(ss) = K2(ss, t) * g
    lapG = SVector(tr(ForwardDiff.hessian(ss -> Gfun(ss)[1], s)), tr(ForwardDiff.hessian(ss -> Gfun(ss)[2], s)))
    @test source_field(K2, s, t, Doublet(g)) ≈ lapG / 2
    ω = 0.7
    dG = ForwardDiff.jacobian(ss -> vec(K2(ss, t)), s)          # d(G_ij)/d(s_k), rows (i,j) column-major
    Gk(i, j, k) = dG[i + 2(j - 1), k]
    rot = SVector((-ω * (Gk(i, 1, 2) - Gk(i, 2, 1)) for i in 1:2)...)
    @test source_field(K2, s, t, Rotlet(ω)) ≈ rot
    # precision
    sf = SVector{2,Float32}(s); tf = SVector{2,Float32}(t)
    Kf = Stokeslet2D(Float32)
    @test Kf(sf, tf) isa SMatrix{2,2,Float32}
    @test source_field(Kf, sf, tf, Doublet(SVector{2,Float32}(g))) isa SVector{2,Float32}
    @test target_field(Kf, sf, tf, SVector{2,Float32}(f), Pressure()) isa Float32
    for τ in (f, Stresslet(f, ν), Doublet(g), Rotlet(0.7))
        source_field(K2, s, t, τ)
        @test @allocated(source_field(K2, s, t, τ)) == 0
        @test @allocated(target_field(K2, s, t, τ, Pressure())) == 0
    end
    @test @allocated(target_field(K2, s, t, f, Gradient())) == 0
end

@testset "block kernel matrix and direct sums" begin
    srcs = uniform_points(rng, 5); tgts = uniform_points(rng, 3)
    A = kernel_matrix(K2, srcs, tgts)
    @test size(A) == (6, 10)
    @test all(A[(a - 1) * 3 + j, (b - 1) * 5 + i] == K2(srcs[i], tgts[j])[a, b] for i in 1:5, j in 1:3, a in 1:2, b in 1:2)
    f = randvec(rng, 5)
    u = direct(K2, srcs, f, tgts)
    @test eltype(u) == P2
    flat = A * vcat(getindex.(f, 1), getindex.(f, 2))
    @test [u[j][a] for a in 1:2 for j in 1:3] ≈ flat
    @test direct_self(K2, srcs, f)[2] ≈ sum(K2(srcs[i], srcs[2]) * f[i] for i in 1:5 if i != 2)
end

stresslets(rng, K, n) = [Stresslet(P2(randn(rng), randn(rng)), normalize(P2(randn(rng), randn(rng)))) for _ in 1:n]
doublets(rng, K, n) = [Doublet(P2(randn(rng), randn(rng))) for _ in 1:n]
rotlets(rng, K, n) = [Rotlet(randn(rng)) for _ in 1:n]

@testset "operators: $(mname)" for (mname, m) in (("KI nequiv=60", KernelIndependent(K2; nequiv=60)),
                                                  ("BB p=14", BlackBox(K2; p=14)))
    @test expansion_length(m) == 2 * (m isa KernelIndependent ? 60 : 196)
    @test operator_eltype(m) == Float64
    if m isa KernelIndependent
        @test multipole_length(m) == 121 && local_length(m) == 120 && partial_local_length(m) == 121
        ops = level_operators(m, 0.37)
        c = conditioning(ops)
        # the augmented 120 × 121 upward map has full row rank (the single-layer null
        # vector lies in its column space); the pinned downward map is full rank too
        @test c[3] == 0 && c[4] == 0
        @test FlexibleFMM.rank(ops.extra.P_up) == 120 && FlexibleFMM.rank(ops.extra.P_down) == 120
    end
    check_m2l_all_offsets(rng, m, 0.37, 1e-7)
    check_m2m(rng, m, 0.61, 1e-7)
    check_l2l(rng, m, 0.61, 1e-7)
    # the black box translates through its own `m2l_level!`; its `apply!` allocates
    check_allocation_free(rng, m, 0.3; m2l=!(m isa BlackBox))
    for (dname, density) in (("doublets", doublets), ("rotlets", rotlets))
        # the black-box method at p = 14 reaches a few 1e-6 on doublets and rotlets
        check_m2l_all_offsets(rng, m, 0.37, m isa KernelIndependent ? 1e-6 : 1e-5; density=density)
        check_m2m(rng, m, 0.61, 1e-6; density=density)
        check_l2l(rng, m, 0.61, 1e-6; density=density)
    end
    if m isa KernelIndependent
        # stresslets carry a point source of strength -(f·ν), hence the augmented multipole
        check_m2l_all_offsets(rng, m, 0.37, 1e-6; density=stresslets)
        check_m2m(rng, m, 0.61, 1e-6; density=stresslets)
        check_l2l(rng, m, 0.61, 1e-6; density=stresslets)
    end
end

# the operators of N and O, shared with run P's plans (the Stokes black box builds its
# operators level by level, ~4 s for a tree; the plans fit their boxes to the cache's width)
ki_stokes = KernelIndependent(K2; nequiv=60)
ki_stokes_cache = OperatorCache(ki_stokes)
bb_stokes = BlackBox(K2; p=14)
bb_stokes_cache = OperatorCache(bb_stokes)

# hot bodies allocation-free on a state: the evaluation at a target, for each output
function noalloc_outputs(f, st, outputs)
    x = P2(0.37, 0.61)
    i = locate(f.tree, x)
    na = 0
    for out in outputs
        evaluate_target(f, st, x, i, 0, out)
        na += @allocated evaluate_target(f, st, x, i, 0, out)
    end
    return na
end

@testset "N: KI nequiv=60, (stokeslet, stresslet, doublet), velocity, gradient, pressure" begin
    # stresslets carry a point source (the multipole's flux column); the pressure is right
    # everywhere thanks to the pinned downward solve
    N = 1500
    pts = mixed_points(rng, N)
    tg = uniform_points(rng, 200)
    idx = spread_idx(N)
    τ = [(randn(rng, P2), Stresslet(randn(rng, P2), normalize(randn(rng, P2))), Doublet(randn(rng, P2))) for _ in 1:N]
    f = FMM(ki_stokes, pts; ppl=10, bbox=(P2(0, 0), 1.0), cache=ki_stokes_cache)
    @test nlevels(f) >= 8
    st = build_expansions(f, pts, τ)
    @test eltype(st.multipoles) == Float64
    err_t(out) = mrd(evaluate(f, st, tg; output=out), direct(K2, pts, τ, tg; output=out))
    err_s(out) = mrd(evaluate_at_sources(f, st; output=out)[idx], direct_self_at(K2, pts, τ, idx; output=out))
    @test max(err_t(Velocity()), err_s(Velocity())) < 4e-9      # measured 4.1e-10 (the doublets')
    @test max(err_t(Gradient()), err_s(Gradient())) < 4e-9      # measured 3.4e-10
    @test err_t(Pressure()) < 5e-8                              # measured 4.6e-9
    # at the sources in the cluster, in leaves w = 2⁻¹² wide, a far-field velocity error δ
    # makes a pressure error of about δ/w: the doublets' far field (their pressure is zero)
    # gave a pressure of 23 where its velocity was off by 4e-3
    @test err_s(Pressure()) < 4e-6                              # measured 4.1e-7
    @test noalloc_outputs(f, st, (Velocity(), Gradient(), Pressure())) == 0
end

@testset "O: black box p=14, (stokeslet, doublet) and rotlets, velocity and gradient" begin
    N = 1500
    pts = mixed_points(rng, N)
    tg = uniform_points(rng, 200)
    idx = spread_idx(N)
    f = FMM(bb_stokes, pts; ppl=10, bbox=(P2(0, 0), 1.0), cache=bb_stokes_cache)
    @test nlevels(f) >= 8
    # tolerances (velocity, gradient), measured (9.1e-9, 2.5e-9) and (1.2e-9, 1.4e-9): the
    # doublets' moments are second derivatives of the interpolant, the rotlets' first
    for (name, τ, tol) in (("(stokeslet, doublet)", [(randn(rng, P2), Doublet(randn(rng, P2))) for _ in 1:N], (1e-7, 3e-8)),
                           ("rotlets", [Rotlet(randn(rng)) for _ in 1:N], (1.5e-8, 1.5e-8)))
        st = build_expansions(f, pts, τ)
        @test eltype(st.multipoles) == Float64
        err(out) = max(mrd(evaluate(f, st, tg; output=out), direct(K2, pts, τ, tg; output=out)),
                       mrd(evaluate_at_sources(f, st; output=out)[idx], direct_self_at(K2, pts, τ, idx; output=out)))
        @test err(Velocity()) < tol[1]
        @test err(Gradient()) < tol[2]
        @test noalloc_outputs(f, st, (Velocity(), Gradient())) == 0
    end
    # the black box without its extensions (`stresslets`, `pressure`) takes no stresslets and gives no pressure
    @test_throws ArgumentError build_expansions(f, pts, [Stresslet(randn(rng, P2), randn(rng, P2)) for _ in 1:N])
    st = build_expansions(f, pts, [Rotlet(randn(rng)) for _ in 1:N])
    @test_throws ArgumentError evaluate(f, st, tg; output=Pressure())
end

@testset "P: the JellySim-shaped API, :ki and :bb" begin
    # on the density types of runs N (:ki, all three singularities) and O (:bb, stokeslets
    # and doublets; its extensions, on by default, off): the weights, the source-and-target pass, the one-shot forms,
    # the errors; the black box with its extensions on (stresslets in, the pressure out). In 3D: test_3d.jl (R6)
    N = 1500
    pts = mixed_points(rng, N)
    tg = uniform_points(rng, 200)
    stk, strs, nu, dub = randvec(rng, N), randvec(rng, N), randunit(rng, N), randvec(rng, N)
    w = rand(rng, N)
    all3 = (stokeslets=stk, stresslets=strs, stressvecs=nu, doublets=dub)
    τw = [(w[i] * stk[i], Stresslet(w[i] * strs[i], nu[i]), Doublet(w[i] * dub[i])) for i in 1:N]
    τ3 = [(stk[i], Stresslet(strs[i], nu[i]), Doublet(dub[i])) for i in 1:N]
    τ2 = [(stk[i], Doublet(dub[i])) for i in 1:N]
    ref3, ref3s = direct(K2, pts, τ3, tg), direct_self(K2, pts, τ3)
    worst = 0.0
    for (method, kw, τ, c) in ((:ki, all3, τ3, ki_stokes_cache), (:bb, (stokeslets=stk, doublets=dub), τ2, bb_stokes_cache))
        ext = method === :bb ? (stresslets=false, pressure=false) : (;)
        plan_t = StokesFMMPlan(pts; targets=tg, method=method, nequiv=60, p=14, ppl=20, cache=c, ext...)
        plan_s = StokesFMMPlan(pts; method=method, nequiv=60, p=14, ppl=20, cache=c, ext...)
        @test plan_t.targets == tg && plan_s.targets === nothing
        @test plan_t.fmm.method isa (method === :ki ? KernelIndependent : BlackBox)
        vt = Vector{P2}(undef, length(tg)); vs = Vector{P2}(undef, N)
        # source and target in one pass
        stokes_fmm_eval_src_trg!(vs, vt, plan_t; kw...)
        worst = max(worst, mrd(vs, direct_self(K2, pts, τ)), mrd(vt, direct(K2, pts, τ, tg)))
        # the self plan, its state reused
        stokes_fmm_eval!(vs, plan_s; kw...)
        st = plan_s.state
        stokes_fmm_eval!(vs, plan_s; kw...)
        @test plan_s.state === st
        worst = max(worst, mrd(vs, direct_self(K2, pts, τ)))
        @test_throws ArgumentError stokes_fmm_eval!(vt, plan_t; stresslets=strs)
        @test_throws ArgumentError stokes_fmm_eval!(vt, plan_t)
        @test_throws DimensionMismatch stokes_fmm_eval!(vt, plan_t; stokeslets=stk[1:10])
        @test_throws ArgumentError stokes_fmm_eval_src_trg!(vs, vt, plan_s; kw...)
    end
    @test worst < 1e-8                                # measured 1.1e-9
    plan = StokesFMMPlan(pts; targets=tg, nequiv=60, ppl=20, cache=ki_stokes_cache)
    vt = Vector{P2}(undef, length(tg))
    # weights
    stokes_fmm_eval!(vt, plan; weights=w, all3...)
    @test mrd(vt, direct(K2, pts, τw, tg)) < 2e-11    # measured 1.6e-12
    # pressure
    pt = zeros(length(tg))
    pref = direct(K2, pts, τ3, tg; output=Pressure())
    stokes_fmm_eval!(pt, plan; all3..., output=Pressure())
    @test mrd(pt, pref) < 5e-10   # measured 5.1e-11
    # the black box with its extensions, the front end's default (the plans above turn them off to share run O's
    # cache): at p = 8, its own operators; the stresslets' rows and the 2D pressure of the extended Stokeslet
    pb = StokesFMMPlan(pts; targets=tg, method=:bb, p=8, ppl=20)
    vbs = Vector{P2}(undef, N)
    stokes_fmm_eval_src_trg!(vbs, vt, pb; all3...)
    eb = max(mrd(vbs, ref3s), mrd(vt, ref3))
    stokes_fmm_eval!(pt, pb; all3..., output=Pressure())
    @test max(eb, mrd(pt, pref)) < 3e-7          # measured 2.7e-8 (the velocity), 2.6e-8 (the pressure)
    # one-shot forms: matrix input, self by identity of the arrays, targets (the last
    # without the cache: the plan's own operators and box)
    u1 = StokesFMMKernel(reduce(hcat, pts); all3..., nequiv=60, ppl=20, cache=ki_stokes_cache)
    u2 = StokesFMMKernel(pts; targets=pts, all3..., nequiv=60, ppl=20, cache=ki_stokes_cache)
    u3 = StokesFMMKernel(pts; targets=tg, all3..., nequiv=60, ppl=20)
    @test max(mrd(u1, ref3s), mrd(u2, ref3s), mrd(u3, ref3)) < 2.5e-11   # measured 2.2e-12
end
