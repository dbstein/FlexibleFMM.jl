# Square surfaces and spectral translations, exercised in 2D (the code is dimension
# generic): the lattice bookkeeping, spectral versus dense agreement on every offset (real,
# dual and complex expansions through the part splitting), the operator checks, and end to
# end the branches of the spectral M2L: run I (Laplace with complex densities, and with dual
# positions: real and complex transforms, one and two parts) and run L (Stokes with every
# singularity, dual positions and the `:square` front end: two components times two parts,
# the pinned pressure and the flux source). In test/extended/2d_square.jl: Helmholtz with
# dual positions (`Complex{Dual}` expansions), the non-symmetric kernel, a homogeneous kernel
# with rescaled tables, Float32, and the margin table; in test/extended/2d_levelwise_m2l.jl,
# the level-wise M2L against the pairwise sum (a localization aid: every branch it checks
# is reached end to end by I, L and the 3D cube runs).
using FlexibleFMM: CubeKernelIndependent, SquareKernelIndependent, cube_boundary_points, level_operators, far_offsets,
    multipole_length, local_length, partial_local_length, expansion_length, nlevels,
    _nparts, _cpart, _cassemble, apply!, l2t, nsurface, nlarge, _balanced

rng = Xoshiro(17)
# two partials, not TDual's one: three parts in the FFT splitting, so that a mixup of the
# partials shows (compiled only for the single-vector `apply!` and the parts helpers)
const DH2 = ForwardDiff.Dual{:test,Float64,2}
# the worst relative error over the real parts of a vector of duals: value and each
# partial, of the real and the imaginary part
flatparts(x::Real) = x isa ForwardDiff.Dual ? (ForwardDiff.value(x), ForwardDiff.partials(x)...) : (x,)
flatparts(x::Complex) = (flatparts(real(x))..., flatparts(imag(x))...)
function relerr_parts(a, b)
    A, B = reduce(hcat, collect.(flatparts.(a))), reduce(hcat, collect.(flatparts.(b)))
    return maximum(k -> norm(A[k, :] - B[k, :]) / norm(B[k, :]), axes(B, 1))
end

@testset "lattice bookkeeping" begin
    bad = filter(((D, p),) -> begin
            pts, embed = cube_boundary_points(Val(D), p, 0.7)
            !(length(pts) == p^D - (p - 2)^D && allunique(embed) && all(1 .<= embed .<= (2p)^D) &&
              all(maximum(abs, x) ≈ 0.7 for x in pts) &&                       # all on the boundary
              all(minimum(x) >= -0.7 - 1e-15 && maximum(x) <= 0.7 + 1e-15 for x in pts) &&
              pts[2][1] > pts[1][1])                                            # coordinate 1 fastest
        end, [(2, 2), (2, 5), (2, 8), (3, 4), (3, 6)])
    @test isempty(bad)
    @test nsurface(SquareKernelIndependent(Laplace2D(); p=8)) == 28
    @test nsurface(CubeKernelIndependent{3}(Laplace2D(); p=6)) == 152
    @test nlarge(SquareKernelIndependent(Laplace2D(); p=8)) == 60          # pc = 2p = 16
    @test nlarge(CubeKernelIndependent{3}(Laplace2D(); p=6, pc=9)) == 9^3 - 7^3
    @test_throws ArgumentError CubeKernelIndependent{2}(Laplace2D(); p=8, pc=6)
    @test_throws ArgumentError SquareKernelIndependent(Laplace2D(); p=1)
    @test_throws ArgumentError SquareKernelIndependent(Laplace2D(); d=1.5)
end

# the threaded loop of the spectral translations: every index exactly once, with fewer
# indices than threads, as many, not a multiple, and many (counted atomically, so that a
# double visit cannot hide in a race)
@testset "the balanced loop visits every index once" begin
    bad = filter([0, 1, 5, 12, 13, 97, 1000]) do n
        hits = [Threads.Atomic{Int}(0) for _ in 1:n]
        _balanced(n) do i
            Threads.atomic_add!(hits[i], 1)
        end
        !all(h -> h[] == 1, hits)
    end
    @test isempty(bad)
end

@testset "parts of expansion scalars round trip" begin
    d = DH2(1.5, ForwardDiff.Partials((0.25, -2.0)))
    for x in (1.5, 1.5 + 0.5im, d, Complex(d, 2d))
        S = typeof(x)
        n = _nparts(S)
        @test _cassemble(S, ntuple(k -> _cpart(x, k), n)) == x
    end
    @test _nparts(Float64) == 1 && _nparts(ComplexF64) == 1 && _nparts(DH2) == 3 && _nparts(Complex{DH2}) == 3
end

@testset "spectral M2L equals the dense kernel matrix: $(name)" for (name, K) in (
        ("Laplace", Laplace2D()), ("Helmholtz", Helmholtz2D(4.0)),
        ("non-symmetric", LaplaceDipoleTest(0.7)), ("Stokes", Stokeslet2D()))
    m = SquareKernelIndependent(K; p=6, d=0.1)
    w = 0.37
    ops = level_operators(m, w)
    small = ops.extra.small
    er = ed = ec = 0.0
    for (f, off) in enumerate(far_offsets(Val(2)))
        o = SVector{2,Float64}(off) * w
        dense = FlexibleFMM._multipole_to_check_matrix(K, small .+ Ref(o), o, w, small, zero(o))
        x = randn(rng, multipole_length(m))
        out = zeros(eltype(dense), partial_local_length(m))
        apply!(out, ops.M2L[f], x, 2.0)
        er = max(er, norm(out - 2.0 * (dense * x)) / norm(2.0 * (dense * x)))
        # dual and complex expansions go through the part splitting
        xd = [DH2(x[i], ForwardDiff.Partials((rand(rng), rand(rng)))) for i in eachindex(x)]
        outd = zeros(promote_type(eltype(dense), DH2), partial_local_length(m))
        apply!(outd, ops.M2L[f], xd)
        ed = max(ed, relerr_parts(outd, dense * xd))
        xc = x .+ im .* randn(rng, length(x))
        outc = zeros(promote_type(eltype(dense), ComplexF64), partial_local_length(m))
        apply!(outc, ops.M2L[f], xc)
        ec = max(ec, norm(outc - dense * xc) / norm(dense * xc))
    end
    @test max(er, ed, ec) < 3e-14                     # measured 3.2e-15 (Stokes)
end

@testset "operator checks: $(name)" for (name, K) in (("Laplace", Laplace2D()),
        ("non-symmetric", LaplaceDipoleTest(0.6)), ("Helmholtz", Helmholtz2D(3.0)))
    m = SquareKernelIndependent(K; p=12, d=0.1)
    @test expansion_length(m) == 44
    check_m2l_all_offsets(rng, m, 0.37, 1e-6)
    check_m2m(rng, m, 0.61, 1e-6)
    check_l2l(rng, m, 0.61, 1e-6)
    check_allocation_free(rng, m, 0.3; m2l=false)
end

@testset "Stokes operator checks" begin
    # Stokes is about 100× less accurate than Laplace at equal p (two components and the
    # log part), doublets another 10×: p = 16 (60 points) for 1e-6 on all of them
    m = SquareKernelIndependent(Stokeslet2D(); p=16, d=0.1)
    @test multipole_length(m) == 121 && local_length(m) == 2 * (4 * 32 - 4) && partial_local_length(m) == 121
    check_m2l_all_offsets(rng, m, 0.37, 1e-6)
    check_m2m(rng, m, 0.61, 1e-6)
    check_l2l(rng, m, 0.61, 1e-6)
    stresslets(rng, K, n) = [Stresslet(P2(randn(rng), randn(rng)), normalize(P2(randn(rng), randn(rng)))) for _ in 1:n]
    doublets(rng, K, n) = [Doublet(P2(randn(rng), randn(rng))) for _ in 1:n]
    check_m2l_all_offsets(rng, m, 0.37, 1e-6; density=stresslets)
    check_m2l_all_offsets(rng, m, 0.37, 1e-6; density=doublets)
    check_m2m(rng, m, 0.61, 1e-6; density=stresslets)
    check_l2l(rng, m, 0.61, 1e-6; density=stresslets)
end

@testset "I: square p=10, Laplace: complex densities, dual positions" begin
    # complex densities: complex transforms, one part (`rp` false); dual positions: real
    # transforms, two parts; the local's l2t over the large surface (pc = 2p ≠ p)
    K = Laplace2D()
    N = 1500
    pts = mixed_points(rng, N)
    tg = uniform_points(rng, 200)
    idx = spread_idx(N)
    m = SquareKernelIndependent(K; p=10, d=0.1)
    @test nlarge(m) != nsurface(m)
    f = FMM(m, pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    τc = randn(rng, ComplexF64, N)
    st = build_expansions(f, pts, τc)
    @test eltype(st.multipoles) == ComplexF64
    G = Gradient()
    e = max(mrd(evaluate(f, st, tg), direct(K, pts, τc, tg)),
            mrd(evaluate_at_sources(f, st)[idx], direct_self_at(K, pts, τc, idx)))
    @test e < 2e-9                                    # measured 2.0e-10
    @test mrd(evaluate(f, st, tg; output=G), direct(K, pts, τc, tg; output=G)) < 3e-8   # measured 3.2e-9
    # the threaded translations are deterministic
    @test evaluate(f, st, tg) == evaluate(f, build_expansions(f, pts, τc), tg)
    # dual positions: u(t) = Σ K(s_j + εV_j, t) τ_j
    τ = randn(rng, N)
    sd = [SVector(tdual(p[1], v[1]), tdual(p[2], v[2])) for (p, v) in zip(pts, [randn(rng, P2) for _ in 1:N])]
    sts = build_expansions(f, sd, τ)
    @test eltype(sts.multipoles) == TDual
    u, uref = evaluate(f, sts, tg), direct(K, sd, τ, tg)
    us, usref = evaluate_at_sources(f, sts)[idx], direct_self_at(K, sd, τ, idx)
    @test max(mrd(dvals(u), dvals(uref)), mrd(dvals(us), dvals(usref))) < 1.5e-9      # measured 1.5e-10
    @test max(mrd(dparts(u), dparts(uref)), mrd(dparts(us), dparts(usref))) < 5e-8    # measured 4.7e-9
end

@testset "L: square p=12, Stokes: (stokeslet, stresslet, doublet), dual positions, the :square front end" begin
    # two components: the pinned pressure row and the flux-source column of each pair;
    # with dual positions, two components times two parts in the blocked layout
    K = Stokeslet2D()
    N = 1500
    pts = mixed_points(rng, N)
    tg = uniform_points(rng, 200)
    idx = spread_idx(N)
    stk, nu, dub = [randn(rng, P2) for _ in 1:N], [normalize(randn(rng, P2)) for _ in 1:N], [randn(rng, P2) for _ in 1:N]
    τ = [(stk[i], Stresslet(stk[i], nu[i]), Doublet(dub[i])) for i in 1:N]
    m = SquareKernelIndependent(K; p=12, d=0.1)
    f = FMM(m, pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    st = build_expansions(f, pts, τ)
    err_t(out) = mrd(evaluate(f, st, tg; output=out), direct(K, pts, τ, tg; output=out))
    err_s(out) = mrd(evaluate_at_sources(f, st; output=out)[idx], direct_self_at(K, pts, τ, idx; output=out))
    # at the targets, against values of order one; at the sources, against the doublets'
    # near field in the cluster (leaves 2⁻¹² wide), which is far larger
    @test err_t(Velocity()) < 3e-6                    # measured 2.9e-7
    @test err_s(Velocity()) < 2e-11                   # measured 2.1e-12
    @test err_t(Pressure()) < 7e-5                    # measured 7.4e-6
    @test err_s(Pressure()) < 1.5e-7                  # measured 1.3e-8
    sd = [SVector(tdual(p[1], v[1]), tdual(p[2], v[2])) for (p, v) in zip(pts, [randn(rng, P2) for _ in 1:N])]
    sts = build_expansions(f, sd, τ)
    @test eltype(sts.multipoles) == TDual
    u, uref = evaluate(f, sts, tg), direct(K, sd, τ, tg)
    us, usref = evaluate_at_sources(f, sts)[idx], direct_self_at(K, sd, τ, idx)
    @test mrd(dvals(u), dvals(uref)) < 3e-6           # measured 2.9e-7
    @test mrd(dvals(us), dvals(usref)) < 2e-11        # measured 2.1e-12
    @test mrd(dparts(u), dparts(uref)) < 3e-5         # measured 3.0e-6
    @test mrd(dparts(us), dparts(usref)) < 1e-13      # measured 1.0e-14
    # through the front end
    plan = StokesFMMPlan(pts; targets=tg, method=:square, p=12, ppl=10)
    @test plan.fmm.method isa typeof(m)
    vt = Vector{P2}(undef, length(tg))
    stokes_fmm_eval!(vt, plan; stokeslets=stk, stresslets=stk, stressvecs=nu, doublets=dub)
    @test mrd(vt, direct(K, pts, τ, tg)) < 1.5e-6     # measured 1.2e-7
end

@testset "the translation error at p = 12, against the margin" begin
    # worst case: a unit charge at the near corner of the source box at offset (2, 0),
    # targets on the facing edge of the target box; the table over p and d, against the
    # circle method, is in test/extended/2d_square.jl
    K = Laplace2D()
    off = SVector(2, 0)
    cs = SVector{2,Float64}(off)
    xs = [cs + P2(-0.5, 0.5)]; τ = [1.0]
    ts = [P2(0.5, 0.5), P2(0.5, 0.0), P2(0.5, -0.5), P2(0.25, 0.5)]
    uex = direct(K, xs, τ, ts)
    function worst(m)
        ops = level_operators(m, 1.0)
        f = findfirst(==(off), far_offsets(Val(2)))
        M = multipole_of(m, ops, xs, τ, cs)
        pL = zeros(partial_local_length(m)); apply!(pL, ops.M2L[f], M)
        L = local_of(m, ops, pL)
        return maximum(abs.([l2t(m, ops, L, t) for t in ts] .- uex)) / maximum(abs.(uex))
    end
    @test worst(SquareKernelIndependent(K; p=12, d=0.1)) < 3e-9    # measured 2.7e-10
    @test worst(SquareKernelIndependent(K; p=12, d=0.05)) < 2e-9   # measured 1.8e-10
end

@testset "review: the margin range" begin
    @test_throws ArgumentError CubeKernelIndependent{3}(Laplace3D(); p=6, d=0.7)
    @test_throws ArgumentError CubeKernelIndependent{3}(Laplace3D(); p=6, d=2 / 3)
    @test CubeKernelIndependent{3}(Laplace3D(); p=6, d=0.6) isa CubeKernelIndependent
end
