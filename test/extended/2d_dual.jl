# Measured 17 s in a fresh session after testutils, 14 s a second time (4 threads, load ~100). Main-suite cover: run E, test_forwarddiff.jl.
# Duals through the black box (run F): dual positions and densities, dual targets, and dual
# dipole moments, against direct sums on the same duals and against the identities a
# position derivative satisfies (a dipole FMM, the gradient output). Main-suite coverage:
# run E (test_forwarddiff.jl), the same duals through the KI method's S2M and L2T; the black
# box's S2M and L2T are generic in the element type, and its Float64 pipeline is run B
# (test_fmm_laplace.jl).
using FlexibleFMM: nlevels

rng = Xoshiro(64)

@testset "F: black box p=14, Laplace: dual positions and densities, dual targets, dual dipoles" begin
    K = Laplace2D()
    N = 1500
    pts = mixed_points(rng, N)
    τ = randn(rng, N)
    V = [randn(rng, P2) for _ in 1:N]
    w = randn(rng, N)
    tg = uniform_points(rng, 200)
    W = [randn(rng, P2) for _ in 1:200]
    idx = round.(Int, range(1, N; length=200))
    f = FMM(BlackBox(K; p=14), pts; ppl=10, bbox=(P2(0, 0), 1.0))
    @test nlevels(f) >= 8
    sd = [SVector(tdual(p[1], v[1]), tdual(p[2], v[2])) for (p, v) in zip(pts, V)]
    τd = tdual.(τ, w)
    st = build_expansions(f, sd, τd)
    @test eltype(st.multipoles) == TDual
    u, uref = evaluate(f, st, tg), direct(K, sd, τd, tg)
    us, usref = evaluate_at_sources(f, st)[idx], direct_self_at(K, sd, τd, idx)
    @test max(mrd(dvals(u), dvals(uref)), mrd(dvals(us), dvals(usref))) < 1e-10        # measured 9.6e-12
    @test max(mrd(dparts(u), dparts(uref)), mrd(dparts(us), dparts(usref))) < 2.5e-9    # measured 2.5e-10
    # d/dε Σ K(s_j + εV_j, t)(τ_j + εw_j) = the FMM of the tuples (w_j, Dipole(τ_j V_j)): the
    # same discrete operator (a dipole's moments are the interpolant's derivatives), so to rounding
    up = evaluate(f, build_expansions(f, pts, [(w[j], Dipole(τ[j] * V[j])) for j in 1:N]), tg)
    @test mrd(dparts(u), up) < 4e-14                  # measured 3.6e-15
    # targets: d/dε u(t + εW) = W·∇u
    st0 = build_expansions(f, pts, τ)
    td = [SVector(tdual(t[1], v[1]), tdual(t[2], v[2])) for (t, v) in zip(tg, W)]
    ut = evaluate(f, st0, td)
    ug = evaluate(f, st0, tg; output=Gradient())
    @test max(mrd(dparts(ut), dparts(direct(K, pts, τ, td))), mrd(dparts(ut), [dot(v, g) for (v, g) in zip(W, ug)])) < 2e-9   # measured 1.6e-10
    # dual dipole moments: the derivative in the moment is the FMM of unit dipoles
    dd = [Dipole(SVector(tdual(v[1], 1.0), tdual(v[2], 0.0))) for v in V]
    udd = evaluate(f, build_expansions(f, pts, dd), tg)
    @test eltype(udd) == TDual
    @test mrd(dparts(udd), evaluate(f, build_expansions(f, pts, fill(Dipole(P2(1, 0)), N)), tg)) < 3e-15   # measured 2.4e-16: linear in the moment
end
