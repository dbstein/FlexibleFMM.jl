# The Yukawa harmonic method: the radial factors against SpecialFunctions, the
# generating identity, the operators by projection on all 316 offsets, convergence in
# p and the Laplace limit, the derivatives of the local expansion, and the FMM end to
# end (R14: p = 8; charges, and charges with dipoles; potential and gradient; a dual
# target at a leaf center). The operators at κw = 5, p = 18 and dual positions are in
# extended/3d_harmonics_scans.jl and extended/3d_harmonics_dual_float32.jl.
using FlexibleFMM: SphericalHarmonics, _yukawa_u!, _yukawa_v!, _radial_weights, _sphere_quadrature, level_operators, order,
    LowRankM2L, PermutedM2L, l2t, nlevels
using SpecialFunctions: besseli, besselk

rng = Xoshiro(52)
charge_dipoles_y(rng, K, n) = [(randn(rng), Dipole(randn(rng, P3))) for _ in 1:n]

@testset "radial factors" begin
    dfact(n) = prod(1:2:2n-1; init=1.0)                      # (2n−1)!!, 1 for n ≤ 0
    e = 0.0
    for z in (1e-6, 0.03, 0.7, 2.5, 9.0, 40.0)
        u = zeros(21); v = zeros(21)
        _yukawa_u!(u, z^2, 20); _yukawa_v!(v, z, 20)
        for n in 0:20
            i_n = sqrt(π / (2z)) * besseli(n + 0.5, z)
            k_n = sqrt(π / (2z)) * besselk(n + 0.5, z)
            ui = dfact(n + 1) * i_n / z^n; vk = (2 / π) * z^(n + 1) * k_n / dfact(n)
            e = max(e, abs(u[n+1] - ui) / ui, abs(v[n+1] - vk) / vk)
        end
    end
    @test e < 3.1e-13                                                      # measured 3.1e-14
    # the per-point immutable weights are the vector recurrence, bitwise, in both branches,
    # through a dual and in Float32; zero above nmax
    @test all(Iterators.product((1e-12, 0.03^2, 0.7^2, 2.5^2, 9.0^2, 40.0^2), (0, 5, 20, 63))) do (z2, nmax)
        u = zeros(nmax + 1); _yukawa_u!(u, z2, nmax)
        w = _radial_weights(z2, nmax)
        w[1:nmax+1] == u && all(iszero, w[nmax+2:end])
    end
    @test_throws ArgumentError _radial_weights(1.0, 64)
    z2d = tdual(0.7^2, 1.0)
    ud = zeros(typeof(z2d), 21); _yukawa_u!(ud, z2d, 20)
    @test _radial_weights(z2d, 20)[1:21] == ud
    uf = zeros(Float32, 21); _yukawa_u!(uf, 0.49f0, 20)
    @test _radial_weights(0.49f0, 20)[1:21] == uf
    # the generating identity e^{−κr}/r = Σ_n u_n(κ r_<) v_n(κ r_>) (2n+1) P_n(cos γ)... through the harmonics:
    # the expansion in regular × irregular real bases matches the kernel
    κ = 2.0; x = P3(0.6, -0.5, 0.8); y = P3(0.1, 0.2, -0.05)
    p = 30
    tb = FlexibleFMM.harmonic_tables(p, Float64)
    br = zeros((p + 1)^2); bi = zeros((p + 1)^2); u = zeros(p + 1); v = zeros(p + 1)
    FlexibleFMM._yukawa_regular!(br, y, κ, p, tb, u)
    FlexibleFMM._yukawa_irregular!(bi, x, κ, p, tb, v)
    # Σ_j conj R_j(y) I_j(x) with the real bases: the regular one is {R⁰, 2Re R, 2Im R}, the irregular
    # {I⁰, 2Re I, −2Im I}, and 2 Re(conj(R) I) = 2(Re R Re I + Im R Im I): the pairs' products are halved
    # and the imaginary ones enter with the irregular basis' sign undone
    s = 0.0
    for n in 0:p
        s += br[n*n+1] * bi[n*n+1]
        for m in 1:n
            s += (br[n*n+2m] * bi[n*n+2m] - br[n*n+2m+1] * bi[n*n+2m+1]) / 2
        end
    end
    e = abs(s - exp(-κ * norm(x - y)) / norm(x - y)) / (exp(-κ * norm(x - y)) / norm(x - y))
    @test e < 7.5e-15                                                      # measured 7.5e-16
    pts, wts = _sphere_quadrature(8)
    @test sum(wts) ≈ 4π && all(abs(norm(x) - 1) < 1e-14 for x in pts)
    @test_throws ArgumentError SphericalHarmonics(Yukawa3D(1.0); p=61)
end

@testset "operators on all 316 offsets, κw = 1.11, p = 16" begin
    κ, w = 3.0, 0.37
    K = Yukawa3D(κ)
    m = SphericalHarmonics(K; p=16)
    @test order(m) == 16 && m isa SphericalHarmonics{<:Yukawa3D}
    ops = ops_at(m, w)
    @test ops.extra.κ̂ ≈ κ * w && length(ops.extra.reps) == 34 && ops.M2L[1] isa PermutedM2L
    check_m2l_all_offsets(rng, m, w, 7.8e-5)                               # measured 7.8e-6
    check_m2l_all_offsets(rng, m, w, 6.4e-4; density=charge_dipoles_y)        # measured 6.4e-5
    check_m2m(rng, m, w, 6e-8; density=charge_dipoles_y)                   # measured 6.0e-9
    check_l2l(rng, m, w, 5.3e-8; density=charge_dipoles_y)                 # measured 5.3e-9
    check_allocation_free(rng, m, w; m2l=false)
end

@testset "convergence in p and the Laplace limit" begin
    K = Yukawa3D(2.0)
    e = [maximum(m2l_errors(Xoshiro(3), SphericalHarmonics(K; p=p), 0.5)) for p in (6, 10, 14)]
    @test e[1] > 5e[2] > 5e[3] && e[3] < 1.7e-4                            # measured 1.6e-2, 5.2e-4, 1.7e-5
    # a tiny κ reproduces the Laplace operators (the kernels themselves differ by κr ≈ 5e-11·|o|)
    oy = level_operators(SphericalHarmonics(Yukawa3D(1e-10); p=8), 0.5)
    ol = level_operators(SphericalHarmonics(Laplace3D(); p=8), 0.5)
    e = max(maximum(abs, oy.M2M .- ol.M2M) / maximum(abs, ol.M2M), maximum(abs, oy.L2L .- ol.L2L) / maximum(abs, ol.L2L),
            maximum(maximum(abs, oy.extra.reps[c].A .- ol.extra.reps[c].A) / maximum(abs, ol.extra.reps[c].A) for c in 1:34))
    @test e < 2.6e-9                                                       # measured 2.6e-10
    # low rank
    ml = SphericalHarmonics(K; p=12, tol=1e-8)
    @test level_operators(ml, 0.5).M2L[1] isa PermutedM2L{LowRankM2L{Float64}}
end

@testset "FMM end to end (R14)" begin
    K = Yukawa3D(4.0)
    m = SphericalHarmonics(K; p=8)
    N = 1500
    pts = mixed_points3(rng, N)
    idx = 1:(N ÷ 200):N
    tg = uniform_points3(rng, 200)
    f = FMM(m, pts; ppl=40, bbox=(P3(0, 0, 0), 1.0))
    @test nlevels(f) >= 5 && any(f.tree.ghost)
    @test length(f.cache) == nlevels(f)                       # one operator set per width
    τ = randn(rng, N)
    st = build_expansions(f, pts, τ)
    es = mrd(evaluate_at_sources(f, st)[idx], direct_self_at(K, pts, τ, idx))
    et = mrd(evaluate(f, st, tg), direct(K, pts, τ, tg))
    eg = mrd(evaluate(f, st, tg; output=Gradient()), direct(K, pts, τ, tg; output=Gradient()))
    τd = charge_dipoles_y(rng, K, N)
    std = build_expansions(f, pts, τd)
    esd = mrd(evaluate_at_sources(f, std)[idx], direct_self_at(K, pts, τd, idx))
    etd = mrd(evaluate(f, std, tg), direct(K, pts, τd, tg))
    egd = mrd(evaluate(f, std, tg; output=Gradient()), direct(K, pts, τd, tg; output=Gradient()))
    @test es < 5.2e-5 && et < 2.2e-4 && eg < 1.1e-4                        # measured 5.2e-6, 2.2e-5, 1.1e-5
    @test esd < 6.3e-4 && etd < 6.1e-5 && egd < 1e-5                       # measured 6.3e-5, 6.1e-6, 1.0e-6
    @test_throws ArgumentError DevicePlan(f)
    # the derivatives of a leaf's local expansion: the gradient output against automatic
    # differentiation of the potential, at the center (no |x̂| in the way) and away from it
    i = findfirst(f.tree.leaf)
    c = FlexibleFMM.center(f.tree, i)
    ops = f.ops[f.tree.level[i]]
    L = randn(rng, 81)
    e = 0.0
    for x in (P3(0, 0, 0), P3(0.3, -0.2, 0.25) * FlexibleFMM.width(f.tree, f.tree.level[i]))
        g = ForwardDiff.gradient(y -> l2t(m, ops, L, y), x)
        @test all(isfinite, g) && all(isfinite, ForwardDiff.jacobian(y -> l2t(m, ops, L, y, Gradient()), x))
        e = max(e, norm(g - l2t(m, ops, L, x, Gradient())) / norm(g))
    end
    # through the public API: a target at a leaf center with dual coordinates
    u = evaluate(f, st, [tdual.(c, P3(1, 0, 0))])
    @test isfinite(ForwardDiff.value(u[1])) && isfinite(ForwardDiff.partials(u[1], 1))
    gc = evaluate(f, st, [c]; output=Gradient())[1][1]
    e = max(e, abs(ForwardDiff.partials(u[1], 1) - gc) / abs(gc))
    @test e < 2.4e-15                                                      # measured 2.4e-16
end
