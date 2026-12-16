# Measured: 15 s in a fresh session after testutils.jl (first run, 4 threads, a loaded machine).
# Scans of the harmonic methods: the Yukawa operators at κw = 5 (the series converge
# slowly relative to their own far field, the polynomial factors of k_n for κ̂r ≳ p,
# which is exponentially small against the near field, so the relative tolerances are
# looser there), the Yukawa convergence up to p = 18, and the Laplace low-rank
# translations at tol = 1e-6 against the dense ones. The main suite keeps the Yukawa
# operators at κw = 1.11 and the convergence to p = 14 (test_harmonics_yukawa.jl), and
# the low rank at tol = 1e-7 (test_harmonics.jl, R8); the radial factors are unit-tested
# there up to z = 40.
using FlexibleFMM: SphericalHarmonics, level_operators, order, PermutedM2L

let
    rng = Xoshiro(65)
    dipoles(rng, K, n) = [Dipole(randn(rng, P3)) for _ in 1:n]
    charge_dipoles(rng, K, n) = [(randn(rng), Dipole(randn(rng, P3))) for _ in 1:n]
    @testset "Yukawa operators on all 316 offsets, κw = 5" begin
        κ, w = 10.0, 0.5
        m = SphericalHarmonics(Yukawa3D(κ); p=16)
        ops = level_operators(m, w)
        @test ops.extra.κ̂ ≈ κ * w && length(ops.extra.reps) == 34 && ops.M2L[1] isa PermutedM2L
        e = check_m2l_all_offsets(rng, m, w, 2e-3)
        ed = check_m2l_all_offsets(rng, m, w, 2e-3; density=dipoles)
        @info "Yukawa harmonics p = 16, κw = $(κ * w): worst offset error charges $(round(e, sigdigits=2)), dipoles $(round(ed, sigdigits=2))"
        check_m2m(rng, m, w, 1e-6)
        check_m2m(rng, m, w, 1e-5; density=dipoles)
        check_l2l(rng, m, w, 2e-3)
        check_l2l(rng, m, w, 2e-3; density=charge_dipoles)
    end
    @testset "Yukawa convergence in p, up to p = 18" begin
        K = Yukawa3D(2.0)
        ps = (6, 10, 14, 18)
        e = [maximum(m2l_errors(Xoshiro(3), SphericalHarmonics(K; p=p), 0.5)) for p in ps]
        @info "Yukawa harmonics worst offset error vs p: " * join(["p = $p: $(round(x, sigdigits=2))" for (p, x) in zip(ps, e)], ", ")
        @test e[1] > 5e[2] > 5e[3] > 5e[4] && e[4] < 1e-4
    end
    @testset "Laplace low rank at tol = 1e-6" begin
        KH = Laplace3D()
        ed = maximum(m2l_errors(Xoshiro(77), SphericalHarmonics(KH; p=16), 0.37))
        e6 = maximum(m2l_errors(Xoshiro(77), SphericalHarmonics(KH; p=16, tol=1e-6), 0.37))
        @info "p = 16: worst offset error dense $(round(ed, sigdigits=2)), tol = 1e-6 $(round(e6, sigdigits=2))"
        @test e6 < 2ed + 1e-6
    end
end
