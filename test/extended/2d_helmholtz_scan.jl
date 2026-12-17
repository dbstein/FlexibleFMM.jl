# Measured 16 s in a fresh session after testutils, 9 s a second time (4 threads, load ~35; 150 s at load 250). Main-suite cover: run C, test_fmm_complex.jl.
# The 2D Helmholtz KI FMM over the wavenumber, reported for k·W up to 30 and asserted at
# k·W ≤ 10, the low-frequency regime the method is built for. Main-suite coverage: run C
# (test_fmm_complex.jl) asserts k·W = 10 at nequiv = 60 against direct sums.
rng = Xoshiro(62)

@testset "Helmholtz wavenumber scan (reported, asserted only at k·W ≤ 10)" begin
    N = 3000
    pts = uniform_points(rng, N)
    τ = randn(rng, N)
    targets = uniform_points(rng, 300)
    rows = String[]
    for k in (2.0, 5.0, 10.0, 15.0, 20.0, 30.0)
        K = Helmholtz2D(k)
        uex = direct(K, pts, τ, targets)
        errs = Float64[]
        for n in (60, 100)
            f = FMM(KernelIndependent(K; nequiv=n), pts; ppl=40, bbox=(P2(0, 0), 1.0))
            st = build_expansions(f, pts, τ)
            push!(errs, mrd(evaluate(f, st, targets), uex))
        end
        push!(rows, "k·W = $(k): nequiv 60 → $(errs[1]), nequiv 100 → $(errs[2])")
        if k <= 10
            @test errs[1] < 3e-13                     # measured 2.8e-14 at most
            @test errs[2] < 8e-14                     # measured 7.6e-15 at most
        end
    end
    @info "Helmholtz KIFMM error vs wavenumber on the unit box\n" * join(rows, "\n")
end
