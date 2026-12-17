# Black-box operators in isolation, through the same checks as the kernel-independent
# ones. Chebyshev interpolation of the kernel converges geometrically in p; the
# nearest interaction-list box is the hardest. The order p is a type parameter
# (`BlackBox{D,K,P,C}`), so each p compiles the operators anew: p = 14, the suite's 2D
# order, for the accuracy checks, and p = 6 and 10 besides for the convergence (the routes
# below take p = 10 too, but compile only the forms and the compression).
using FlexibleFMM: BlackBox, level_operators, tensor_vandermonde, chebyshev_tensor_nodes,
    chebyshev_vandermonde_inverse, order

rng = MersenneTwister(8)

@testset "tensor Vandermonde" begin
    p = 5
    nodes = chebyshev_tensor_nodes(Val(2), p)
    V = tensor_vandermonde(nodes, p)
    VI = kron(chebyshev_vandermonde_inverse(p), chebyshev_vandermonde_inverse(p))
    @test norm(VI * V - I) < 1e-12
    @test order(BlackBox(Laplace2D(); p=7)) == 7
    @test_throws ArgumentError BlackBox(Laplace2D(); p=1)
end

# Laplace: compressed from its symmetry classes' forms, by sectors; the dipole test kernel:
# no classes (not covariant); Helmholtz: complex. Yukawa takes Laplace's path. Measured here
# 3.7e-10, 1.7e-9, 2.2e-11 (up to 3.7e-10, 3.2e-9, 1.0e-10 over three other seeds).
@testset "M2L on all 40 offsets: $(name)" for (name, K, tol) in (
        ("Laplace", Laplace2D(), 4e-9),
        ("Laplace dipole test (non-symmetric)", LaplaceDipoleTest(0.7), 3e-8),
        ("Helmholtz", Helmholtz2D(4.0), 1e-9))
    check_m2l_all_offsets(rng, BlackBox(K; p=14), 0.37, tol)
end

# geometric: measured 9.7e-5, 4.9e-8, 1.3e-10 (over three other seeds ratios of 440 or
# more, then 500 or more, and up to 2.4e-10 at p = 14)
@testset "convergence in p" begin
    e = [maximum(m2l_errors(rng, BlackBox(Laplace2D(); p=p), 0.5)) for p in (6, 10, 14)]
    @test e[1] > 100e[2] > 1e4 * e[3]
    @test e[3] < 2e-9
end

# M2M and L2L are pure interpolation, independent of the kernel but for its components
# and element type (`level_operators`): real and complex. Measured (M2M, L2L) 5.3e-14,
# 8.3e-14; 4.1e-14, 6.1e-14 (up to 3.6e-13 and 5.1e-13 over three other seeds; the L2L
# check includes a far translation's error)
@testset "M2M and L2L: $(name)" for (name, K, tol) in (("Laplace", Laplace2D(), 4e-12), ("Helmholtz", Helmholtz2D(3.0), 5e-12))
    m = BlackBox(K; p=14)
    check_m2m(rng, m, 0.61, tol)
    check_l2l(rng, m, 0.61, tol)
end

@testset "allocation-free bodies" begin
    # the black box translates through its own `m2l_level!` (compressed or by class);
    # `apply!` of one offset's translation is the checks' and allocates
    for K in (Laplace2D(), Helmholtz2D(2.0))
        check_allocation_free(rng, BlackBox(K; p=14), 0.3; m2l=false)
    end
end

# The compression's routes below a cutoff of 1e-8 (`_bb_compress`): the deflated Gram, by the reflections' sectors
# where the kernel is covariant, and without, against the QR of the stacked forms, which resolves the singular
# values to rounding. The cutoff is relative to the largest singular value σ₁ of the stacked forms, and each side's
# truncation leaves at most tol·σ₁ of the stack, so an offset's error |M2L_f − U·C_f·Vᴴ| is at most 2·tol·σ₁ in
# norm, and in its largest entry. The ranks agree within 2 (a singular value at the cutoff goes either way: at
# 1e-11, 42 against 41 for Laplace 2D p = 14 without sectors). The largest entry of the deflated route's error was
# up to 3.4 times the QR route's (Laplace 2D p = 14 without sectors, the Stokeslet 2D p = 10 with them, at 1e-11),
# while their errors in norm agree within 1.3 times: the routes' errors are alike, but their largest entries are not
# comparable, so the routes are each held to the cutoff instead.
function check_bb_routes(m, D, nc; tols=(1e-9, 1e-11))
    F = FlexibleFMM
    A, sc = F._bb_forms(m, 0.5)
    nf = length(F.far_offsets(Val(D)))
    secs = sc === nothing ? nothing : F._bb_sectors(Val(D), F.order(m), nc)
    if secs !== nothing
        @test sort(reduce(vcat, secs)) == 1:size(A[1], 1)
    end
    σ1 = opnorm(reduce(hcat, (F._bb_dense(A, sc, f) for f in 1:nf)))
    err(c) = maximum(f -> maximum(abs, F._bb_dense(A, sc, f) - c.U * c.C[:, :, f] * c.Vt), 1:nf) / σ1
    worst = 0.0          # the largest error over the cutoffs and routes, relative to its bound 2·tol
    nbad = 0             # ranks more than 2 from the QR route's, or bases not orthonormal
    for tol in tols
        q = F._bb_compress(A, sc, tol, NaN, nf; route=:qr)
        worst = max(worst, err(q) / 2tol)
        for s in unique((secs, nothing))
            d = F._bb_compress(A, sc, tol, NaN, nf; sectors=s, route=:deflated)
            nbad += !(abs(size(d.U, 2) - size(q.U, 2)) <= 2 && abs(size(d.Vt, 1) - size(q.Vt, 1)) <= 2)
            nbad += !(d.U' * d.U ≈ I && d.Vt * d.Vt' ≈ I)
            worst = max(worst, err(d) / 2tol)
        end
    end
    @test nbad == 0
    @test worst < 1      # measured 0.098, 0.065, 0.13, 0.041 for the 2D cases below
    # the Gram route by sectors: the ranks and errors of the Gram route at a cutoff it resolves
    if secs !== nothing
        g = F._bb_compress(A, sc, 1e-6, NaN, nf; route=:gram)
        gs = F._bb_compress(A, sc, 1e-6, NaN, nf; sectors=secs, route=:gram)
        @test size(gs.U, 2) == size(g.U, 2) && size(gs.Vt, 1) == size(g.Vt, 1)
        @test err(gs) <= 1.5 * err(g) + 1e-15 && err(g) < 2e-6
    end
    return worst
end

# 2D here (the 3D routes are in test/extended/unit_bb_operators.jl): one component and
# two (the Stokeslet's sectors mix the components' parities), complex (`herk`), and a
# kernel with no classes (no sectors)
@testset "the compression's routes: $(name)" for (name, m, nc) in (
        ("Laplace 2D, p = 14", BlackBox(Laplace2D(); p=14), 1),
        ("Stokeslet 2D, p = 10", BlackBox(Stokeslet2D(); p=10), 2),
        ("Helmholtz 2D, p = 10 (complex)", BlackBox(Helmholtz2D(2.0); p=10), 1),
        ("non-symmetric 2D, p = 10 (no classes)", BlackBox(LaplaceDipoleTest(0.7); p=10), 1))
    check_bb_routes(m, 2, nc)
end
