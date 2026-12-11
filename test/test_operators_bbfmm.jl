# Black-box operators in isolation, through the same checks as the kernel-independent
# ones. Chebyshev interpolation of the kernel converges geometrically in p; the
# nearest interaction-list box is the hardest.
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

@testset "M2L on all 40 offsets: $(name)" for (name, K) in (
        ("Laplace", Laplace2D()),
        ("Laplace dipole test (non-symmetric)", LaplaceDipoleTest(0.7)),
        ("Yukawa", Yukawa2D(3.0)),
        ("Helmholtz", Helmholtz2D(4.0)))
    check_m2l_all_offsets(rng, BlackBox(K; p=14), 0.37, 1e-7)
end

@testset "convergence in p" begin
    e = [maximum(m2l_errors(rng, BlackBox(Laplace2D(); p=p), 0.5)) for p in (6, 10, 14, 18)]
    @test e[1] > 10e[2] > 10e[3] > 10e[4]
    @test e[4] < 1e-10
end

@testset "M2M and L2L: $(name)" for (name, K) in (("Laplace", Laplace2D()),
        ("non-symmetric", LaplaceDipoleTest(0.4)), ("Helmholtz", Helmholtz2D(3.0)))
    m = BlackBox(K; p=14)
    check_m2m(rng, m, 0.61, 1e-7)
    check_l2l(rng, m, 0.61, 1e-7)
end

@testset "allocation-free bodies" begin
    # the black box translates through its own `m2l_level!` (compressed or by class);
    # `apply!` of one offset's translation is the checks' and allocates
    for K in (Laplace2D(), Helmholtz2D(2.0))
        check_allocation_free(rng, BlackBox(K; p=10), 0.3; m2l=false)
    end
end

# The compression's routes below a cutoff of 1e-8 (`_bb_compress`): the deflated Gram, by the reflections' sectors
# where the kernel is covariant, against the QR of the stacked forms, which resolves the singular values to
# rounding. The ranks within 2 (a singular value at the cutoff goes either way: at 1e-11, 214 against 215 for
# Laplace 3D p = 6, 82 against 83 for the 2D Stokeslet p = 10), and the compressed translations' error (the
# largest |M2L_f − U·C_f·Vᴴ| over the far offsets, of the largest entry) below the cutoff and within 3 times the
# QR route's (measured up to 2.3 times, at 1e-11).
@testset "the compression's routes: $(name)" for (name, m, D, nc) in (
        ("Laplace 3D, p = 6", BlackBox{3}(Laplace3D(); p=6), 3, 1),
        ("Stokeslet 3D, p = 4", BlackBox{3}(Stokeslet3D(); p=4), 3, 3),
        ("Helmholtz 3D, p = 4 (complex)", BlackBox{3}(Helmholtz3D(2.0); p=4), 3, 1),
        ("Laplace 2D, p = 14", BlackBox(Laplace2D(); p=14), 2, 1),
        ("Stokeslet 2D, p = 10", BlackBox(Stokeslet2D(); p=10), 2, 2),
        ("non-symmetric 2D, p = 10 (no classes)", BlackBox(LaplaceDipoleTest(0.7); p=10), 2, 1))
    F = FlexibleFMM
    A, sc = F._bb_forms(m, 0.5)
    nf = length(F.far_offsets(Val(D)))
    secs = sc === nothing ? nothing : F._bb_sectors(Val(D), F.order(m), nc)
    if secs !== nothing
        @test sort(reduce(vcat, secs)) == 1:size(A[1], 1)
    end
    function err(c)
        e = 0.0; big = 0.0
        for f in 1:nf
            a = F._bb_dense(A, sc, f)
            e = max(e, maximum(abs, a - c.U * c.C[:, :, f] * c.Vt)); big = max(big, maximum(abs, a))
        end
        return e / big
    end
    for tol in (1e-9, 1e-11)
        q = F._bb_compress(A, sc, tol, NaN, nf; route=:qr)
        for s in unique((secs, nothing))
            d = F._bb_compress(A, sc, tol, NaN, nf; sectors=s, route=:deflated)
            @test abs(size(d.U, 2) - size(q.U, 2)) <= 2 && abs(size(d.Vt, 1) - size(q.Vt, 1)) <= 2
            @test err(d) <= 3 * err(q) + 1e-15 && err(d) < tol
            @test d.U' * d.U ≈ I && d.Vt * d.Vt' ≈ I
        end
    end
    # the Gram route by sectors: the ranks and errors of the Gram route at a cutoff it resolves
    if secs !== nothing
        g = F._bb_compress(A, sc, 1e-6, NaN, nf; route=:gram)
        gs = F._bb_compress(A, sc, 1e-6, NaN, nf; sectors=secs, route=:gram)
        @test size(gs.U, 2) == size(g.U, 2) && size(gs.Vt, 1) == size(g.Vt, 1)
        @test err(gs) <= 1.5 * err(g) + 1e-15
    end
end
