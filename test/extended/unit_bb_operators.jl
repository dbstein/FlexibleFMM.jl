# 59 s in a fresh session (44 s run again; 4 threads, loaded machine); main-suite coverage: test_operators_bbfmm.jl.
# Black-box operator checks moved out of the main suite (test_operators_bbfmm.jl): the
# convergence tail at p = 18, the Yukawa operators, and the compression's routes in 3D.
# What the main suite keeps of these paths: the convergence and the Laplace/Helmholtz
# operators at p = 6, 10, 14 (Yukawa takes Laplace's code path) and the 2D routes, by
# sectors and without (test_operators_bbfmm.jl); the 3D compression by the default route
# (deflated, by sectors) end to end in the 3D black-box runs (test_3d.jl).
using FlexibleFMM: BlackBox

rng = MersenneTwister(81)

@testset "convergence tail in p" begin
    e = [maximum(m2l_errors(rng, BlackBox(Laplace2D(); p=p), 0.5)) for p in (14, 18)]
    @test e[1] > 1e3 * e[2]           # measured 4.3e-10, 8.0e-14
    @test e[2] < 8e-13
end

@testset "Yukawa operators, p = 14" begin
    m = BlackBox(Yukawa2D(3.0); p=14)
    check_m2l_all_offsets(rng, m, 0.37, 5e-9)      # measured 4.9e-10
    check_m2m(rng, m, 0.61, 3e-11)                 # measured 2.9e-13
    check_l2l(rng, m, 0.61, 3e-11)                 # measured 3.0e-12
end

# The compression's routes: the same check as test_operators_bbfmm.jl's (its comment gives the bounds)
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
    @test worst < 1      # measured 0.032, 1.2e-5, 4.8e-6 for the 3D cases below (p = 4 is nearly full rank at these cutoffs)
    # the Gram route by sectors: the ranks and errors of the Gram route at a cutoff it resolves
    if secs !== nothing
        g = F._bb_compress(A, sc, 1e-6, NaN, nf; route=:gram)
        gs = F._bb_compress(A, sc, 1e-6, NaN, nf; sectors=secs, route=:gram)
        @test size(gs.U, 2) == size(g.U, 2) && size(gs.Vt, 1) == size(g.Vt, 1)
        @test err(gs) <= 1.5 * err(g) + 1e-15 && err(g) < 2e-6
    end
    return worst
end

# the 3D cases: one component (16 classes of the 316 offsets), three (the Stokeslet), complex
@testset "the compression's routes, 3D: $(name)" for (name, m, nc) in (
        ("Laplace 3D, p = 6", BlackBox{3}(Laplace3D(); p=6), 1),
        ("Stokeslet 3D, p = 4", BlackBox{3}(Stokeslet3D(); p=4), 3),
        ("Helmholtz 3D, p = 4 (complex)", BlackBox{3}(Helmholtz3D(2.0); p=4), 1))
    check_bb_routes(m, 3, nc)
end
