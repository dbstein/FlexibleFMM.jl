# Determinism of the threaded passes and allocation-free hot bodies; the bookkeeping of the BLAS holds
# (`@_threads blas`). The threaded results are compared bitwise with the serial bodies: with one thread they are
# the serial bodies, so this file checks the threads only when run with several, as the clean run does (all cores).
using FlexibleFMM: evaluate_target, locate, nnodes, nlevels, s2m!, l2t, apply!, expansion_length,
    operator_eltype, center, bucket_by_node, _evaluate_runs!, _evaluate_targets4,
    @_threads, @_blas_scope, _blas_threads, _blas_hold, _blas_release, _blas_cell

rng = MersenneTwister(10)

@testset "threaded results are bitwise reproducible and equal the serial bodies" begin
    N = 1500
    τ = randn(rng, N)
    # 2D real potentials go four targets at a time, complex ones (the black box's Helmholtz,
    # at the suite's 2D order) one at a time; the 3D Laplace potential takes a leaf's
    # targets four at a time in a vectorised loop
    for (m, pts, targets, o) in ((KernelIndependent(Laplace2D(); nequiv=40), mixed_points(rng, N), uniform_points(rng, 600), P2(0, 0)),
                                 (BlackBox(Helmholtz2D(3.0); p=14), mixed_points(rng, N), uniform_points(rng, 600), P2(0, 0)),
                                 (CubeKernelIndependent{3}(Laplace3D(); p=4), mixed_points3(rng, N), uniform_points3(rng, 600), P3(0, 0, 0)))
        f = FMM(m, pts; ppl=30, bbox=(o, 1.0))
        @test nlevels(f) >= 4
        st = build_expansions(f, pts, τ)
        st2 = build_expansions(f, pts, τ)
        @test st.multipoles == st2.multipoles && st.locals == st2.locals
        u1 = evaluate(f, st, targets)
        u2 = evaluate(f, st, targets)
        @test u1 == u2
        # the serial body over all the targets at once: the threads' chunks change nothing
        nodes = locate(f.tree, targets)
        order, _ = bucket_by_node(nodes, nnodes(f.tree))
        u4 = similar(u1)
        _evaluate_runs!(u4, f, st, targets, nodes, order, Base.OneTo(length(targets)), 1:length(targets), 0, false, Potential())
        @test u1 == u4
        # target by target: the same sums, associated otherwise four at a time
        u3 = [evaluate_target(f, st, targets[j], nodes[j], 0) for j in eachindex(targets)]
        @test u1 ≈ u3 rtol = 1e-13
        s1 = evaluate_at_sources(f, st)
        tree = f.tree
        s4 = similar(s1)
        _evaluate_runs!(s4, f, st, st.sources[1], tree.gpoint_node[1], Base.OneTo(N), tree.gperm[1], 1:N, 1, true, Potential())
        @test s1 == s4
        s3 = similar(s1)
        for j in 1:N
            s3[tree.perm[j]] = evaluate_target(f, st, st.sources[1][j], tree.point_node[j], j)
        end
        @test s1 ≈ s3 rtol = 1e-13
    end
end

@testset "allocation-free per-target and per-leaf bodies" begin
    N = 600
    pts = uniform_points(rng, N)
    τ = randn(rng, N)
    for m in (KernelIndependent(Laplace2D(); nequiv=40), BlackBox(Laplace2D(); p=14),
              KernelIndependent(Helmholtz2D(3.0); nequiv=40))
        f = FMM(m, pts; ppl=30, bbox=(P2(0, 0), 1.0))
        st = build_expansions(f, pts, τ)
        x = P2(0.37, 0.61)
        i = locate(f.tree, x)
        evaluate_target(f, st, x, i, 0)
        @test @allocated(evaluate_target(f, st, x, i, 0)) == 0
        x4 = (x, P2(0.36, 0.6), P2(0.38, 0.62), P2(0.37, 0.6))
        u4 = _evaluate_targets4(f, st, x4, i, 0, (0, 0, 0, 0), Potential())
        @test @allocated(_evaluate_targets4(f, st, x4, i, 0, (0, 0, 0, 0), Potential())) == 0
        @test all(map((a, xa) -> isapprox(a, evaluate_target(f, st, xa, i, 0); rtol=1e-13), u4, x4))
        node = f.s2m_nodes[end][1]
        r = f.tree.points[node]
        col = zeros(eltype(st.multipoles), expansion_length(m))
        xs = view(st.sources[1], r); ts = view(st.τ[1], r); c = center(f.tree, node)
        s2m!(col, m, f.ops[end], xs, ts, c)
        @test @allocated(s2m!(col, m, f.ops[end], xs, ts, c)) == 0
    end
end

@testset "BLAS's count of threads: asked once an operation, kept in step by the holds" begin
    n0 = BLAS.get_num_threads()
    nb = max(n0, 2)
    BLAS.set_num_threads(nb)
    try
        @test _blas_cell() === nothing && _blas_threads() == nb
        @_blas_scope begin
            c = _blas_cell()                                    # none on one thread (`@_blas_scope`)
            @test (c === nothing) == (!isdefined(Base, :ScopedValues) || Threads.nthreads() == 1)
            if c !== nothing
                @test (@atomic c.n) == 0                        # not asked yet
                @test _blas_threads() == nb && (@atomic c.n) == nb
                BLAS.set_num_threads(1)                         # not through a hold: the operation keeps its count
                @test _blas_threads() == nb
                BLAS.set_num_threads(nb)
            end
            seen = zeros(Int, 4 * Threads.nthreads())
            if Threads.nthreads() == 1                          # one Julia thread: no hold, BLAS keeps its threads
                @test _blas_hold() == 1 && BLAS.get_num_threads() == nb
                @_threads blas for i in eachindex(seen)
                    seen[i] = BLAS.get_num_threads()
                end
                @test all(==(nb), seen)
            else
                n = _blas_hold()
                @test n == nb && BLAS.get_num_threads() == 1 && _blas_threads() == 1
                @test _blas_hold() == 1                         # a hold inside a hold changes nothing
                Threads.@threads for i in eachindex(seen)       # the loop's tasks and a scope inside share the count
                    seen[i] = _blas_threads()
                end
                @test all(==(1), seen)
                @_blas_scope @test _blas_cell() === c && _blas_threads() == 1
                _blas_release(n)
                @test BLAS.get_num_threads() == nb && _blas_threads() == nb
                @_threads blas for i in eachindex(seen)
                    seen[i] = _blas_threads()
                end
                @test all(==(1), seen) && BLAS.get_num_threads() == nb && _blas_threads() == nb
            end
            @_threads for i in eachindex(seen)                  # no hold without `blas`
                seen[i] = BLAS.get_num_threads()
            end
            @test all(==(nb), seen)
            @test_throws Exception @_threads blas for i in eachindex(seen)
                error("a failing loop")
            end
            @test BLAS.get_num_threads() == nb && _blas_threads() == nb
        end
        @test _blas_cell() === nothing && BLAS.get_num_threads() == nb
    finally
        BLAS.set_num_threads(n0)
    end
end
