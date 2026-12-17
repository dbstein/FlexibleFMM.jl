# Measured 35 s (4 threads, load 13, after testutils), before the black box's plan; with it, 179 s first run on 96
# threads of a Genoa node. The path is covered in the main suite by test_plan.jl, the set named below.
# The planner at every order, Laplace: its promise on the host at 1e-4 and 1e-6 and on the CPU's device
# in Float32 at 1e-4; the solves over every order (the default `orders`); BoxCode's `plan` at orders 8 and 9; the black
# box planned alone at 1e-6, and among both methods, on every order. The main
# suite plans at orders 6 and 7 (test_plan.jl: "the planner"); the Stokeslet's plans are in boxcode_planner_stokes.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_plan.jl"); skip=(:PLAN_NT_L6, :PLAN_NT_S6))

@testset "extended: the planner at every order" begin
    bb = (P3(0, 0, 0), 1.0)
    K = Laplace3D()
    f = gauss_f
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        _register_wisdom!(session_copy("host", nothing, Float64))
        _register_wisdom!(session_copy("MetalBackend", identity, Float32))
        # the promise on the host, every order and basis
        for tol in (1e-4, 1e-6)
            pl = plan_boxcode(K, f; bbox=bb, tol=tol)
            @test pl.predicted.error <= tol && pl.candidates[1] == pl.predicted && issorted(pl.candidates; by=x -> x.cost)
            bc = BoxCode(pl)
            @test (bc.order, bc.degree, bc.fmm.method.p, length(bc.leaves)) == (pl.order, pl.degree, pl.p, pl.predicted.leaves)
            Y = offnode(bc)
            @test maximum(abs, evaluate(bc, volume_potential(bc), Y) .- gauss_u.(Y)) <= tol * bc.scale
        end
        # on the CPU's device in Float32, every order
        tol = 1e-4
        pd = plan_boxcode(K, f; bbox=bb, tol=tol, device=identity, eltype=Float32)
        @test pd.predicted.error <= tol && pd.eltype === Float32 && pd.p <= 8
        bd = BoxCode(pd)
        d = DeviceBoxCode(pd)
        u32 = similar(bd.density, Float32)
        volume_potential!(u32, d, Float32.(bd.density))
        Y = offnode(bd)
        @test maximum(abs, evaluate(bd, Float64.(u32), Y) .- gauss_u.(Y)) <= tol * bd.scale
        # the solves over every order: the wisdom of test_plan.jl's, builds free at order 6 and 1000 s at 16
        umax = 1.05
        cheap = BoxWisdom(_session_key(nothing, Float64)..., Dict{String,String}(), coefs(),
                          [(6, nothing), (16, nothing), (6, 8), (16, 18)],
                          [coefs("near" => [0.0, 0.0], "dens" => [0.0, 1e-3], "tables" => [t], "build" => [0.0],
                                 (n === nothing ? () : ("values" => [0.0, 0.0],))...) for (t, n) in ((0.0, nothing), (1e3, nothing), (0.0, 8), (1e3, 18))],
                          [4, 6, 8, 10, 12, 14],
                          [coefs("s2m" => [0.0, 0.0], "l2t" => [0.0, 0.0], "m2m" => [0.0, 0.0], "down" => [0.0, 0.0, 0.0]) for _ in 1:6])
        _register_wisdom!(cheap)
        p1 = plan_boxcode(K, f; bbox=bb, tol=1e-6, solves=1, umax=umax)
        pinf = plan_boxcode(K, f; bbox=bb, tol=1e-6, umax=umax)
        @test p1.order == 6 && pinf.order > 8 && pinf.predicted.leaves < p1.predicted.leaves
        _register_wisdom!(session_copy("host", nothing, Float64))
        # BoxCode's `plan` at orders 8 and 9
        ps = plan_boxcode(K, f; bbox=bb, tol=1e-5, orders=[8, 9])
        a = BoxCode(K, f; bbox=bb, tol=1e-5, plan=:estimate, orders=[8, 9])
        b = BoxCode(ps)
        @test a.fmm.tree.cell == b.fmm.tree.cell && a.density == b.density && (a.order, a.degree) == (b.order, b.degree)
        @test volume_potential(a) ≈ volume_potential(b) rtol = 1e-13
        @test BoxCode(K, f; bbox=bb, plan=ps).fmm.tree.cell == b.fmm.tree.cell
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end

# The black box planned alone at 1e-6 (the main suite's at 1e-4, on orders 6 and 7), on every order, within tol off
# the nodes; among both methods on every order. Its costs: the cube's at the even p above, its build 0.5 s, at the
# cutoffs 1e-3 and 1e-10 (test_plan.jl's)
@testset "extended: the black box's plan at 1e-6" begin
    bb = (P3(0, 0, 0), 1.0)
    K = Laplace3D()
    f = gauss_f
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        w = session_copy("host", nothing, Float64)
        bbs = [(p, c) for p in 4:12 for c in (1e-3, 1e-10)]
        _register_wisdom!(FlexibleFMM._with_bb(w, bbs, [merge(copy(FlexibleFMM._p_costs(w, 2cld(p, 2))), coefs("build" => [0.5]))
                                                        for (p, _) in bbs]))
        tol = 1e-6
        pb = plan_boxcode(K, f; bbox=bb, tol=tol, methods=[:bb])
        x = pb.predicted
        @test pb.method === :bb && x.error <= tol && all(c -> c.method === :bb, pb.candidates)
        @test any(θ -> pb.cut ≈ _bb_plan_cut(tol, x.umax_over_S, K, θ), _BB_PLAN_SHARES) && x.cut == pb.cut
        @test x.error ≈ _predicted_error(pb.order, pb.degree, x.η, pb.p, x.umax_over_S, Float64; kernel=K, method=:bb, cut=pb.cut)
        bc = BoxCode(pb)
        @test bc.fmm.method isa BlackBox && bc.fmm.method.floor == pb.cut && FlexibleFMM.order(bc.fmm.method) == pb.p
        @test (bc.order, bc.degree, length(bc.leaves)) == (pb.order, pb.degree, x.leaves)
        Y = offnode(bc)
        @test maximum(abs, evaluate(bc, volume_potential(bc), Y) .- gauss_u.(Y)) <= tol * bc.scale   # measured 0.24·tol·scale
        pboth = plan_boxcode(K, f; bbox=bb, tol=tol, umax=pb.umax)
        @test Set(c.method for c in pboth.candidates) == Set([:cube, :bb])
        @test pboth.predicted.cost <= minimum(c -> c.cost, pboth.candidates) * (1 + 1e-12)
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end
