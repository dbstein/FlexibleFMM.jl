# Measured 11 s (4 threads, load 6, after testutils); the path is covered in the main suite by test_boxcode.jl, the set named below.
# The 2D Stokeslet's sweep: every method at every tolerance. The main suite runs the circles at 1e-6
# (test_boxcode.jl: "2D Stokes: a tolerance in, that accuracy out; …").
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_boxcode.jl"); skip=(:BX_L2, :BX_L3))

@testset "extended: 2D Stokes, a tolerance in, that accuracy out: $(nameof(M))" for M in (KernelIndependent, SquareKernelIndependent, BlackBox)
    K = Stokeslet2D()
    scales = Float64[]
    worst = 0.0; ok = true
    for tol in (1e-3, 1e-6, 1e-9)
        bc = BoxCode(K, stokes2_f; bbox=UNIT_BOX, tol=tol, method=M)
        ok &= bc.ncomp == 2 && bc.order == default_order(tol) && bc.fmm.method isa M && bc.unresolved == 0
        push!(scales, bc.scale)
        X = box_nodes(bc)
        worst = max(worst, maximum(abs, volume_potential(bc) - nodal(stokes2_u, X)) / (tol * bc.scale))
    end
    @test ok
    @test worst < 1                                     # measured 0.075 (circles), 0.22 (squares), 0.60 (black box)
    @test scales[1] ≈ scales[3] rtol = 0.15             # measured 0.012
end
