# Measured 27 s (4 threads, load 7, after testutils); the path is covered in the main suite by test_boxcode.jl, the set named below.
# The 3D box codes beyond the main suite's: Laplace at 1e-6 (order 8), with a method instance at p = 6;
# the Stokeslet at its default order (6), its other densities and stages, and a method instance at 1e-3 on order 4. The
# main suite runs Laplace at 1e-3 and the Stokeslet at order 4 (test_boxcode.jl: "3D: a tolerance in, …", "3D
# Stokes: …").
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_boxcode.jl"); skip=(:BX_L2, :BX_L3))

# order 8 at 1e-6 (p = 8), against the 1e-3 run: the scale the same whatever the order; a method instance at p = 6
@testset "extended: 3D, a tolerance in, that accuracy out" begin
    K = Laplace3D()
    scales = Float64[]
    worst = 0.0
    for tol in (1e-3, 1e-6)
        bc = BoxCode(K, box3_f; bbox=UNIT_CUBE, tol=tol, threaded=true)
        @test bc.order == default_order(tol, Val(3)) == (tol == 1e-3 ? 6 : 8) && bc.fmm.method.p == (tol == 1e-3 ? 4 : 8)
        push!(scales, bc.scale)
        X = box_nodes(bc)
        u = volume_potential(bc)
        worst = max(worst, maximum(abs(u[k] - box3_u(X[k]...)) for k in eachindex(u)) / (tol * bc.scale))
        tree = bc.fmm.tree
        lev(p) = tree.level[locate(tree, p)]
        @test lev(P3(0.62, 0.57, 0.44)) > lev(P3(0.40, 0.45, 0.52)) > lev(P3(0.05, 0.95, 0.05)) == 4
    end
    @test worst < 1                                     # measured 0.23
    @test scales[1] ≈ scales[2] rtol = 0.15             # measured 0.015
    sh = P3(-3.0, 2.0, 0.5)
    m = CubeKernelIndependent{3}(K; p=6)
    bs = BoxCode(m, (x, y, z) -> box3_f((x + 3) / 2, (y - 2) / 2, (z - 0.5) / 2) / 4; bbox=(sh, 2.0), threaded=true)
    X = box_nodes(bs); u = volume_potential(bs)
    @test maximum(abs(u[k] - box3_u(((X[k] - sh) / 2)...)) for k in eachindex(u)) < bs.tol * bs.scale   # measured 0.31
    @test bs.scale ≈ scales[2] rtol = 1e-5              # measured 6.9e-7
end

# the default order (6) at 1e-2, its other densities and stages; a method instance at 1e-3 on order 4
@testset "extended: 3D Stokes, the default order" begin
    K = Stokeslet3D()
    tol = 1e-2
    bc = BoxCode(K, stokes3_f; bbox=UNIT_CUBE, tol=tol, threaded=true)
    @test bc.order == 6 && bc.fmm.method.p == 4
    X = box_nodes(bc)
    u = volume_potential(bc)
    ue = nodal(stokes3_u, X)
    @test maximum(abs, u - ue) < tol * bc.scale         # measured 0.063
    @test 0.2 < bc.scale / maximum(abs, ue) < 5
    g = nodal((x, y, z) -> P3(sin(7x) * exp(y), cos(3y) + z, x * z), X)
    ug = volume_potential(bc, g)
    uc = volume_potential(bc, complex.(bc.density, g))
    @test real.(uc) ≈ u rtol = 3e-14                    # measured 1.8e-15
    @test imag.(uc) ≈ ug rtol = 3e-14                   # measured 3.0e-15
    ws = BoxWorkspace(bc)
    u2 = similar(u)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    a = boxcode_stage_allocations(bc, ws, u2, bc.density)
    @test all(==(0), a)
    same, contiguous, e = boxcode_threads_and_fold(bc, ws)
    @test same && contiguous
    @test e < 3e-14                                     # measured 2.3e-15
    m = CubeKernelIndependent{3}(K; p=6)
    b6 = BoxCode(m, stokes3_f; bbox=UNIT_CUBE, tol=1e-3, order=4, threaded=true)
    @test maximum(abs, volume_potential(b6) - nodal(stokes3_u, box_nodes(b6))) < 1e-3 * b6.scale   # measured 0.056
end
