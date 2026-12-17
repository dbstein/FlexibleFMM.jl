# Measured 32 s (4 threads, load 8, after testutils); the path is covered in the main suite by test_plan.jl, the set named below.
# The planner's error model over its grid, Laplace: the error off the nodes against the exact solution
# within the prediction, at orders 6 and 8, both bases, the rungs 1e-3 and 1e-5, p = 4 (the far field has a share) and
# 8 (it has none); Float32 on the device at orders 6 and 10. The main suite checks one point of each kind
# (test_plan.jl: "the prediction against an exact solution"); the Stokeslet's grid is in boxcode_error_model_stokes.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_plan.jl"); skip=(:PLAN_NT_S6,))

@testset "extended: the error model over its grid, Laplace" begin
    K = Laplace3D()
    rows = []
    for q in (6, 8)
        nt = q == 6 ? PLAN_NT_L6 : near_tables(K, Val(3), q)
        for n in (nothing, q + 2), t in (1e-3, 1e-5)
            tree, dens, mass, η = plan_tree_density(gauss_f, K, q, n, t)
            for p in (4, 8)
                bc = _boxcode(CubeKernelIndependent{3}(K; p=p), tree, q, dens, 1e-6, mass, 0; degree=n, tables=nt)
                U = volume_potential(bc)
                Y = offnode(bc)
                E = maximum(abs, evaluate(bc, U, Y) .- gauss_u.(Y))
                push!(rows, (q, n, t, p, length(bc.leaves), E / (bc.scale * _predicted_error(q, n, η, p, maximum(abs, U) / bc.scale, Float64))))
            end
        end
    end
    @info "error / prediction (q, degree, refine_tol, p, leaves, ratio)" rows
    @test all(r -> r[end] <= 1, rows)
    # Float32 (the device box code on the host's arrays): its deviation from Float64 off the nodes within ρ·max|u|
    r32 = map((6, 10)) do q
        bc = BoxCode(CubeKernelIndependent{3}(K; p=8), gauss_f; bbox=(zero(P3), 1.0), tol=1e-5, order=q)
        d = DeviceBoxCode(bc; eltype=Float32)
        u32 = similar(bc.density, Float32)
        volume_potential!(u32, d, Float32.(bc.density))
        U = volume_potential(bc)
        Y = offnode(bc)
        maximum(abs, evaluate(bc, Float64.(u32) - U, Y)) / (_rho(Float32, q, 8) * maximum(abs, U))
    end
    @info "Float32 deviation / ρ·max|u| at orders 6 and 10" r32
    @test all(<=(1), r32)
end
