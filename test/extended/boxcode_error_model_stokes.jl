# Measured 87 s (4 threads, load 14, after testutils); the path is covered in the main suite by test_plan.jl, the set named below.
# The planner's error model over its grid, the Stokeslet: the flow of a Gaussian, the norm of the error
# off the nodes within the prediction, at orders 6 and 8, both bases, the rungs 1e-3 and 1e-5, p = 4 and 8; Float32
# on the device at p = 8 on the 1e-3 rungs. The main suite checks the Stokeslet's prediction once (test_plan.jl:
# "the planner", its Stokeslet plan); Laplace's grid is in boxcode_error_model.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_plan.jl"); skip=(:PLAN_NT_L6,))

@testset "extended: the error model over its grid, the Stokeslet" begin
    S = Stokeslet3D()
    fs(x, y, z) = flow_f(P3(x, y, z), PLAN_C, PLAN_σ2, 0.7)
    us(x) = flow_u(x, PLAN_C, PLAN_σ2)
    rows = []; r32 = []
    for q in (6, 8)
        nt = q == 6 ? PLAN_NT_S6 : near_tables(S, Val(3), q)
        for n in (nothing, q + 2), t in (1e-3, 1e-5)
            tree, dens, mass, η = plan_tree_density(fs, S, q, n, t)
            for p in (4, 8)
                bc = _boxcode(CubeKernelIndependent{3}(S; p=p), tree, q, dens, 1e-6, mass, 0; degree=n, tables=nt)
                U = volume_potential(bc)
                Y = offnode(bc)
                E = maximum(norm, evaluate(bc, U, Y) .- us.(Y))
                push!(rows, (q, n, t, p, length(bc.leaves),
                             E / (bc.scale * _predicted_error(q, n, η, p, _field_max(U, 3) / bc.scale, Float64; kernel=S))))
                if p == 8 && t == 1e-3
                    d = DeviceBoxCode(bc; eltype=Float32)
                    u32 = similar(bc.density, Float32)
                    volume_potential!(u32, d, Float32.(bc.density))
                    push!(r32, (q, n, maximum(norm, evaluate(bc, Float64.(u32) - U, Y)) / (_rho(Float32, q, 8, S) * _field_max(U, 3))))
                end
            end
        end
    end
    @info "error / prediction (q, degree, refine_tol, p, leaves, ratio)" rows
    @info "Float32 deviation / ρ·max|u| (q, degree, ratio)" r32
    @test all(r -> r[end] <= 1, rows)
    @test all(r -> r[end] <= 1, r32)
end
