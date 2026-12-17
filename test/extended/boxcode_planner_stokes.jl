# Measured 54 s (4 threads, load 12, after testutils); the path is covered in the main suite by test_plan.jl, the set named below.
# The Stokeslet's plans, with this session's Laplace wisdom scaled, at orders 6 and 8: on the host at
# 1e-5 and on the CPU's device in Float32 at 1e-3, each within its promise. The main suite plans the Stokeslet on the
# host at order 6 and 1e-3 (test_plan.jl: "the planner").
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_plan.jl"); skip=(:PLAN_NT_L6, :PLAN_NT_S6))

@testset "extended: the Stokeslet's plans" begin
    bb = (P3(0, 0, 0), 1.0)
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        _register_wisdom!(session_copy("host", nothing, Float64))
        _register_wisdom!(session_copy("MetalBackend", identity, Float32))
        S = Stokeslet3D()
        fs(x, y, z) = flow_f(P3(x, y, z), PLAN_C, PLAN_σ2, 0.7)
        for (tols, dev, T) in ((1e-5, nothing, Float64), (1e-3, identity, Float32))
            ps = @test_logs (:warn,) match_mode=:any plan_boxcode(S, fs; bbox=bb, tol=tols, device=dev, eltype=T, orders=[6, 8])
            @test ps.predicted.error <= tols && ps.order in (6, 8)
            bs = BoxCode(ps)
            @test (bs.order, bs.degree, bs.fmm.method.p, length(bs.leaves)) == (ps.order, ps.degree, ps.p, ps.predicted.leaves)
            U = if dev === nothing
                volume_potential(bs)
            else
                u32 = similar(bs.density, Float32)
                volume_potential!(u32, DeviceBoxCode(ps), Float32.(bs.density))
                Float64.(u32)
            end
            Y = offnode(bs)
            @test maximum(norm, evaluate(bs, U, Y) .- flow_u.(Y, Ref(PLAN_C), PLAN_σ2)) <= tols * bs.scale
        end
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end
