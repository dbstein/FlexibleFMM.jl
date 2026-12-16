# Measured 38 s (4 threads, load 13, after testutils). Main-suite coverage: test_plan.jl, the calibration's arguments.
# The calibration at the planner's lowest order (6, and the degree 8), the Stokeslet, on the host and on
# the CPU's device, its wisdom beside Laplace's. The Stokeslet's on the host at order 4, and Laplace's at order 6, are
# in boxcode_calibration.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_plan.jl"); skip=(:PLAN_NT_L6, :PLAN_NT_S6))

@testset "extended: the calibration at order 6, the Stokeslet" begin
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        tree = _calibration_trees().trees[2]
        # a Laplace wisdom of this session's host first, for the Stokeslet's to stand beside
        _register_wisdom!(session_copy("host", nothing, Float64))
        for K in (Stokeslet3D(),), dev in (nothing, identity)
            C = FlexibleFMM.ncomp(K, Val(3))
            w = calibrate_boxcode(; kernel=K, device=dev, orders=(6,), degrees=((6, 8),), ps=(4,), rounds=1, mintime=0,
                                  budget=1 << 16)
            @test w.backend == (dev === nothing ? "host" : CPU_BACKEND) && w.kernel == string(nameof(typeof(K)))
            @test w.bases == [(6, nothing), (6, 8)] && w.ps == [4] && _wisdom(_wisdom_key(w)) === w
            dev === nothing && @test _wisdom(("Laplace3D", _wisdom_key(w)[2:end]...)) !== nothing
            m = CubeKernelIndependent{3}(K; p=4)
            for b in w.bases
                rows = C * _basis_rows(b...)
                c = dev === nothing ? _host_counts(tree, m, rows) : _device_counts(tree, m, rows)
                @test 0 < _predicted_time(w, b..., 4, c) < Inf && 0 < _predicted_build(w, b...) < Inf
            end
        end
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end
