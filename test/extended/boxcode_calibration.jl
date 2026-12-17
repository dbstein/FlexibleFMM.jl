# Measured: 59 s first run in a fresh session after testutils.jl, 19 s second (12 threads), before the
# black box's calibration; with it, 279 s first run on 96 threads of a Genoa node.
# The calibration on the CPU, run when calibrate.jl or the stage timers change: at order 4, the cheapest (the host's
# for the Stokeslet, the CPU device's for Laplace), and at the planner's lowest order (6, and the degree 8), Laplace, on
# the host and on the CPU's device; then a plan on the wisdom just measured, built and within its promise; then the
# black box's at p = 4 and 5, added to that wisdom (its own cutoff an entry, the cube's calibration again keeping it). The
# Stokeslet's at order 6 is in boxcode_calibration_stokes.jl. Main-suite coverage, test_plan.jl: the arguments refused;
# the wisdom's store, fits and interpolation against exact values; the planner on the shipped wisdom.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_plan.jl"); skip=(:PLAN_NT_L6, :PLAN_NT_S6))

# Two calibrations at order 4, the cheapest (the stages and fits do not depend on the order): the host's for the
# Stokeslet and the CPU device's for Laplace. Together they run both stage timers (`_host_stage_times`,
# `_device_stage_times`), both branches of `_fit_wisdom`, three components and the total-degree basis. Registered means
# `_check_wisdom` passed: every coefficient finite and nonnegative. The calibrations at the planner's orders are in
# this file's next set. The arguments refused are checked in test_plan.jl.
@testset "the calibration on the CPU, at order 4" begin
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        tree = _calibration_trees().trees[2]
        ok = true
        for (K, dev) in ((Stokeslet3D(), nothing), (Laplace3D(), identity))
            C = FlexibleFMM.ncomp(K, Val(3))
            w = calibrate_boxcode(; kernel=K, device=dev, orders=(4,), degrees=((4, 6),), ps=(4,), rounds=1, mintime=0,
                                  budget=1 << 16)
            @test w.backend == (dev === nothing ? "host" : CPU_BACKEND) && w.threads == Threads.nthreads() && w.blas == _blas_name()
            @test w.kernel == string(nameof(typeof(K))) && w.eltype == "Float64" && w.bases == [(4, nothing), (4, 6)] && w.ps == [4]
            @test _wisdom(_wisdom_key(w)) === w
            m = CubeKernelIndependent{3}(K; p=4)
            for b in w.bases
                rows = C * _basis_rows(b...)
                c = dev === nothing ? _host_counts(tree, m, rows) : _device_counts(tree, m, rows)
                ok &= 0 < _predicted_time(w, b..., 4, c) < Inf && 0 < _predicted_build(w, b...) < Inf
            end
        end
        @test ok
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end

@testset "extended: the calibration at order 6, Laplace, a plan on it, and the black box's" begin
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        tree = _calibration_trees().trees[2]
        for K in (Laplace3D(),), dev in (nothing, identity)
            C = FlexibleFMM.ncomp(K, Val(3))
            w = calibrate_boxcode(; kernel=K, device=dev, orders=(6,), degrees=((6, 8),), ps=(4,), rounds=1, mintime=0,
                                  budget=1 << 16)
            @test w.backend == (dev === nothing ? "host" : CPU_BACKEND) && w.kernel == string(nameof(typeof(K)))
            @test w.bases == [(6, nothing), (6, 8)] && w.ps == [4] && _wisdom(_wisdom_key(w)) === w
            m = CubeKernelIndependent{3}(K; p=4)
            for b in w.bases
                rows = C * _basis_rows(b...)
                c = dev === nothing ? _host_counts(tree, m, rows) : _device_counts(tree, m, rows)
                @test 0 < _predicted_time(w, b..., 4, c) < Inf && 0 < _predicted_build(w, b...) < Inf
            end
        end
        # a plan on this session's wisdom (the host's, at order 6 and p = 4): not the shipped one, and within its promise;
        # 1e-2, as p = 4 alone bounds it below by 1.3e-3 (the far field's error, max|u|/S = 3.5)
        bb = (P3(0, 0, 0), 1.0)
        tol = 1e-2
        pl = plan_boxcode(Laplace3D(), gauss_f; bbox=bb, tol=tol, orders=[6], umax=1.05)
        @test !pl.shipped && pl.order == 6 && pl.p == 4
        bc = BoxCode(pl)
        Y = offnode(bc)
        @test maximum(abs, evaluate(bc, volume_potential(bc), Y) .- gauss_u.(Y)) <= tol * bc.scale
        # the black box's, added to the session's wisdom (its cube's kept), its own cutoff an entry; the cube's again
        # keeps them
        for dev in (nothing, identity)
            w0 = _wisdom(("Laplace3D", FlexibleFMM._session_key(dev, Float64)...))
            w = calibrate_boxcode(; device=dev, method=:bb, bbps=(4,), cuts=(1e-3, 1e-14), rounds=1, mintime=0, budget=1 << 16)
            @test w.bases == w0.bases && w.perp == w0.perp && _wisdom(_wisdom_key(w)) === w
            @test length(w.bbs) == 2 && w.bbs[1] == (4, 1e-3) && 0 < w.bbs[2][2] < 1e-3 && w.bbs[2][1] == 4
            mb = BlackBox(Laplace3D(); p=4)
            c = dev === nothing ? _host_counts(tree, mb, 216) : _device_counts(tree, mb, 216)
            @test 0 < _predicted_time(w, 6, nothing, 4, c; cut=1e-4) < Inf && _predicted_build(w, 6, nothing; p=4, cut=1e-4) > _predicted_build(w, 6, nothing)
            w2 = calibrate_boxcode(; device=dev, orders=(6,), degrees=((6, 8),), ps=(4,), rounds=1, mintime=0, budget=1 << 16)
            @test w2.bbs == w.bbs && w2.bbperp == w.bbperp
            # another p added, the first p's entries kept; the first p measured again, its entries replaced
            w3 = calibrate_boxcode(; device=dev, method=:bb, bbps=(5,), cuts=(1e-3,), rounds=1, mintime=0, budget=1 << 16)
            @test first.(w3.bbs) == [4, 4, 5, 5] && w3.bbs[1:2] == w.bbs && w3.bbperp[1:2] == w.bbperp
            w4 = calibrate_boxcode(; device=dev, method=:bb, bbps=(4,), cuts=(1e-3,), rounds=1, mintime=0, budget=1 << 16)
            @test first.(w4.bbs) == [4, 4, 5, 5] && w4.bbs[3:4] == w3.bbs[3:4] && w4.bbperp[3:4] == w3.bbperp[3:4]
        end
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end
