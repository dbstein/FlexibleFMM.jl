# The main suite: is the package still correct? Each file runs alone after testutils.jl.
# Studies, sweeps, the device paths beyond a smoke set and the slower checks are in
# test/extended/, which Pkg.test() does not run.
# Budget: 560 s (9 min 20 s) as the clean run before a commit (a fresh `Pkg.test()` of the
# staged files, all cores: `clean_test --budget 560`). Agreed for this package on 2026-12-16
# at 540 s, above the 5-minute default: the suite compiles about 45 distinct type combinations,
# about 6 s each, and the clean run's bounds checks make that 1.5 times longer. Raised to 560 s
# on 2026-12-17: the Stokes harmonics on the device and the 2D black box's extensions came back
# (10 s), and the same code had measured 524 and 535 s on an M3 Max.
using FlexibleFMM
using Test
using LinearAlgebra
using StaticArrays
using SpecialFunctions
using ForwardDiff

# FLEXIBLEFMM_BLAS=accelerate runs the whole suite on Accelerate (`use_accelerate`); a call
# inside a test set would switch the BLAS for every test after it
get(ENV, "FLEXIBLEFMM_BLAS", "") == "accelerate" && (use_accelerate() || error("Accelerate's ILP64 interface is not available"))

include("testutils.jl")

@testset "FlexibleFMM" begin
    @testset "util" begin
        include("test_util.jl")
    end
    @testset "kernels" begin
        include("test_kernels.jl")
    end
    @testset "chebyshev" begin
        include("test_chebyshev.jl")
    end
    @testset "tree" begin
        include("test_tree.jl")
    end
    @testset "coverage" begin
        include("test_coverage.jl")
    end
    @testset "KIFMM operators" begin
        include("test_operators_kifmm.jl")
    end
    @testset "BBFMM operators" begin
        include("test_operators_bbfmm.jl")
    end
    @testset "FMM, real kernels" begin
        include("test_fmm_laplace.jl")
    end
    @testset "FMM, complex kernels" begin
        include("test_fmm_complex.jl")
    end
    @testset "rings" begin
        include("test_rings.jl")
    end
    @testset "threads and allocations" begin
        include("test_threads.jl")
    end
    @testset "ForwardDiff" begin
        include("test_forwarddiff.jl")
    end
    @testset "cache" begin
        include("test_cache.jl")
    end
    @testset "Float32" begin
        include("test_float32.jl")
    end
    @testset "sources and targets" begin
        include("test_sources.jl")
    end
    @testset "Stokes" begin
        include("test_stokes.jl")
    end
    @testset "homogeneous kernels" begin
        include("test_homogeneous.jl")
    end
    @testset "square surfaces and spectral translation" begin
        include("test_cubeki.jl")
    end
    @testset "three dimensions" begin
        include("test_3d.jl")
    end
    @testset "spherical harmonics" begin
        include("test_harmonics.jl")
    end
    @testset "Stokes harmonics" begin
        include("test_harmonics_stokes.jl")
    end
    @testset "Yukawa harmonics" begin
        include("test_harmonics_yukawa.jl")
    end
    @testset "device evaluation" begin
        include("test_device.jl")
    end
    @testset "symmetry classes" begin
        include("test_symmetry.jl")
    end
    @testset "device passes" begin
        include("test_device_passes.jl")
    end
    @testset "groups of sources" begin
        include("test_groups.jl")
    end
    @testset "device tree" begin
        include("test_device_tree.jl")
    end
    @testset "device passes, harmonic methods" begin
        include("test_device_harmonics.jl")
    end
    @testset "box code tables" begin
        include("test_volume_tables.jl")
    end
    @testset "box code" begin
        include("test_boxcode.jl")
    end
    @testset "device box code" begin
        include("test_device_boxcode.jl")
    end
    @testset "box code planner" begin
        include("test_plan.jl")
    end
end
