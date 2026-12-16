module FlexibleFMM

using LinearAlgebra
using StaticArrays
using SpecialFunctions: besselj0, bessely0, besselj1, bessely1, besselk
using FFTW: FFTW, fft, fft!, ifft!, plan_fft!, plan_bfft!, plan_rfft, plan_brfft
import ForwardDiff
import Adapt
import TOML
import ThreadTeams

include("util.jl")
include("blas.jl")
include("kernels.jl")
include("sources.jl")
include("chebyshev.jl")
include("tree/tree.jl")
include("tree/lists.jl")
include("tree/builder.jl")
include("tree/locate.jl")
include("operators/interface.jl")
include("operators/cache.jl")
include("operators/ki_common.jl")
include("operators/kifmm.jl")
include("operators/spectral_m2l.jl")
include("fmm.jl")
include("operators/cubeki.jl")
include("operators/symmetry.jl")
include("operators/harmonics.jl")
include("operators/harmonics_stokes.jl")
include("operators/harmonics_yukawa.jl")
include("operators/bbfmm.jl")
include("evaluate.jl")
include("stokes_api.jl")
include("device.jl")
include("device_lists.jl")
include("tree/device_builder.jl")
include("device_passes.jl")
include("device_bbfmm.jl")
include("volume/quadrature.jl")
include("volume/tables.jl")
include("volume/boxcode.jl")
include("volume/device_m2l.jl")
include("volume/device_boxcode.jl")
include("volume/plan.jl")
include("volume/calibrate.jl")

export Laplace2D, Helmholtz2D, Yukawa2D, LaplaceDipoleTest, Stokeslet2D, pressure_kernel, homogeneity, log_scaling
export Laplace3D, Helmholtz3D, Yukawa3D, Stokeslet3D, fastmath, PreciseMath, FastMath
export Dipole, Stresslet, Doublet, Rotlet, Potential, Velocity, Gradient, Pressure
export source_field, target_field, gradient_s, gradient_t, hessian_t
export StokesFMMPlan, stokes_fmm_eval!, stokes_fmm_eval_src_trg!, StokesFMMKernel, StokesFMMKernel!, stokes_densities
export kernel_matrix, direct, direct!, direct_self, direct_self!
export Tree, locate, locate!, square_bbox
export KernelIndependent, CubeKernelIndependent, SquareKernelIndependent, BlackBox, SphericalHarmonics, StokesHarmonics, OperatorCache
export FMM, FMMState, build_expansions, build_expansions!
export evaluate, evaluate!, evaluate_at_sources, evaluate_at_sources!
export DeviceEvaluator, device_state, DevicePlan, device_build_expansions!, device_matvec!, DeviceTree, device_tree
export BoxCode, BoxWorkspace, box_nodes, volume_potential, volume_potential!, DeviceBoxCode
export calibrate_boxcode, export_boxcode_wisdom, import_boxcode_wisdom, plan_boxcode, BoxPlan
export use_accelerate

end
