# The share of the cube's translations in the particle FMM's matvec on CUDA (Float32, 10^6 points, ppl 800,
# the default near field, not `fast`).
# julia --project=bench/cuda -t 16 bench/method_comparison/fft_particle_m2l_share.jl
using FlexibleFMM, StaticArrays, Random, KernelAbstractions, CUDA, Printf
const F = FlexibleFMM
include(joinpath(@__DIR__, "..", "common.jl"))
TT = Float32
for (kern, dist, p) in [("laplace", "uniform", 4), ("laplace", "uniform", 6), ("laplace", "uniform", 8),
                        ("laplace", "clustered", 6), ("stokes", "uniform", 4), ("stokes", "uniform", 6)]
    N = 1_000_000
    rng = MersenneTwister(1)
    pts64 = dist == "uniform" ? [SVector{3}(rand(rng, 3)) for _ in 1:N] : clustered(rng, N, Val(3))
    pts = [SVector{3,TT}(x) for x in pts64]
    K = kern == "stokes" ? Stokeslet3D(TT) : Laplace3D(TT)
    τ = kern == "stokes" ? [SVector{3,TT}(randn(rng, 3)) for _ in 1:N] : TT.(randn(rng, N))
    m = CubeKernelIndependent{3}(K; p=p)
    plan = DevicePlan(m, CuArray(pts); ppl=800, bbox=(zero(eltype(pts)), one(TT)))
    ds0 = (sources=CuArray(pts), τ=CuArray(τ)); out = CuArray(similar(τ))
    for _ in 1:2; device_matvec!(out, plan, ds0); end
    tm = minimum(CUDA.@elapsed(device_matvec!(out, plan, ds0)) for _ in 1:5)
    be = get_backend(plan.multipoles); L = length(plan.lists)
    m2l() = plan.merged ? F._device_m2l!(plan, 3, be, false) : foreach(l -> F._device_m2l!(plan, l, be, false), 3:L)
    m2l(); CUDA.synchronize()
    t2 = minimum(CUDA.@elapsed(m2l()) for _ in 1:5)
    @printf("%-8s %-9s p %d | matvec %7.2f ms | translations %7.2f ms = %4.1f%% | parent pairs %s\n",
            kern, dist, p, 1e3tm, 1e3t2, 100t2 / tm, plan.blocks === nothing ? "no" : "yes")
end
