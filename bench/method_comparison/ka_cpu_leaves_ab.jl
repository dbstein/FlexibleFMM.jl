# The particle FMM's matvec on the CPU backend, its self evaluation on Julia threads (`_CPU_LEAVES[] = true`, the
# default) and by the kernel through POCL (`false`), alternating, R rounds of each: the matvec, and the self evaluation
# alone (`_evaluate_leaves!` on the matvec's locals), min and median, ms.
# Env: N, PPL, P, KERN=stokes|laplace, DIST=uniform|clustered, METHOD=bb|cube, R.
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t auto bench/method_comparison/ka_cpu_leaves_ab.jl
using FlexibleFMM, StaticArrays, Random, KernelAbstractions, Printf, Statistics
const F = FlexibleFMM
N = parse(Int, get(ENV, "N", "1000000")); ppl = parse(Int, get(ENV, "PPL", "400")); p = parse(Int, get(ENV, "P", "6"))
kern = get(ENV, "KERN", "laplace"); dist = get(ENV, "DIST", "uniform"); meth = get(ENV, "METHOD", "bb")
R = parse(Int, get(ENV, "R", "10"))
rng = MersenneTwister(1)
include(joinpath(@__DIR__, "..", "common.jl"))
pts = dist == "uniform" ? [SVector{3}(rand(rng, 3)) for _ in 1:N] : clustered(rng, N, Val(3))
K = kern == "stokes" ? Stokeslet3D(Float64) : Laplace3D(Float64)
τ = kern == "stokes" ? [SVector{3}(randn(rng, 3)) for _ in 1:N] : randn(rng, N)
m = meth == "bb" ? BlackBox{3}(K; p=p) : CubeKernelIndependent{3}(K; p=p)
f = FMM(m, pts; ppl=ppl, bbox=(zero(eltype(pts)), 1.0))
plan = DevicePlan(f, identity; fast=true)
ds0 = (sources=pts, τ=τ)
out = similar(τ)
be = get_backend(plan.multipoles)
ds = F._sorted_inputs(plan, ds0)
dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
items = F._eval_items(plan, 1)
o = similar(out)
mv() = (device_matvec!(out, plan, ds0); synchronize(be))
se() = (F._evaluate_leaves!(o, plan.dev, items, dsl, 1); synchronize(be))
for v in (true, false)
    F._CPU_LEAVES[] = v; mv(); se()
end
tm = Dict(true => Float64[], false => Float64[]); ts = Dict(true => Float64[], false => Float64[])
for r in 1:R, v in (true, false)
    F._CPU_LEAVES[] = v
    push!(tm[v], 1e3 * @elapsed(mv()))
    push!(ts[v], 1e3 * @elapsed(se()))
end
@printf "%s %s %s p=%d ppl=%d N=%d, %d threads, %d rounds\n" kern meth dist p ppl N Threads.nthreads() R
for v in (true, false)
    @printf "  %-14s matvec min %7.1f median %7.1f | self alone min %6.1f median %6.1f ms\n" (v ? "Julia threads" : "POCL kernel") minimum(tm[v]) median(tm[v]) minimum(ts[v]) median(ts[v])
end
