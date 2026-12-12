# The threaded host black box and the KernelAbstractions CPU matvec on the same points, split the same way, best of 3,
# Float64, the host tree (as bench.jl): the host's up (S2M, M2M) + down (M2L, L2L; no empty leaves) against KA's
# expansions (`_device_build_expansions!`, empty leaves skipped); the host's evaluate_at_sources (L2P + near field)
# against KA's `_evaluate_leaves!`; KA's matvec minus the two, the gather of the inputs and scatter of the outputs.
# ARGS: kernel=laplace,stokes method=bb:6,bb:8 dist=uniform,clustered ppl=200,800 dim=3
# julia --project=. -t 12 bench/method_comparison/mac_split.jl kernel=laplace (KernelAbstractions 0.10: --project=$KA10,
# as in mac_grid.sh); log: logs/mac_split_m3max.log
using FlexibleFMM, StaticArrays, LinearAlgebra, Random, Printf, KernelAbstractions
const F = FlexibleFMM
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype, nlevels
include(joinpath(pkgdir(FlexibleFMM), "bench", "common.jl"))
kv = Dict(String(split(a, "=")[1]) => String(split(a, "=")[2]) for a in ARGS)
kerns = split(get(kv, "kernel", "laplace,stokes"), ","); methods = split(get(kv, "method", "bb:6,bb:8"), ",")
dists = split(get(kv, "dist", "uniform,clustered"), ","); ppls = parse.(Int, split(get(kv, "ppl", "200,800"), ","))
N = 1_000_000
dim = parse(Int, get(kv, "dim", "3"))
# jlog=1: the 2D Laplace kernel through Julia's own logarithm (`Base.Math._log`), which SPIRVIntrinsics' override of
# `Base.log` (the OpenCL builtin, on POCL) does not catch; the host's `log` is that same function
if get(kv, "jlog", "0") == "1"
    @eval @inline (K::FlexibleFMM.Laplace2D)(s::SVector{2}, t::SVector{2}) = K.c * Base.Math._log(FlexibleFMM._sqnorm(t - s), Val(:ℯ), :log)
    println("Laplace2D through Base.Math._log")
end
get(kv, "blas", "openblas") == "accelerate" && (F.use_accelerate() || error("no Accelerate"))
println(Threads.nthreads(), " threads, KernelAbstractions ", pkgversion(KernelAbstractions), ", BLAS ", BLAS.get_num_threads(), " ", BLAS.get_config())
best(f) = (f(); minimum(_ -> @elapsed(f()), 1:3))
for dname in dists, kn in kerns, ms in methods, ppl in ppls
    rng = MersenneTwister(1)
    pts = GENERATORS[dname](rng, N, Val(dim))
    _, K = parse_kernel(kn, Val(dim), Float64)
    mname, m = parse_method(ms, K, Val(dim))
    τ = density(rng, kernel_kind(kn), K, N, Val(dim))
    f = FMM(m, pts; ppl=ppl, bbox=(zero(SVector{dim,Float64}), 1.0))
    # the host, as bench.jl
    st = FMMState(f, expansion_eltype(m, Float64, eltype(τ)), Float64, eltype(τ))
    st.sources[1] .= pts[f.tree.perm]; st.τ[1] .= τ[f.tree.perm]
    tu = best(() -> upward_pass!(st, f))
    td = best(() -> downward_pass!(st, f; empty_leaves=false))
    ts = best(() -> evaluate_at_sources(f, st))
    # KernelAbstractions' CPU backend
    plan = DevicePlan(f, identity)
    ds = F._sorted_inputs(plan, (sources=pts, τ=τ))
    out = similar(τ, typeof(F.target_field(K, pts[1], pts[2], τ[1], Potential())))
    tm = best(() -> device_matvec!(out, plan, (sources=pts, τ=τ)))
    tb = best(() -> F._device_build_expansions!(plan, ds, false))
    dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
    items = F._eval_items(plan, 1)
    te = best(() -> (F._evaluate_leaves!(out, plan.dev, items, dsl, 1); KernelAbstractions.synchronize(KernelAbstractions.CPU())))   # POCL may queue
    @printf("%-9s %-7s %-4s ppl %4d %2d lev | host: up+down %7.1f (up %6.1f) self %7.1f = %7.1f ms | KA: expansions %7.1f self %7.1f rest %5.1f = %7.1f ms | KA/host %4.2f %4.2f %4.2f | %s\n",
            dname, kn, mname, ppl, nlevels(f), 1e3(tu + td), 1e3tu, 1e3ts, 1e3(tu + td + ts), 1e3tb, 1e3te, 1e3(tm - tb - te), 1e3tm,
            tb / (tu + td), te / ts, tm / (tu + td + ts), nameof(typeof(plan.blocks)))
    flush(stdout)
end
