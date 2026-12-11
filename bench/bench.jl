# Timing harness. Run from the package root (the package environment stacks on the
# default one) with key=value arguments, all optional:
#
#     julia --project=. -t auto bench/bench.jl N=1000000 ppl=25,50,100 \
#           dist=uniform,circle kernel=laplace,helmholtz:10,yukawa:5 method=ki:60,square:12,bb:12
#     julia --project=. -t auto bench/bench.jl dim=3 N=100000 kernel=laplace,stokes method=cube:8
#     julia --project=bench/gpu -t auto bench/bench.jl dim=3 N=100000 ppl=200 \
#           kernel=laplace,stokes method=cube:8 device=metal
#     julia --project=bench/cuda -t auto bench/bench.jl dim=3 N=100000 ppl=200 \
#           kernel=laplace,stokes method=cube:8,harmonics:16:1e-6 device=cuda precision=float32
#     julia --project=bench/cuda -t auto bench/bench.jl dim=3 N=1000000 ppl=800 \
#           kernel=odd method=bb:4,bb:6 device=cuda precision=float32 tree=device
#
# kernel=odd is a smooth kernel of no closed-form expansion (common.jl), for the black box.
# Defaults: dim=2, N=100000, ppl=50, dist=uniform,circle,clustered (sphere for the circle in
# 3D), kernel=laplace,helmholtz:10, method=ki:60,bb:12 (cube:8 in 3D). The kernel, method
# and distribution specifications are those of common.jl. device=metal or device=cuda runs
# the device matvec (DevicePlan + device_matvec!) instead of the CPU passes,
# in the precision of precision=float32|float64 (Float32 on Metal by default, Float64
# elsewhere: a card with weak Float64 wants precision=float32), for the
# kernel-independent and harmonic methods; with a device the CPU passes do not run,
# and the device matvec is checked against Float64 direct sums at nerr=500 of the
# sources (nerr=0 skips the check; the reference takes the points and densities
# rounded to the run's precision, what the run sees, so Float32 rows show the
# FMM's Float32 error and not the 1e-3 that the rounding of one close pair's
# coordinates adds against the unrounded points, docs/framework.md); the plan
# build's stages are reported. Needs Metal.jl or CUDA.jl in the
# environment: bench/gpu has Metal, bench/cuda has CUDA (instantiate it on the
# machine), or add them to the default environment, on which the package
# environment stacks. device=ka_cpu runs
# the same device passes through KernelAbstractions' CPU backend (Float64, Julia
# threads, no package needed): the device code path without a device.
#
# tree=device builds the tree on the device as well (`DevicePlan(m, xs; …)`): the
# tree column is then the device build (part of the plan), nothing of the tree on
# the host.
#
# blas=accelerate forwards BLAS and LAPACK to Apple's Accelerate (`use_accelerate()`) for
# the whole run; the default is the OpenBLAS Julia ships.
#
# fast=true switches the kernel to the FastMath policy (`fastmath(K)`: the kernel
# bodies under relaxed arithmetic, docs/framework.md), which every phase the kernel
# enters then uses; the direct reference stays precise.
#
# `ppl` is the maximum number of points per leaf: a node with more than `ppl` points
# is split. It trades near-field work (∝ ppl per target) against the number of boxes
# (∝ N/ppl) and hence the translation work; the optimum depends on the machine, the
# method and the expansion order.
#
# Phases, in milliseconds: tree (FMM construction: tree and operator lookup; built
# once), first (the first application of a fresh state: it creates the method's
# workspaces, so it is reported apart), then up and down (the expansion passes) and
# self (evaluation at the sources), each the best of three warm repetitions. The
# "matvec" total is up + down + self, the cost of one iteration of a solver that
# applies the operator to new densities on the same points; "with tree" adds the
# construction. Evaluation at separate targets is not timed: it is not the usual
# use of an FMM, and its cost is the near field of the leaves the targets land in.
# Rates are thousands of points per second per core, with cores=N the cores the run
# has (default: half the hardware threads, the Python README's assumption of a
# hyperthreaded machine; on a cluster without SMT pass cores=Sys.CPU_THREADS). It
# only normalises the printed rate: the threads used are those Julia was started
# with, shown with the rest of the threading configuration in the first line.
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype, nlevels, near_kernel
using Printf
include(joinpath(@__DIR__, "common.jl"))

kpsc(n, t, cores) = n / t / cores / 1000

# Σ_{j ≠ i} over all sources at the sources `sub`, threaded (the device rows' reference)
function direct_subset(K, pts, τ, sub)
    out = Vector{typeof(FlexibleFMM.source_field(K, pts[1], pts[2], τ[1]))}(undef, length(sub))
    Threads.@threads for q in eachindex(sub)
        i = sub[q]
        acc = zero(eltype(out))
        @inbounds for j in eachindex(pts)
            j == i && continue
            acc += FlexibleFMM.source_field(K, pts[j], pts[i], τ[j])
        end
        out[q] = acc
    end
    return out
end

# densities in the run's precision from the Float64 ones (the reference keeps those)
cvt(::Type{T}, x::Number) where {T} = T(x)
cvt(::Type{T}, x::Complex) where {T} = Complex{T}(x)
cvt(::Type{T}, x::SVector{D}) where {T,D} = SVector{D,T}(x)
cvt(::Type{T}, x::Stresslet) where {T} = Stresslet(cvt(T, x.f), cvt(T, x.ν))
cvt(::Type{T}, x::Doublet) where {T} = Doublet(cvt(T, x.g))
cvt(::Type{T}, x::Tuple) where {T} = map(y -> cvt(T, y), x)

function run_case(label, m, pts, τ; ppl, to=nothing, nerr=500, K64=nothing, pts64=nothing, τ64=nothing, cores=1, devtree=false)
    N = length(pts)
    T = eltype(eltype(pts))
    nw = min(N, max(4000, 100 * ppl))        # enough points for a tree with far-field interactions, so the
                                             # warm-up compiles the whole matvec (at ppl = 1000, 4000 points gave two levels)
    box = (zero(eltype(pts)), one(T))
    fw = FMM(m, pts[1:nw]; ppl=ppl, bbox=box)                    # warm-up (compilation)
    sw = build_expansions(fw, pts[1:nw], τ[1:nw])
    usw = evaluate_at_sources(fw, sw)
    if to !== nothing
        pw = devtree ? DevicePlan(m, to(pts[1:nw]); ppl=ppl, bbox=box, cache=fw.cache) : DevicePlan(fw, to)
        device_matvec!(to(similar(usw)), pw, (sources=to(pts[1:nw]), τ=to(τ[1:nw])))
    end
    cache = fw.cache
    if devtree                      # the tree on the device, inside the plan build
        t_tree = 0.0
        f = fw
    else
        t_tree = @elapsed f = FMM(m, pts; ppl=ppl, bbox=box, cache=cache)
    end
    if to === nothing
        perm = f.tree.perm
        st = FMMState(f, expansion_eltype(m, T, eltype(τ)), T, eltype(τ))
        st.sources[1] .= pts[perm]; st.τ[1] .= τ[perm]
        # the first application of a fresh state (it creates the method's workspaces, the
        # spectral one of the cube method in particular), then the warm passes, best of three;
        # no translations to the leaves without points, which a matvec does not read (as
        # `device_matvec!`)
        t_first = @elapsed (upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false); evaluate_at_sources(f, st))
        t_up = minimum(@elapsed(upward_pass!(st, f)) for _ in 1:3)
        t_down = minimum(@elapsed(downward_pass!(st, f; empty_leaves=false)) for _ in 1:3)
        t_self = minimum(@elapsed(evaluate_at_sources(f, st)) for _ in 1:3)
        t_mv = t_up + t_down + t_self
        @printf "%-36s ppl=%-4d N=%-8d %2d lev | tree %7.1f | first %7.1f | up %7.1f | down %7.1f | self %7.1f | matvec %7.1f ms (%5.0f kpts/s/core) | with tree %7.1f ms (%5.0f)\n" label ppl N nlevels(f) 1e3t_tree 1e3t_first 1e3t_up 1e3t_down 1e3t_self 1e3t_mv kpsc(N, t_mv, cores) 1e3(t_tree + t_mv) kpsc(N, t_tree + t_mv, cores)
    else
        # the device only: the plan from the tree, no CPU pass; the inputs in their
        # original order (the plan gathers them into the tree's); the error against
        # direct sums over all sources at nerr of them
        ds = (sources=to(pts), τ=to(τ))
        outd = to(similar(τ, eltype(usw)))
        local plan
        # a device plan is built once untimed first: the first plan with a cache
        # computes and uploads the operators of its widths (kept in the cache), and
        # the timed build is then the steady state of a time-stepping loop
        devtree && (DevicePlan(m, ds.sources; ppl=ppl, bbox=box, cache=cache); GC.gc())   # released before the timed build
        rp = @timed plan = devtree ? DevicePlan(m, ds.sources; ppl=ppl, bbox=box, cache=cache, verbose=true) : DevicePlan(f, to; verbose=true)
        rf = @timed device_matvec!(outd, plan, ds)
        t_plan, t_first = rp.time, rf.time
        @printf "    plan: compile %.3f s, gc %.3f s; first matvec: compile %.3f s, gc %.3f s\n" rp.compile_time rp.gctime rf.compile_time rf.gctime
        t_mv = minimum(@elapsed(device_matvec!(outd, plan, ds)) for _ in 1:3)
        err = NaN
        if nerr > 0                     # against Float64 direct sums, whatever the run's precision
            sub = 1:min(N, nerr)
            uex = direct_subset(K64, pts64, τ64, sub)
            out = Array(outd)[sub]
            err = maximum(norm.(out .- uex)) / maximum(norm.(uex))
        end
        @printf "%-36s ppl=%-4d N=%-8d %2d lev | tree %7.1f | plan %7.1f | first %7.1f | matvec %7.1f ms (%6.0f kpts/s) | with tree %7.1f ms | vs direct %.1e\n" label ppl N plan.nlevels 1e3t_tree 1e3t_plan 1e3t_first 1e3t_mv N / t_mv / 1000 1e3(t_tree + t_mv) err
    end
    return nothing
end

function main(dim, N, ppls, dists, kernels, methods, device, to, T, nerr, cores, fast, devtree)
    rng = MersenneTwister(1)
    println(config_line())
    println("cores assumed for the rates: ", cores, ", dimension: ", dim, ", precision: ", T, device == "cpu" ? "" : ", device: $device")
    for dname in dists
        pts = SVector{dim,T}.(GENERATORS[dname](rng, N, Val(dim)))
        pts64 = SVector{dim,Float64}.(pts)                   # the reference on the points the run sees
        for ppl in ppls, kspec in kernels, mspec in methods
            kname, K = parse_kernel(kspec, Val(dim), T)
            if fast
                K = fastmath(K); kname *= " fast"
            end
            _, K64 = parse_kernel(kspec, Val(dim), Float64)              # the reference: precise
            mname, m = parse_method(mspec, K, Val(dim))
            m === nothing && continue                            # a method not for this kernel
            τ = map(x -> cvt(T, x), density(rng, kernel_kind(kspec), K64, N, Val(dim)))
            τ64 = T === Float64 ? τ : map(x -> cvt(Float64, x), τ)
            run_case("$kname $mname / $dname", m, pts, τ; ppl=ppl, to=to, nerr=nerr, K64=K64, pts64=pts64, τ64=τ64, cores=cores, devtree=devtree)
        end
    end
end

args = parse_kv(ARGS)
dim = parse(Int, get(args, "dim", "2"))
dim in (2, 3) || error("dim must be 2 or 3")
N = parse(Int, get(args, "N", "100000"))
ppls = parse.(Int, split(get(args, "ppl", "50"), ","))
dists = String.(split(get(args, "dist", "uniform,circle,clustered"), ","))
kernels = String.(split(get(args, "kernel", "laplace,helmholtz:10"), ","))
methods = String.(split(get(args, "method", dim == 2 ? "ki:60,bb:12" : "cube:8"), ","))
device = get(args, "device", "cpu")
device in ("cpu", "ka_cpu", "metal", "cuda") || error("device must be cpu, ka_cpu, metal or cuda")
# the device package is loaded at top level, in its own expression, so that the
# bindings are visible to what follows
if device == "metal"
    using Metal
elseif device == "cuda"
    using CUDA
end
to = device == "metal" ? MtlArray : device == "cuda" ? CuArray : device == "ka_cpu" ? identity : nothing
precision = get(args, "precision", device == "metal" ? "float32" : "float64")
precision in ("float32", "float64") || error("precision must be float32 or float64")
T = precision == "float32" ? Float32 : Float64
nerr = parse(Int, get(args, "nerr", "500"))
cores = parse(Int, get(args, "cores", string(max(1, Sys.CPU_THREADS ÷ 2))))
fast = get(args, "fast", "false") == "true"
devtree = get(args, "tree", "host") == "device"
devtree && to === nothing && error("tree=device needs a device")
blas = get(args, "blas", "openblas")
blas in ("openblas", "accelerate") || error("blas must be openblas or accelerate")
blas == "accelerate" && (use_accelerate() || error("Accelerate's ILP64 interface is not available"))
main(dim, N, ppls, dists, kernels, methods, device, to, T, nerr, cores, fast, devtree)
