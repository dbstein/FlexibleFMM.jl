# Throughput of the volume potential (the box code): per problem, tolerance and choice of box code, on the host or a
# device, the time to plan, build and apply it, the unknowns per second, and the error against the exact potential.
# Run from the package root with key=value arguments, all optional:
#
#     julia --project=. -t auto bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule,estimate
#     julia --project=. -t auto bench/volume/bench.jl problem=many tol=1e-6 plan=estimate,8:8,10:8:12 solves=10
#     julia --project=. -t auto bench/volume/bench.jl dim=2 problem=paper,many,flow tol=1e-6,1e-9
#     julia --project=bench/gpu -t auto bench/volume/bench.jl problem=two,many tol=1e-3,1e-4 device=metal
#
# Problems, each u exact and f = -Δu (for the flow f = -Δu + ∇p) on the box [0, 1]^dim:
#   paper              a Gaussian exp(-|x - c|²/σ²) at the centre, σ = 1/√160 (1/√120 in 2D): PVFMM's test
#   two                two Gaussians of widths 0.06 and 0.03
#   many[:n[:seed]]    n Gaussians of random centres, widths and amplitudes (seed 1): in 2D docs/boxcode.md's 400 (the
#                      default n; σ 0.002 … 0.03, as bench/gpu/metal_boxcode.jl), in 3D compare/many3.jl's 60
#                      (σ 0.005 … 0.04)
#   multi              a wide Gaussian and a narrow one (widths 0.09 and 0.008)
#   packet             a Gaussian wave packet exp(-|x - c|²/σ²)·cos(k·x), σ = 0.09, k = (25, 10, 5)
#   off                a Gaussian of width 0.03 near a corner
#   aniso              a Gaussian of widths 0.09, 0.035 and 0.015 along the axes
#   flow               a Stokes flow (the Stokeslet): u = ∇⊥ψ in 2D and ∇ψ × e in 3D, ψ two Gaussians, a Gaussian pressure
#   flowmany[:n[:seed]] the flow of many's Gaussians, each with a pressure of half its amplitude
#   ring[:ε]           (2D) a ring exp(-((|x - c| - 0.3)/ε)²) of width ε (default 5e-4), refined along a curve: its
#                      leaves grow as 1/ε. Its min_level defaults to 4: from 3, order 8 misses a quarter of it (in four
#                      level-3 boxes its nodes and its children's all fall off the ring), with no warning
# multi, packet, off and aniso are the planner's calibration problems; in 2D they keep the first two coordinates (and
# the first two of k).
#
# The trees: level=8,9 runs each case on the uniform tree of each level (min_level = max_level = L), the device's test
# at scale; else min_level= and max_level= (default 3 and 20, BoxCode's; the ring's min_level 4) bound the adaptive
# ones.
#
# plan= the box codes, a list of:
#   rule               BoxCode's default (`plan = :rule`): the method and order of the tolerance (circles in 2D, cubes in 3D)
#   estimate           `plan_boxcode` (3D, Laplace and the flow's Stokeslet): the box code predicted fastest within tol
#                      off the nodes, among the methods of the wisdom (the cube's; the black box's too once measured:
#                      calibrate=bb, or a wisdom file with them)
#   estimate:cube      the planner's choice among the cube's box codes alone; estimate:bb among the black box's
#   q:p[:n]            order q, the cube (square) method with p, the total degree n (the tensor basis without)
#   bb[:p]             (3D) the black box on estimate's box code: its order, degree and tree, the black box at p
#                      (default the planned cube's p + 1, which reaches the cube's error); `plan` is the planner's
#                      time, for the cube (its plan is reused when estimate is in the list too)
#   bb:q:p[:n]         order q, the black box at p, the total degree n, on the rule's tree
# The black box in a box code compresses its translations no finer than 0.3·tol (docs/boxcode.md, "The black box in
# 3D"); planned (estimate, estimate:bb), at the planner's cutoff (shown as `cut`).
# solves=, basis=any|tensor|degree, aggressive=true, orders=6,8,10:12: the planner's keywords (solves also gives the
# column (plan + build)/solves + run, the time per solve of `solves` solves with one box code).
#
# Defaults: dim=3; in 3D problem=paper,two,many, tol=1e-4,1e-6 (1e-3,1e-4 in Float32), plan=rule,estimate; in 2D
# problem=many,ring, tol=1e-6,1e-9 (1e-4,1e-6 in Float32), plan=rule; solves=Inf, err=off.
#
# device=cpu|ka_cpu|metal|cuda: the threaded host box code, or `DeviceBoxCode` through KernelAbstractions' CPU
# backend (no package needed), Metal.jl or CUDA.jl (in the environment: bench/gpu has Metal), in the precision of
# precision=float32|float64 (Float32 on Metal by default, else Float64; the host runs in Float64). A plan for a
# device is made for it (`plan_boxcode(…; device, eltype)`). blas=accelerate|openblas: Accelerate on macOS by default
# (the shipped wisdom's), else OpenBLAS. threaded=false: the refinement samples f on one thread (the build).
#
# Wisdom: the planner costs with this session's wisdom of the device, threads, precision and BLAS, else the shipped
# one of the device and precision (with a warning). wisdom=<path> imports a file of `export_boxcode_wisdom`;
# calibrate=true measures this machine's first (`calibrate_boxcode`, 10 to 15 minutes) and writes it to wisdom=<path>
# if given; calibrate=bb measures the black box's costs and adds them to the session's wisdom (imported from
# wisdom=<path>, or calibrate=true,bb), for the kernels of calibrate_kernels=laplace,stokes (default laplace).
#
# Columns: the box code (order q, basis: n the total degree or - the tensor one, the method's p or, for circles, its
# equivalent points, the refinement's tolerance), the tree's levels L, leaves, N (the unknowns: nodes × leaves × components), then
# seconds: plan (the planner, with its probe solve), build (BoxCode, and DeviceBoxCode on a device), first (the
# first application, with its workspace), run (an application: the best of at least 3 runs and mintime seconds
# (default 0.5), and the best of rounds= rounds (default 1 on the host, 3 on a device, with a GC and pause= seconds,
# default 1, between them: Metal's long passes have been seen to run at two speeds for seconds at a time)), the
# unknowns per second, and on the host per core (cores=: default the machine's cores, as bench/bench.jl).
# Errors in units of tol·scale (the box code's `scale`): err=off (default) the largest error off the nodes, at the
# order-q Chebyshev tensor grid of every leaf and 8 random points mapped into each (the measure of the planner's
# promise), err=node at the nodes, err=both, err=none. With a plan: its predicted run time and off-node error (over
# tol·S, S = ĝ₆·m ≤ scale). "unresolved" marks a tree that reached max_level with boxes the rule would split.
# verbose=true prints each plan's candidates.
using FlexibleFMM, StaticArrays, Random, Printf, LinearAlgebra
using FlexibleFMM: center, width, leaf_points
import Logging
include(joinpath(@__DIR__, "..", "common.jl"))

# ---- the problems ----

# u = Σ a·exp(-|x - c|²/σ²), f = -Δu, cut off where exp(-r²/σ²) < exp(-40)
struct Gaussians{V}; g::V; end
function (m::Gaussians)(x::Vararg{Real,D}) where {D}
    s = 0.0
    for (c, σ, a) in m.g
        r2 = sum(abs2, SVector(x) .- c)
        r2 < 40σ^2 && (s += a * (2D / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return s
end
potential(m::Gaussians, x) = sum(((c, σ, a),) -> (r2 = sum(abs2, x - c); r2 < 40σ^2 ? a * exp(-r2 / σ^2) : 0.0), m.g)
# u = exp(-|x - c|²/σ²)·cos(k·x)
struct Packet{D}; c::SVector{D,Float64}; σ::Float64; k::SVector{D,Float64}; end
function (m::Packet{D})(x::Vararg{Real,D}) where {D}
    X = SVector{D,Float64}(x); d = X - m.c; r2 = dot(d, d); σ = m.σ
    r2 < 40σ^2 || return 0.0
    g = exp(-r2 / σ^2); ph = dot(m.k, X)
    return -g * ((4r2 / σ^4 - 2D / σ^2 - dot(m.k, m.k)) * cos(ph) + 4 / σ^2 * dot(d, m.k) * sin(ph))
end
potential(m::Packet, x) = (d = x - m.c; r2 = dot(d, d); r2 < 40m.σ^2 ? exp(-r2 / m.σ^2) * cos(dot(m.k, x)) : 0.0)
# u = exp(-Σ (x_i - c_i)²/s_i²)
struct Aniso{D}; c::SVector{D,Float64}; s::SVector{D,Float64}; end
function (m::Aniso{D})(x::Vararg{Real,D}) where {D}
    d = SVector{D,Float64}(x) - m.c; e = sum(d .^ 2 ./ m.s .^ 2)
    e < 40 || return 0.0
    return -exp(-e) * sum(4 .* d .^ 2 ./ m.s .^ 4 .- 2 ./ m.s .^ 2)
end
potential(m::Aniso, x) = (e = sum((x - m.c) .^ 2 ./ m.s .^ 2); e < 40 ? exp(-e) : 0.0)
# a Stokes flow: u = ∇⊥ψ in 2D and ∇ψ × e in 3D, ψ = Σ a·exp(-|x - c|²/σ²), the pressure p = Σ b·exp(-|x - c|²/σ²):
# f = -Δu + ∇p, and u is the potential of f with the Stokeslet
struct Flow{V}; g::V; end
rot(v::SVector{2}) = SVector(v[2], -v[1])
rot(v::SVector{3}) = cross(v, normalize(SVector(1.0, 2.0, -1.0)))
function (m::Flow)(x::Vararg{Real,D}) where {D}
    return sum(m.g) do (c, σ, a, b)
        d = SVector(x) .- c; r2 = dot(d, d); g = exp(-r2 / σ^2)
        -rot(a * g * (4 * (D + 2) / σ^4 - 8 * r2 / σ^6) * d) - 2b / σ^2 * g * d
    end
end
potential(m::Flow, x) = sum(rot(-2a / σ^2 * exp(-sum(abs2, x - c) / σ^2) * (x - c)) for (c, σ, a, b) in m.g)
# u = exp(-((|x - c| - r0)/ε)²), a ring of width ε: refined along a curve, its leaves ∝ 1/ε
struct Ring{D}; c::SVector{D,Float64}; r0::Float64; ε::Float64; end
function (m::Ring{D})(x::Vararg{Real,D}) where {D}
    r = norm(SVector{D,Float64}(x) - m.c); s = (r - m.r0) / m.ε
    s^2 < 40 || return 0.0
    return -exp(-s^2) * ((4s^2 - 2) / m.ε^2 - (D - 1) * 2s / (m.ε * r))
end
potential(m::Ring, x) = (s = (norm(x - m.c) - m.r0) / m.ε; s^2 < 40 ? exp(-s^2) : 0.0)

function many(n, seed, ::Val{3})                # compare/many3.jl's
    rng = MersenneTwister(seed)
    return Gaussians([(SVector{3}(0.3 .+ 0.4 .* rand(rng, 3)), 0.005 * 8^rand(rng), randn(rng)) for _ in 1:n])
end
function many(n, seed, ::Val{2})                # docs/boxcode.md's 400 Gaussians (bench/gpu/metal_boxcode.jl)
    rng = MersenneTwister(seed)
    return Gaussians([(SVector(0.2 + 0.6rand(rng), 0.2 + 0.6rand(rng)), 0.002 * 15^rand(rng), randn(rng)) for _ in 1:n])
end
# the kernel and density of a problem's name
function problem(s, ::Val{D}) where {D}
    P(v...) = SVector{D,Float64}(v[1:D])
    parts = split(s, ":")
    name = parts[1]
    Kl = D == 2 ? Laplace2D() : Laplace3D()
    name == "paper" && return Kl, Gaussians([(P(0.5, 0.5, 0.5), D == 2 ? 1 / sqrt(120) : 1 / sqrt(160), 1.0)])
    name == "two" && return Kl, Gaussians([(P(0.40, 0.45, 0.52), 0.06, 1.0), (P(0.62, 0.57, 0.44), 0.03, 0.7)])
    name == "many" && return Kl, many(length(parts) >= 2 ? parse(Int, parts[2]) : D == 2 ? 400 : 60,
                                      length(parts) >= 3 ? parse(Int, parts[3]) : 1, Val(D))
    name == "multi" && return Kl, Gaussians([(P(0.5, 0.5, 0.5), 0.09, 1.0), (P(0.31, 0.62, 0.47), 0.008, 0.5)])
    name == "packet" && return Kl, Packet(P(0.5, 0.5, 0.5), 0.09, P(25.0, 10.0, 5.0))
    name == "off" && return Kl, Gaussians([(P(0.2, 0.8, 0.2), 0.03, 1.0)])
    name == "aniso" && return Kl, Aniso(P(0.5, 0.45, 0.55), P(0.09, 0.035, 0.015))
    name == "flow" && return (D == 2 ? Stokeslet2D() : Stokeslet3D(),
                              D == 2 ? Flow([(P(0.40, 0.45), 0.05, 1.0, 0.7), (P(0.66, 0.58), 0.02, 0.5, -1.0)]) :
                                       Flow([(P(0.40, 0.45, 0.52), 0.06, 1.0, 0.7), (P(0.62, 0.57, 0.44), 0.035, 0.6, -1.0)]))
    name == "flowmany" && return (D == 2 ? Stokeslet2D() : Stokeslet3D(),
                                  Flow([(c, σ, a, a / 2) for (c, σ, a) in many(length(parts) >= 2 ? parse(Int, parts[2]) : D == 2 ? 400 : 60,
                                                                               length(parts) >= 3 ? parse(Int, parts[3]) : 1, Val(D)).g]))
    name == "ring" && D == 2 && return Kl, Ring(P(0.5, 0.5), 0.3, length(parts) >= 2 ? parse(Float64, parts[2]) : 5e-4)
    error("unknown problem $s (paper, two, many[:n[:seed]], multi, packet, off, aniso, flow, flowmany[:n[:seed]], and in 2D ring[:ε])")
end

# ---- the error against the exact potential ----

# L[j, k] = ℓ_k(y[j]), the Lagrange basis of the leaves' nodes at y in [-1, 1], as the box code's interpolant
# (`evaluate`) forms it: Σ_a VI[a, k]·T_{a-1}(y)
function lagrange(VI, y)
    q = size(VI, 1)
    L = zeros(length(y), q)
    tv = zeros(q)
    for (j, t) in enumerate(y)
        tv[1] = 1
        q >= 2 && (tv[2] = t)
        for n in 3:q
            tv[n] = 2t * tv[n-1] - tv[n-2]
        end
        for k in 1:q
            L[j, k] = sum(VI[a, k] * tv[a] for a in 1:q)
        end
    end
    return L
end
# B = A with the matrix P applied along axis d
function along!(B::Array{Float64,D}, P, A::Array{Float64,D}, d) where {D}
    @inbounds for I in CartesianIndices(B)
        s = 0.0
        for i in axes(P, 2)
            s += P[I[d], i] * A[CartesianIndex(Base.setindex(Tuple(I), i, d))]
        end
        B[I] = s
    end
    return B
end
# The largest |u - u_exact| (the norm of the difference for a vector field) at the nodes and off them (at the order-q
# Chebyshev tensor grid of every leaf, by the interpolant applied axis by axis, and at 8 random points of the
# reference box mapped into every leaf), of the nodal values u (column c the leaf bc.leaves[c], components in turn)
function errors(bc::BoxCode{D}, u::AbstractMatrix, F; node::Bool, off::Bool) where {D}
    q, C, nq = bc.order, bc.ncomp, length(bc.xhat)
    tree = bc.fmm.tree
    y = leaf_points(q, Float64; nodes=:chebyshev)
    P = lagrange(bc.VI, y)
    grid = vec([SVector{D,Float64}(ntuple(d -> y[I[d]], Val(D))) for I in CartesianIndices(ntuple(_ -> q, Val(D)))])
    rng = Xoshiro(1)
    rnd = [SVector{D,Float64}(2 .* rand(rng, D) .- 1) for _ in 1:8]
    R = [lagrange(bc.VI, [r[d] for r in rnd]) for d in 1:D]
    function chunk(cols)
        dims = ntuple(_ -> q, Val(D))
        U = [zeros(dims) for _ in 1:C]; V = [zeros(dims) for _ in 1:C]
        A1, A2 = zeros(dims), zeros(dims)
        en = eo = 0.0
        for c in cols
            i = bc.leaves[c]
            ctr, h = center(tree, i), width(tree, tree.level[i]) / 2
            for a in 1:C
                copyto!(U[a], view(u, (a-1)*nq+1:a*nq, c))
            end
            if node
                for j in 1:nq
                    ue = potential(F, ctr + h * bc.xhat[j])
                    en = max(en, sqrt(sum(abs2(U[a][j] - ue[a]) for a in 1:C)))
                end
            end
            off || continue
            for a in 1:C
                src = U[a]
                for d in 1:D
                    dst = d == D ? V[a] : isodd(d) ? A1 : A2
                    along!(dst, P, src, d)
                    src = dst
                end
            end
            for j in eachindex(grid)
                ue = potential(F, ctr + h * grid[j])
                eo = max(eo, sqrt(sum(abs2(V[a][j] - ue[a]) for a in 1:C)))
            end
            for m in eachindex(rnd)
                ue = potential(F, ctr + h * rnd[m])
                s = 0.0
                for a in 1:C
                    v = 0.0
                    for I in CartesianIndices(U[a])
                        v += U[a][I] * prod(ntuple(d -> R[d][m, I[d]], Val(D)))
                    end
                    s += abs2(v - ue[a])
                end
                eo = max(eo, sqrt(s))
            end
        end
        return en, eo
    end
    n = length(bc.leaves)
    tasks = [Threads.@spawn chunk(cols) for cols in Iterators.partition(1:n, cld(n, 4 * Threads.nthreads()))]
    r = fetch.(tasks)
    return maximum(first, r), maximum(last, r)
end

# ---- a case ----

# the best of at least 3 runs and mintime seconds, the best of `rounds` rounds with a GC and a pause between them
function steady(g, mintime, rounds, pause)
    t = Inf
    for r in 1:rounds
        r > 1 && (GC.gc(); sleep(pause))
        k, t0 = 0, time()
        while k < 3 || time() - t0 < mintime
            t = min(t, @elapsed g())
            k += 1
        end
    end
    return t
end

# the planner's plans of this run, by problem, tolerance and the levels' bounds (estimate's, reused by bb)
const PLANS = Dict{Any,Any}()
function run_case(pname, K, F, ::Val{D}, tol, spec, cfg, (lo, hi); warm=false) where {D}
    box = (zero(SVector{D,Float64}), 1.0)
    quiet(g) = Logging.with_logger(g, Logging.NullLogger())     # a forced depth leaves boxes unresolved: shown below
    pl = nothing
    tp = 0.0
    function plan(methods=nothing)
        orders = warm ? [something(cfg.orders, [6])[1]] : cfg.orders
        key = (pname, typeof(K), objectid(F), tol, lo, hi, warm, methods)
        haskey(PLANS, key) && return PLANS[key]
        t = @elapsed p = plan_boxcode(K, F; bbox=box, tol=tol, device=cfg.to, eltype=cfg.T, solves=cfg.solves,
                                      basis=cfg.basis, aggressive=cfg.aggressive, orders=orders, min_level=lo,
                                      max_level=hi, threaded=cfg.threaded, methods=methods)
        return PLANS[key] = (p, t)
    end
    bbs = split(spec, ":")
    if bbs[1] == "bb" && length(bbs) <= 2
        D == 3 || error("bb[:p] takes the planner's box code, in 3D; bb:q:p[:n] takes the rule's tree")
        pc, tp = plan([:cube])
        p = length(bbs) == 2 ? parse(Int, bbs[2]) : pc.p + 1
        tb = @elapsed bc = quiet(() -> BoxCode(BlackBox(K; p=p), F; bbox=box, tol=tol, order=pc.order, degree=pc.degree,
                                              refine_tol=pc.refine_tol, min_level=pc.min_level, max_level=pc.max_level,
                                              threaded=cfg.threaded))
        rt = pc.refine_tol
    elseif bbs[1] == "bb"
        s = parse.(Int, bbs[2:end])
        length(s) in (2, 3) || error("a black box box code is bb[:p] or bb:q:p[:n], not $spec")
        tb = @elapsed bc = quiet(() -> BoxCode(BlackBox(K; p=s[2]), F; bbox=box, tol=tol, order=s[1],
                                              degree=length(s) == 3 ? s[3] : nothing, min_level=lo, max_level=hi,
                                              threaded=cfg.threaded))
        rt = FlexibleFMM._refinement_slack(Val(D)) * tol
    elseif spec == "rule"
        tb = @elapsed bc = quiet(() -> BoxCode(K, F; bbox=box, tol=tol, min_level=lo, max_level=hi, threaded=cfg.threaded))
        rt = FlexibleFMM._refinement_slack(Val(D)) * tol
    elseif bbs[1] == "estimate"
        pl, tp = plan(length(bbs) == 1 ? nothing : [Symbol(bbs[2])])
        cfg.verbose && !warm && (show(stdout, MIME("text/plain"), pl); println())
        tb = @elapsed bc = BoxCode(pl)
        rt = pl.refine_tol
    else
        s = parse.(Int, split(spec, ":"))
        length(s) in (2, 3) || error("a box code is rule, estimate, q:p[:n], bb[:p] or bb:q:p[:n], not $spec")
        tb = @elapsed bc = quiet(() -> BoxCode(CubeKernelIndependent{D}(K; p=s[2]), F; bbox=box, tol=tol, order=s[1],
                                              degree=length(s) == 3 ? s[3] : nothing, min_level=lo, max_level=hi,
                                              threaded=cfg.threaded))
        rt = FlexibleFMM._refinement_slack(Val(D)) * tol
    end
    N = length(bc.density)
    if cfg.to === nothing
        local u, ws
        t1 = @elapsed (ws = BoxWorkspace(bc); u = similar(bc.density); volume_potential!(u, bc, bc.density, ws))
        t = steady(() -> volume_potential!(u, bc, bc.density, ws), cfg.mintime, cfg.rounds, cfg.pause)
        uh = u
    else
        local dbc, ud
        tb += @elapsed dbc = DeviceBoxCode(bc, cfg.to; eltype=cfg.T)      # as DeviceBoxCode(pl) for a plan
        fv = cfg.to(cfg.T.(bc.density))
        t1 = @elapsed (ud = similar(fv); volume_potential!(ud, dbc, fv))
        t = steady(() -> volume_potential!(ud, dbc, fv), cfg.mintime, cfg.rounds, cfg.pause)
        uh = Array(ud)
    end
    en, eo = cfg.err == "none" ? (NaN, NaN) : errors(bc, uh, F; node=cfg.err in ("node", "both"), off=cfg.err in ("off", "both"))
    warm && return nothing
    m = bc.fmm.method
    par = m isa KernelIndependent ? "ki$(m.nequiv)" : m isa BlackBox ? "bb$(FlexibleFMM.order(m))" : "p$(m.p)"
    unit = tol * bc.scale
    errs = (cfg.err in ("off", "both") ? @sprintf(" off %5.2f", eo / unit) : "") *
           (cfg.err in ("node", "both") ? @sprintf(" node %5.2f", en / unit) : "")
    @printf("%-9s tol %.0e %-9s | q %2d n %2s %-5s rt %.1e | L %2d leaves %8d N %10d | plan %6.2f build %6.2f first %7.4f run %8.4f s | %7.2f M/s",
            pname, tol, spec, bc.order, bc.degree === nothing ? "-" : string(bc.degree), par, rt,
            FlexibleFMM.nlevels(bc.fmm.tree), length(bc.leaves), N, tp, tb, t1, t, N / t / 1e6)
    cfg.to === nothing && @printf(" %6.3f /core", N / t / 1e6 / cfg.cores)
    isempty(errs) || print(" |", errs, " tol·scale")
    pl === nothing || @printf(" | pred run %8.4f off %5.2f%s%s", pl.predicted.time, pl.predicted.error / tol,
                              pl.method === :bb ? @sprintf(" cut %.1e", pl.cut) : "", pl.shipped ? " (shipped)" : "")
    isfinite(cfg.solves) && @printf(" | per solve %8.4f", (tp + tb) / cfg.solves + t)
    bc.unresolved > 0 && print(" | unresolved")
    println()
    flush(stdout)
    return nothing
end

# ---- the arguments ----

args = parse_kv(ARGS)
dim = parse(Int, get(args, "dim", "3"))
dim in (2, 3) || error("dim must be 2 or 3")
device = get(args, "device", "cpu")
device in ("cpu", "ka_cpu", "metal", "cuda") || error("device must be cpu, ka_cpu, metal or cuda")
# the device package is loaded at top level, in its own expression, so that the bindings are visible to what follows
if device == "metal"
    using Metal
elseif device == "cuda"
    using CUDA
end
to = device == "metal" ? MtlArray : device == "cuda" ? CuArray : device == "ka_cpu" ? identity : nothing
precision = get(args, "precision", device == "metal" ? "float32" : "float64")
precision in ("float32", "float64") || error("precision must be float32 or float64")
T = precision == "float32" ? Float32 : Float64
to === nothing && T !== Float64 && error("the host box code runs in Float64")
blas = get(args, "blas", Sys.isapple() ? "accelerate" : "openblas")
blas in ("openblas", "accelerate") || error("blas must be openblas or accelerate")
blas == "accelerate" && (use_accelerate() || error("Accelerate's ILP64 interface is not available"))
ints(s) = reduce(vcat, [occursin(":", a) ? collect(range(parse.(Int, split(a, ":"))...)) : [parse(Int, a)] for a in split(s, ",")])
problems = String.(split(get(args, "problem", dim == 2 ? "many,ring" : "paper,two,many"), ","))
tols = parse.(Float64, split(get(args, "tol", dim == 2 ? (T === Float32 ? "1e-4,1e-6" : "1e-6,1e-9") :
                                                         (T === Float32 ? "1e-3,1e-4" : "1e-4,1e-6")), ","))
# the trees' levels: uniform ones (level=), else the bounds of the adaptive ones
trees = haskey(args, "level") ? [(L, L) for L in ints(args["level"])] :
        [(parse(Int, get(args, "min_level", "3")), parse(Int, get(args, "max_level", "20")))]
ringmin = !haskey(args, "level") && !haskey(args, "min_level")     # the ring's min_level defaults to 4 (see its note)
ptrees(pname) = ringmin && startswith(pname, "ring") ? [(4, trees[1][2])] : trees
specs = String.(split(get(args, "plan", dim == 3 ? "rule,estimate" : "rule"), ","))
err = get(args, "err", "off")
err in ("off", "node", "both", "none") || error("err must be off, node, both or none")
cfg = (; to, T, err, solves=parse(Float64, get(args, "solves", "Inf")), basis=Symbol(get(args, "basis", "any")),
       aggressive=get(args, "aggressive", "false") == "true", orders=haskey(args, "orders") ? ints(args["orders"]) : nothing,
       threaded=get(args, "threaded", "true") == "true", verbose=get(args, "verbose", "false") == "true",
       mintime=parse(Float64, get(args, "mintime", "0.5")), rounds=parse(Int, get(args, "rounds", to === nothing ? "1" : "3")),
       pause=parse(Float64, get(args, "pause", "1")), cores=parse(Int, get(args, "cores", string(physical_cores()))))

println(config_line())
@printf("box code: dimension %d, %s in %s, threaded refinement %s, %s; run: best of ≥ 3 and %.2g s, %d round(s); rates per core over %d cores\n",
        dim, device == "cpu" ? "the host" : device, T, cfg.threaded,
        haskey(args, "level") ? "uniform trees of level " * join(first.(trees), ", ") :
            "levels $(trees[1][1]) to $(trees[1][2])" * (ringmin && any(startswith("ring"), problems) ? " (the ring's from 4)" : ""),
        cfg.mintime, cfg.rounds, cfg.cores)
wpath = get(args, "wisdom", "")
cal = String.(split(get(args, "calibrate", "false"), ","))
calk = [k == "stokes" ? Stokeslet3D() : Laplace3D() for k in split(get(args, "calibrate_kernels", "laplace"), ",")]
if "true" in cal
    println("calibrating (calibrate_boxcode) …"); flush(stdout)
    tc = @elapsed foreach(k -> calibrate_boxcode(; kernel=k, device=to, eltype=T), calk)
    @printf("calibrated in %.0f s\n", tc)
elseif !isempty(wpath)
    import_boxcode_wisdom(wpath)
    println("wisdom imported from ", wpath)
end
if "bb" in cal
    println("calibrating the black box (calibrate_boxcode(method=:bb)) …"); flush(stdout)
    tc = @elapsed foreach(k -> calibrate_boxcode(; kernel=k, device=to, eltype=T, method=:bb), calk)
    @printf("calibrated in %.0f s\n", tc)
end
("true" in cal || "bb" in cal) && !isempty(wpath) && (export_boxcode_wisdom(wpath); println("wisdom written to ", wpath))
if any(startswith("estimate"), specs) && dim == 3
    key = FlexibleFMM._session_key(to, T)
    for K in unique(first(problem(p, Val(dim))) for p in problems)
        w = try
            FlexibleFMM._plan_wisdom(key, K)
        catch e
            e isa ArgumentError || rethrow()
            println("wisdom: ", e.msg); nothing
        end
        w === nothing || println("wisdom of ", FlexibleFMM._kernel_name(K), " for ", key, ": ", w[2] ? "the shipped " : "this session's ", w[1],
                                 w[1].kernel == FlexibleFMM._kernel_name(K) ? "" : ", scaled")
    end
end
flush(stdout)

for pname in problems
    K, F = problem(pname, Val(dim))
    for spec in specs           # compilation (the build is specialized on the density), at a loose tolerance, untimed
        try
            run_case("", K, F, Val(dim), T === Float32 ? 1e-2 : 1e-3, spec, cfg, (3, 20); warm=true)
        catch e
            e isa ArgumentError || rethrow()
        end
    end
    for lev in ptrees(pname), tol in tols, spec in specs
        try
            run_case(pname, K, F, Val(dim), tol, spec, cfg, lev)
        catch e
            e isa ArgumentError || rethrow()
            @printf("%-9s tol %.0e %-9s | refused: %s\n", pname, tol, spec, e.msg)
        end
        GC.gc(true)
    end
end
