# The 2D calibration sweep on Metal, Float32 (plans and device); T 1e-2 … 1e-4, the calibrated parameter only. ARGS: problem, method (ki | sq), [orders]
#     julia --project=bench/gpu -t 12 bench/volume/compare/calibration/metal/sweep2d_metal.jl <problem> <ki|sq>
# parameter at its calibrated value for T and one step either side, the refinement's tolerance t_ref = c·T,
# c = 10^(k/2), k = 0 … 6, and orders 4 … 16: the leaves, the error over all nodes (relative to the plan's
# scale and to max|u|), one application (best of 3, at least 0.2 s) and the build. Each (q, parameter) runs
# coarse to fine and stops after an application over 2 s. ARGS: problem, method (ki | sq), [orders]
using LinearAlgebra, FlexibleFMM, StaticArrays, Printf, Random, Metal
using FlexibleFMM: BoxWorkspace, method_for_tolerance
import Logging
const SLACK = isdefined(FlexibleFMM, :_refinement_slack) ? FlexibleFMM._refinement_slack(Val(2)) : 1.0
const P2 = SVector{2,Float64}
# u = Σ a·exp(-|x-c|²/σ²), f = -Δu
struct Gaussians{V}; g::V; end
function (m::Gaussians)(x, y)
    s = 0.0
    for (c, σ, a) in m.g
        r2 = (x - c[1])^2 + (y - c[2])^2
        r2 < 40σ^2 && (s += a * (4 / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return s
end
potential(m::Gaussians, x) = sum(((c, σ, a),) -> (r2 = sum(abs2, x - c); r2 < 40σ^2 ? a * exp(-r2 / σ^2) : 0.0), m.g)
# u = exp(-|x-c|²/σ²)·cos(k·x)
struct Packet; c::P2; σ::Float64; k::P2; end
function (m::Packet)(x, y)
    X = P2(x, y); d = X - m.c; r2 = dot(d, d); σ = m.σ
    r2 < 40σ^2 || return 0.0
    g = exp(-r2 / σ^2); ph = dot(m.k, X)
    return -g * ((4r2 / σ^4 - 4 / σ^2 - dot(m.k, m.k)) * cos(ph) + 4 / σ^2 * dot(d, m.k) * sin(ph))
end
potential(m::Packet, x) = (d = x - m.c; r2 = dot(d, d); r2 < 40m.σ^2 ? exp(-r2 / m.σ^2) * cos(dot(m.k, x)) : 0.0)
# the Stokes flow of the tests: u = ∇⊥ψ, ψ = Σ a·exp(-|x-c|²/σ²), pressure Σ b·exp(…)
struct Flow{V}; g::V; end
function (m::Flow)(x, y)
    return sum(m.g) do (c, σ, a, b)
        d = P2(x, y) - c; r2 = dot(d, d); g = exp(-r2 / σ^2)
        gΔ = a * g * (16 / σ^4 - 8r2 / σ^6) * d
        -P2(gΔ[2], -gΔ[1]) - 2b / σ^2 * g * d
    end
end
potential(m::Flow, x) = sum(m.g) do (c, σ, a, b)
    d = x - c; gψ = -2a / σ^2 * exp(-dot(d, d) / σ^2) * d
    P2(gψ[2], -gψ[1])
end
function many2()
    rng = MersenneTwister(2)
    return Gaussians([(P2(0.25 + 0.5rand(rng), 0.25 + 0.5rand(rng)), exp10(-2.3 + 0.9rand(rng)), (rand(rng) < 0.5 ? -1 : 1) * (0.5 + rand(rng)))
                      for _ in 1:60])                                    # σ in 0.005 … 0.04, centres in [0.25, 0.75]²
end
const PROB = ARGS[1]
const K, F = PROB == "paper2" ? (Laplace2D(Float32), Gaussians([(P2(0.5, 0.5), 1 / sqrt(120), 1.0)])) :
             PROB == "two2" ? (Laplace2D(Float32), Gaussians([(P2(0.40, 0.45), 0.06, 1.0), (P2(0.62, 0.57), 0.03, 0.7)])) :
             PROB == "multi2" ? (Laplace2D(Float32), Gaussians([(P2(0.5, 0.5), 0.09, 1.0), (P2(0.31, 0.62), 0.008, 0.5)])) :
             PROB == "packet2" ? (Laplace2D(Float32), Packet(P2(0.5, 0.5), 0.09, P2(25.0, 10.0))) :
             PROB == "flow2" ? (Stokeslet2D(Float32), Flow([(P2(0.40, 0.45), 0.05, 1.0, 0.7), (P2(0.66, 0.58), 0.02, 0.5, -1.0)])) :
             PROB == "many2" ? (Laplace2D(Float32), many2()) : error("problem")
const M = ARGS[2] == "ki" ? KernelIndependent : ARGS[2] == "sq" ? SquareKernelIndependent : error("method")
const QS = length(ARGS) >= 3 ? eval(Meta.parse(ARGS[3])) : 4:16
param(m::KernelIndependent) = m.nequiv
param(m) = m.p
withparam(n) = M === KernelIndependent ? KernelIndependent(K; nequiv=n) : SquareKernelIndependent(K; p=n)
const STEP = M === KernelIndependent ? 4 : 2
todo = Set{Tuple{Int,Int,Int}}()
for kT in 4:8
    n0 = param(method_for_tolerance(M, K, exp10(-kT / 2)))
    for n in (n0,), ck in 0:6, q in QS
        n >= (M === KernelIndependent ? 8 : 4) && kT - ck >= 1 && push!(todo, (q, n, kT - ck))
    end
end
nx(bc) = length(bc.xhat)
function best(g)
    g(); t = Inf; t0 = time(); k = 0
    while k < 3 || time() - t0 < 0.2
        t = min(t, @elapsed g()); k += 1
    end
    return t
end
# f in Float32 at the nodes: a Float32 plan, the only kind Metal takes (its tree's coordinates)
F32(x, y) = Float32.(F(x, y))
function bestdev(g)
    g(); Metal.synchronize(); t = Inf; t0 = time(); k = 0
    while k < 3 || time() - t0 < 0.2
        t = min(t, @elapsed (g(); Metal.synchronize())); k += 1
    end
    return t
end
for (q, n) in sort(unique((a, b) for (a, b, _) in todo))
    for kt in sort([k for (a, b, k) in todo if a == q && b == n])
        t = exp10(-kt / 2)
        t / SLACK < 500eps(Float32) && continue          # below what a Float32 plan takes
        local bc
        tb = @elapsed bc = Logging.with_logger(Logging.NullLogger()) do
            BoxCode(withparam(n), F32; bbox=(SVector(0f0, 0f0), 1f0), tol=Float32(t / SLACK), order=q, threaded=true)
        end
        N = length(bc.density)
        if N > 3e7
            @printf("%-7s q %2d p %2d tref %.1e | skipped: %d leaves, %d unknowns\n", PROB, q, n, t, length(bc.leaves), N)
            break
        end
        dbc = DeviceBoxCode(bc, MtlArray); fv = MtlArray(bc.density); u = similar(fv)
        ta = bestdev(() -> volume_potential!(u, dbc, fv))
        uh = Array(u)
        ue = [potential(F, Float64.(x)) for x in box_nodes(bc)]
        e = K isa Stokeslet2D ? maximum(norm(P2(uh[i, c], uh[i+nx(bc), c]) - ue[i, c]) for c in axes(uh, 2), i in 1:nx(bc)) :
                                maximum(abs, uh - ue)
        umax = maximum(norm, ue)
        @printf("%-7s q %2d p %2d tref %.1e | leaves %7d N %9d | err/scale %.2e err/umax %.2e scale %.3e | apply %.3e build %.2f%s\n",
                PROB, q, n, t, length(bc.leaves), N, e / bc.scale, e / umax, bc.scale, ta, tb, bc.unresolved > 0 ? " unresolved" : "")
        flush(stdout)
        dbc = nothing; GC.gc(false)
        ta > 2 && break
    end
end
