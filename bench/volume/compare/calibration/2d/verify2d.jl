# Per T on decades 1e-2 … 1e-12: the plan before the calibration (old order rule, refinement at T) against the
# new (order s + 4 within 8:16, refinement at c·T), same calibrated parameter, alternating, best of 5; errors over T.
# ARGS: problem, method (ki | sq), c

using LinearAlgebra, FlexibleFMM, StaticArrays, Printf, Random
use_accelerate() || error("no Accelerate")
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
const K, F = PROB == "paper2" ? (Laplace2D(), Gaussians([(P2(0.5, 0.5), 1 / sqrt(120), 1.0)])) :
             PROB == "two2" ? (Laplace2D(), Gaussians([(P2(0.40, 0.45), 0.06, 1.0), (P2(0.62, 0.57), 0.03, 0.7)])) :
             PROB == "multi2" ? (Laplace2D(), Gaussians([(P2(0.5, 0.5), 0.09, 1.0), (P2(0.31, 0.62), 0.008, 0.5)])) :
             PROB == "packet2" ? (Laplace2D(), Packet(P2(0.5, 0.5), 0.09, P2(25.0, 10.0))) :
             PROB == "flow2" ? (Stokeslet2D(), Flow([(P2(0.40, 0.45), 0.05, 1.0, 0.7), (P2(0.66, 0.58), 0.02, 0.5, -1.0)])) :
             PROB == "many2" ? (Laplace2D(), many2()) : error("problem")
const M = ARGS[2] == "ki" ? KernelIndependent : SquareKernelIndependent
const C = parse(Float64, ARGS[3])
old_order(T) = clamp(2ceil(Int, 2 / 3 * log10(1 / T) - 1e-9), 4, 16)     # the 2D order rule before the calibration
qnew(T) = clamp(2ceil(Int, 2 / 3 * log10(1 / T) - 1e-9) + 4, 8, 16)
nx(bc) = length(bc.xhat)
function plan(T, q, c)
    bc = Logging.with_logger(Logging.NullLogger()) do
        BoxCode(method_for_tolerance(M, K, T), F; bbox=(P2(0, 0), 1.0), tol=c * T / SLACK, order=q, threaded=true)
    end
    ws = BoxWorkspace(bc); u = similar(bc.density)
    g = () -> volume_potential!(u, bc, bc.density, ws)
    g()
    ue = [potential(F, x) for x in box_nodes(bc)]
    e = K isa Stokeslet2D ? maximum(norm(P2(u[i, k], u[i+nx(bc), k]) - ue[i, k]) for k in axes(u, 2), i in 1:nx(bc)) : maximum(abs, u - ue)
    return bc, g, e / bc.scale
end
reps(g) = (n = 1; t = @elapsed g(); while t * n < 0.05; n *= 2; t = @elapsed g(); end; max(n, 1))
for kT in 4:2:24
    T = exp10(-kT / 2)
    b0, g0, e0 = plan(T, old_order(T), 1.0)
    b1, g1, e1 = plan(T, qnew(T), C)
    n0, n1 = reps(g0), reps(g1)
    t0 = t1 = Inf
    for _ in 1:5
        t0 = min(t0, (@elapsed(for _ in 1:n0; g0(); end)) / n0)
        t1 = min(t1, (@elapsed(for _ in 1:n1; g1(); end)) / n1)
    end
    @printf("%-7s T %.0e | old q %2d leaves %6d err/T %.2f apply %.3e | new q %2d leaves %6d err/T %.2f apply %.3e | speedup %.2f\n",
            PROB, T, b0.order, length(b0.leaves), e0 / T, t0, b1.order, length(b1.leaves), e1 / T, t1, t0 / t1)
    flush(stdout)
end
