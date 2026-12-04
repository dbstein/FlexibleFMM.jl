# Verification of the refinement constant: per problem and T, the current plan (rule at T) and the new (rule at c·T),
# same p and order (those of T), alternating per case, best of 5 applications each. ARGS: problem, many3.txt, c
using LinearAlgebra, FlexibleFMM, StaticArrays, Printf
use_accelerate() || error("no Accelerate")
using FlexibleFMM: BoxWorkspace
import Logging
# BoxCode refines at _refinement_slack·tol (10 in 3D since the calibration, 1 before): undone here, so that
# the refinement's tolerance is the one given
const SLACK = isdefined(FlexibleFMM, :_refinement_slack) ? FlexibleFMM._refinement_slack(Val(3)) : 1.0
struct Gaussians{V}; g::V; end
function (m::Gaussians)(x::Vararg{Real,3})
    s = 0.0
    for (c, σ, a) in m.g
        r2 = sum(abs2, SVector(x) .- c)
        r2 < 40σ^2 && (s += a * (6 / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return s
end
potential(m::Gaussians, x) = sum(((c, σ, a),) -> (r2 = sum(abs2, x - c); r2 < 40σ^2 ? a * exp(-r2 / σ^2) : 0.0), m.g)
# u = A·exp(-|x-c|²/σ²)·cos(k·x), f = -Δu
struct Packet; c::SVector{3,Float64}; σ::Float64; k::SVector{3,Float64}; end
function (m::Packet)(x::Vararg{Real,3})
    d = SVector(x) .- m.c; r2 = dot(d, d); σ = m.σ
    r2 < 40σ^2 || return 0.0
    g = exp(-r2 / σ^2); ph = dot(m.k, SVector(x))
    return -g * ((4r2 / σ^4 - 6 / σ^2 - dot(m.k, m.k)) * cos(ph) + 4 / σ^2 * dot(d, m.k) * sin(ph))
end
potential(m::Packet, x) = (d = x - m.c; r2 = dot(d, d); r2 < 40m.σ^2 ? exp(-r2 / m.σ^2) * cos(dot(m.k, x)) : 0.0)
struct Flow{V}; g::V; end
rot(v::SVector{3}) = cross(v, normalize(SVector(1.0, 2.0, -1.0)))
function (m::Flow)(x::Vararg{Real,3})
    return sum(m.g) do (c, σ, a, b)
        d = SVector(x) .- c; r2 = dot(d, d); g = exp(-r2 / σ^2)
        -rot(a * g * (4 * 5 / σ^4 - 8 * r2 / σ^6) * d) - 2b / σ^2 * g * d
    end
end
potential(m::Flow, x) = sum(rot(-2a / σ^2 * exp(-sum(abs2, x - c) / σ^2) * (x - c)) for (c, σ, a, b) in m.g)
const PROB = ARGS[1]
const K, F = PROB == "paper" ? (Laplace3D(), Gaussians([(SVector(0.5, 0.5, 0.5), 1 / sqrt(160), 1.0)])) :
             PROB == "two3" ? (Laplace3D(), Gaussians([(SVector(0.40, 0.45, 0.52), 0.06, 1.0), (SVector(0.62, 0.57, 0.44), 0.03, 0.7)])) :
             PROB == "multi" ? (Laplace3D(), Gaussians([(SVector(0.5, 0.5, 0.5), 0.09, 1.0), (SVector(0.31, 0.62, 0.47), 0.008, 0.5)])) :
             PROB == "packet" ? (Laplace3D(), Packet(SVector(0.5, 0.5, 0.5), 0.09, SVector(25.0, 10.0, 5.0))) :
             PROB == "flow3" ? (Stokeslet3D(), Flow([(SVector(0.40, 0.45, 0.52), 0.06, 1.0, 0.7), (SVector(0.62, 0.57, 0.44), 0.035, 0.6, -1.0)])) :
             PROB == "many3" ? (Laplace3D(), Gaussians([(SVector(v[1], v[2], v[3]), v[4], v[5]) for v in
                                (parse.(Float64, split(l)) for l in eachline(ARGS[2]) if !isempty(strip(l)))])) : error("problem")
using FlexibleFMM: default_order, method_for_tolerance
const C = parse(Float64, ARGS[3])
best(g, k=5) = (g(); minimum(@elapsed(g()) for _ in 1:k))
function run(T, tr)
    m = method_for_tolerance(CubeKernelIndependent{3}, K, T)
    bc = Logging.with_logger(Logging.NullLogger()) do
        BoxCode(m, F; bbox=(SVector(0.0, 0.0, 0.0), 1.0), tol=min(tr, 0.5) / SLACK, order=default_order(T, Val(3)), threaded=true)
    end
    ws = BoxWorkspace(bc); u = similar(bc.density)
    ta = best(() -> volume_potential!(u, bc, bc.density, ws))
    ue = [potential(F, x) for x in box_nodes(bc)]
    nx = length(bc.xhat)
    e = K isa Stokeslet3D ? maximum(norm(SVector(u[i, c], u[i+nx, c], u[i+2nx, c]) - ue[i, c]) for c in axes(u, 2), i in 1:nx) :
                            maximum(abs, u - ue)
    return length(bc.leaves), e / bc.scale, ta, bc.order, m
end
run(1e-3, 1e-3)                                                  # compile
for T in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
    a = run(T, T); b = run(T, C * T)
    @printf("%-6s T %.0e q %2d %s | c 1: %7d leaves err/T %.2f %8.4f s | c %g: %7d leaves err/T %.2f %8.4f s | speedup %.2f\n",
            PROB, T, a[4], a[5], a[1], a[2] / T, a[3], C, b[1], b[2] / T, b[3], a[3] / b[3])
    flush(stdout)
end
