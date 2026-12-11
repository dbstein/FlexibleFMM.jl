# The Stokes flows of the planner's error model: the Laplace calibration problems of bench/volume/bench.jl (multi,
# packet, off, aniso) and two more (flow, the bench's own; many, its 60 Gaussians) as flows. For a scalar ψ and
# g = -Δψ (the Laplace problem's potential and density), u = ∇ψ × e is divergence free with -Δu = ∇g × e, so u is
# the Stokeslet potential of f = ∇g × e + ∇p for any pressure p that decays: here Gaussians b·exp(-|x - c|²/σ²).
# The derivatives are ForwardDiff's of the closed forms; ψ and g are cut off where exp(-e) < exp(-40), as the
# bench's.
using FlexibleFMM, StaticArrays, LinearAlgebra, Random
import ForwardDiff

const E3 = normalize(SVector(1.0, 2.0, -1.0))

# ψ and g = -Δψ of a sum of Gaussians a·exp(-|x - c|²/σ²)
struct Gaussians; g::Vector{Tuple{SVector{3,Float64},Float64,Float64}}; end
psi(m::Gaussians, x) = sum(((c, σ, a),) -> (r2 = sum(abs2, x - c); r2 < 40σ^2 ? a * exp(-r2 / σ^2) : zero(r2)), m.g)
lap(m::Gaussians, x) = sum(((c, σ, a),) -> (r2 = sum(abs2, x - c);
                                            r2 < 40σ^2 ? a * (6 / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2) : zero(r2)), m.g)
# exp(-|x - c|²/σ²)·cos(k·x)
struct Packet; c::SVector{3,Float64}; σ::Float64; k::SVector{3,Float64}; end
psi(m::Packet, x) = (d = x - m.c; r2 = dot(d, d); r2 < 40m.σ^2 ? exp(-r2 / m.σ^2) * cos(dot(m.k, x)) : zero(r2))
function lap(m::Packet, x)
    d = x - m.c; r2 = dot(d, d); σ = m.σ
    r2 < 40σ^2 || return zero(r2)
    g = exp(-r2 / σ^2); ph = dot(m.k, x)
    return -g * ((4r2 / σ^4 - 6 / σ^2 - dot(m.k, m.k)) * cos(ph) + 4 / σ^2 * dot(d, m.k) * sin(ph))
end
# exp(-Σ (x_i - c_i)²/s_i²)
struct Aniso; c::SVector{3,Float64}; s::SVector{3,Float64}; end
psi(m::Aniso, x) = (d = x - m.c; e = sum(d .^ 2 ./ m.s .^ 2); e < 40 ? exp(-e) : zero(e))
lap(m::Aniso, x) = (d = x - m.c; e = sum(d .^ 2 ./ m.s .^ 2); e < 40 ? -exp(-e) * sum(4 .* d .^ 2 ./ m.s .^ 4 .- 2 ./ m.s .^ 2) : zero(e))

# the flow of ψ with pressures (c, σ, b): f(x, y, z) the density, potential(F, x) the exact u
struct Flow{M}; m::M; p::Vector{Tuple{SVector{3,Float64},Float64,Float64}}; end
function (F::Flow)(x::Vararg{Real,3})
    X = SVector{3,Float64}(x)
    v = cross(ForwardDiff.gradient(y -> lap(F.m, y), X), E3)
    for (c, σ, b) in F.p
        d = X - c; r2 = dot(d, d)
        r2 < 40σ^2 && (v -= 2b / σ^2 * exp(-r2 / σ^2) * d)
    end
    return v
end
potential(F::Flow, x::SVector{3,Float64}) = cross(ForwardDiff.gradient(y -> psi(F.m, y), x), E3)

P3(v...) = SVector{3,Float64}(v)
function many3(n=60, seed=1)                       # bench/volume/bench.jl's 60 Gaussians
    rng = MersenneTwister(seed)
    return Gaussians([(SVector{3}(0.3 .+ 0.4 .* rand(rng, 3)), 0.005 * 8^rand(rng), randn(rng)) for _ in 1:n])
end
const FLOWS = Dict(
    "multi" => Flow(Gaussians([(P3(0.5, 0.5, 0.5), 0.09, 1.0), (P3(0.31, 0.62, 0.47), 0.008, 0.5)]), [(P3(0.5, 0.5, 0.5), 0.09, 0.7)]),
    "packet" => Flow(Packet(P3(0.5, 0.5, 0.5), 0.09, P3(25.0, 10.0, 5.0)), [(P3(0.5, 0.5, 0.5), 0.09, 0.7)]),
    "off" => Flow(Gaussians([(P3(0.2, 0.8, 0.2), 0.03, 1.0)]), [(P3(0.2, 0.8, 0.2), 0.03, -0.7)]),
    "aniso" => Flow(Aniso(P3(0.5, 0.45, 0.55), P3(0.09, 0.035, 0.015)), [(P3(0.5, 0.45, 0.55), 0.035, 0.7)]),
    "flow" => Flow(Gaussians([(P3(0.40, 0.45, 0.52), 0.06, 1.0), (P3(0.62, 0.57, 0.44), 0.035, 0.6)]),
                   [(P3(0.40, 0.45, 0.52), 0.06, 0.7), (P3(0.62, 0.57, 0.44), 0.035, -1.0)]),
    "many" => Flow(many3(), [(P3(0.5, 0.5, 0.5), 0.05, 0.7)]))
const CALIBRATION = ("multi", "packet", "off", "aniso")
const BOX = (zero(SVector{3,Float64}), 1.0)
