# The problems and plans shared by boxcode_stages.jl and boxcode_parts.jl.
using FlexibleFMM, StaticArrays, Random, Printf, LinearAlgebra
using FlexibleFMM: BoxWorkspace, VolumeS2M, upward_pass!, downward_pass!, _near!, _far!, _set_densities!, _by_component!
include(joinpath(@__DIR__, "..", "common.jl"))

struct Gaussians{V}; g::V; end
function (m::Gaussians)(x::Vararg{Real,D}) where {D}
    s = 0.0
    for (c, σ, a) in m.g
        r2 = sum(abs2, SVector(x) .- c)
        r2 < 40σ^2 && (s += a * (2D / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return s
end
struct Flow{V}; g::V; end
rot(v::SVector{3}) = cross(v, normalize(SVector(1.0, 2.0, -1.0)))
function (m::Flow)(x::Vararg{Real,D}) where {D}
    return sum(m.g) do (c, σ, a, b)
        d = SVector(x) .- c; r2 = dot(d, d); g = exp(-r2 / σ^2)
        -rot(a * g * (4 * (D + 2) / σ^4 - 8 * r2 / σ^6) * d) - 2b / σ^2 * g * d
    end
end
function many(n, seed)
    rng = MersenneTwister(seed)
    return Gaussians([(SVector{3}(0.3 .+ 0.4 .* rand(rng, 3)), 0.005 * 8^rand(rng), randn(rng)) for _ in 1:n])
end
P(v...) = SVector{3,Float64}(v)
const PROBLEMS = Dict(
    "paper" => (Laplace3D(), Gaussians([(P(0.5, 0.5, 0.5), 1 / sqrt(160), 1.0)])),
    "two" => (Laplace3D(), Gaussians([(P(0.40, 0.45, 0.52), 0.06, 1.0), (P(0.62, 0.57, 0.44), 0.03, 0.7)])),
    "many" => (Laplace3D(), many(60, 1)),
    "flow" => (Stokeslet3D(), Flow([(P(0.40, 0.45, 0.52), 0.06, 1.0, 0.7), (P(0.62, 0.57, 0.44), 0.035, 0.6, -1.0)])),
    # larger, for scale: four times as many Gaussians, and the flow of many's (as bench/volume/bench.jl's flowmany)
    "many240" => (Laplace3D(), many(240, 1)),
    "flowmany" => (Stokeslet3D(), Flow([(c, σ, a, a / 2) for (c, σ, a) in many(60, 1).g])))
const CASES = [("paper", 1e-3), ("two", 1e-5), ("many", 1e-5), ("flow", 1e-5)]
const PLANS = get(ENV, "PLANS", joinpath(@__DIR__, "logs", "boxcode_stages_plans.txt"))
box = (zero(SVector{3,Float64}), 1.0)


# the box codes of the plans in PLANS whose names are in `only`: (name, tol, box code)
function stage_cases(only)
    out = []
    for line in eachline(PLANS)
        s = split(line)
        name, tol = s[1], parse(Float64, s[2])
        name in only || continue
        q, n, p = parse.(Int, s[3:5])
        rt, lo, hi = parse(Float64, s[6]), parse(Int, s[7]), parse(Int, s[8])
        K, F = PROBLEMS[name]
        bc = BoxCode(CubeKernelIndependent{3}(K; p=p), F; bbox=box, tol=tol, order=q, degree=n == 0 ? nothing : n,
                     refine_tol=rt, min_level=lo, max_level=hi)
        push!(out, (name, tol, bc))
    end
    return out
end
