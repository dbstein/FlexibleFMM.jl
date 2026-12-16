# Shared helpers for the test suite: point distributions, comparison utilities, references,
# and (included at the end) the tree checks, the box-code problems and the operator checks.
# Every test file runs on its own after `include("test/testutils.jl")`.

using FlexibleFMM, Test, LinearAlgebra, StaticArrays, Random, ForwardDiff

const P2 = SVector{2,Float64}

max_relative_diff(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
max_abs_diff(a, b) = maximum(abs.(a .- b))
mrd(a, b) = maximum(norm.(a .- b)) / maximum(norm.(b))     # scalars, SVectors or SMatrices

# Point distributions in (or near) the unit square; all return Vector{P2}.
uniform_points(rng, N) = [P2(rand(rng), rand(rng)) for _ in 1:N]

function clustered_points(rng, N; nclusters=10, spread=0.01)
    centers = [P2(0.1 + 0.8rand(rng), 0.1 + 0.8rand(rng)) for _ in 1:nclusters]
    return [centers[1 + (i - 1) % nclusters] + spread * P2(randn(rng), randn(rng)) for i in 1:N]
end

function circle_points(rng, N; center=P2(0.5, 0.5), radius=0.4)
    θ = 2π .* rand(rng, N)
    return [center + radius * P2(cos(t), sin(t)) for t in θ]
end

line_points(rng, N) = [P2(rand(rng), 0.5 + 1e-3 * randn(rng)) for _ in 1:N]

one_quadrant_points(rng, N) = [P2(0.3rand(rng), 0.3rand(rng)) for _ in 1:N]

# Circle + a tight cluster + a sparse background: forces level restriction and ghosts.
function mixed_points(rng, N)
    nc = N ÷ 2
    nk = N ÷ 4
    nb = N - nc - nk
    c = circle_points(rng, nc; center=P2(0.5, 0.5), radius=0.3)
    k = [P2(0.9, 0.9) + 0.002 * P2(randn(rng), randn(rng)) for _ in 1:nk]
    b = uniform_points(rng, nb)
    return vcat(c, k, b)
end

duplicate_points(N) = fill(P2(0.3, 0.7), N)

const DISTRIBUTIONS = (
    uniform = uniform_points,
    clustered = clustered_points,
    circle = circle_points,
    line = line_points,
    one_quadrant = one_quadrant_points,
    mixed = mixed_points,
)

# 3D distributions in (or near) the unit cube; all return Vector{P3}.
const P3 = SVector{3,Float64}
uniform_points3(rng, N) = [rand(rng, P3) for _ in 1:N]

# ∫∫∫ 1/r has this antiderivative; a term with a vanishing factor is zero
function _rinv_antiderivative(x, y, z)
    r = sqrt(x^2 + y^2 + z^2)
    r == 0 && return 0.0
    lg(p, a, b) = p + r > 0.5r ? log(p + r) : log((a^2 + b^2) / (r - p))      # p + r without cancellation for p < 0
    acc = 0.0
    (x != 0 && y != 0) && (acc += x * y * lg(z, x, y))
    (y != 0 && z != 0) && (acc += y * z * lg(x, y, z))
    (z != 0 && x != 0) && (acc += z * x * lg(y, z, x))
    x != 0 && (acc -= x^2 / 2 * atan(y * z / (x * r)))
    y != 0 && (acc -= y^2 / 2 * atan(z * x / (y * r)))
    z != 0 && (acc -= z^2 / 2 * atan(x * y / (z * r)))
    return acc
end
# exact ∫_S 1/(4π|y - x|) dy over the cube of centre c and width ws
function laplace_cube_potential(x, c, ws)
    acc = 0.0
    for k3 in 0:1, k2 in 0:1, k1 in 0:1
        p = c .+ ws .* (P3(k1, k2, k3) .- 0.5) .- x
        acc += (-1)^(k1 + k2 + k3 + 1) * _rinv_antiderivative(p[1], p[2], p[3])
    end
    return acc / (4π)
end
function clustered_points3(rng, N; nclusters=10, spread=0.01)
    centers = [0.1 .+ 0.8 .* rand(rng, P3) for _ in 1:nclusters]
    return [centers[1 + (i - 1) % nclusters] + spread * randn(rng, P3) for i in 1:N]
end
sphere_points(rng, N; center=P3(0.5, 0.5, 0.5), radius=0.4) = [center + radius * normalize(randn(rng, P3)) for _ in 1:N]
# a curve (the fibre case): a jittered helix through the cube
helix_points(rng, N) = [P3(0.5 + 0.3cos(θ), 0.5 + 0.3sin(θ), 0.05 + 0.9θ / (6π)) + 1e-3 * randn(rng, P3) for θ in 6π .* rand(rng, N)]
one_octant_points(rng, N) = [0.3 * rand(rng, P3) for _ in 1:N]
# sphere + a tight cluster + a sparse background: forces level restriction and ghosts
function mixed_points3(rng, N)
    ns = N ÷ 2
    nk = N ÷ 4
    s = sphere_points(rng, ns; radius=0.3)
    k = [P3(0.9, 0.9, 0.9) + 0.002 * randn(rng, P3) for _ in 1:nk]
    return vcat(s, k, uniform_points3(rng, N - ns - nk))
end
const DISTRIBUTIONS3 = (
    uniform = uniform_points3,
    clustered = clustered_points3,
    sphere = sphere_points,
    helix = helix_points,
    one_octant = one_octant_points,
    mixed = mixed_points3,
)

# One Dual type for the whole suite (tag :test, one partial), so that each dual pipeline
# compiles once per session.
const TDual = ForwardDiff.Dual{:test,Float64,1}
tdual(x, dx) = ForwardDiff.Dual{:test}(x, dx)
dvals(u) = [ForwardDiff.value.(x) for x in u]          # a dual result's values
dparts(u) = [ForwardDiff.partials.(x, 1) for x in u]   # and its first partials

# 200 of N indices, evenly spaced: the targets of a direct-sum reference
spread_idx(N) = round.(Int, range(1, N; length=200))

# The direct sum over all sources at the sources `idx`, self term excluded: a reference at
# a few hundred points instead of all N.
function direct_self_at(K, sources, τ, idx; output=Potential())
    z = zero(FlexibleFMM._potential_eltype(K, sources, τ, sources, output))
    return [FlexibleFMM._direct_target(K, sources, τ, sources[j], j, z, output) for j in idx]
end

include(joinpath(@__DIR__, "tree_checks.jl"))
include(joinpath(@__DIR__, "box_problems.jl"))
include(joinpath(@__DIR__, "operator_checks.jl"))
