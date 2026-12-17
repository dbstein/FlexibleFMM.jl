# The box-code problems with exact solutions, shared by the host and device box-code tests:
# Gaussian sums u with f = -Δu (Laplace, 2D and 3D) and Stokes flows (u, p) with f = -Δu + ∇p.

# u = Σ a·exp(-|x - c|²/σ²) and f = -Δu; in free space u is the volume potential of f
# (every Gaussian is below 1e-16 at the boundary of the unit square)
const BOX_GAUSSIANS = ((P2(0.40, 0.45), 0.05, 1.0), (P2(0.70, 0.60), 0.002, 1.0))
box_u(x, y) = sum(a * exp(-((x - c[1])^2 + (y - c[2])^2) / σ^2) for (c, σ, a) in BOX_GAUSSIANS)
box_f(x, y) = sum(a * (4 / σ^2 - 4 * ((x - c[1])^2 + (y - c[2])^2) / σ^4) * exp(-((x - c[1])^2 + (y - c[2])^2) / σ^2)
                  for (c, σ, a) in BOX_GAUSSIANS)
const UNIT_BOX = (P2(0, 0), 1.0)

# u = Σ a·exp(-|x - c|²/σ²) and f = -Δu, below 1e-14 at the boundary of the unit cube
const BOX3_GAUSSIANS = ((P3(0.40, 0.45, 0.52), 0.06, 1.0), (P3(0.62, 0.57, 0.44), 0.03, 0.7))
_r2(x, y, z, c) = (x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2
box3_u(x, y, z) = sum(a * exp(-_r2(x, y, z, c) / σ^2) for (c, σ, a) in BOX3_GAUSSIANS)
box3_f(x, y, z) = sum(a * (6 / σ^2 - 4 * _r2(x, y, z, c) / σ^4) * exp(-_r2(x, y, z, c) / σ^2) for (c, σ, a) in BOX3_GAUSSIANS)
const UNIT_CUBE = (P3(0, 0, 0), 1.0)


# u = ∇^⊥ψ in two dimensions and ∇ψ × e in three, ψ a sum of Gaussians a·exp(-|x - c|²/σ²), and a pressure
# p of Gaussians b·exp(-|x - c|²/σ²): f = -Δu + ∇p, and in free space u is the volume potential of f with
# the Stokeslet. ∇Δ of the Gaussian g is g·(x - c)·(4(D + 2)/σ⁴ - 8|x - c|²/σ⁶).
const STOKES2_GAUSSIANS = ((P2(0.40, 0.45), 0.05, 1.0, 0.7), (P2(0.66, 0.58), 0.02, 0.5, -1.0))
const STOKES3_GAUSSIANS = ((P3(0.40, 0.45, 0.52), 0.06, 1.0, 0.7), (P3(0.62, 0.57, 0.44), 0.035, 0.6, -1.0))
const STOKES3_AXIS = normalize(P3(1, 2, -1))
function stokes2_u(x, y)
    return sum(STOKES2_GAUSSIANS) do (c, σ, a, b)
        d = SVector(x, y) - c
        gψ = -2a / σ^2 * exp(-dot(d, d) / σ^2) * d                # ∇ψ
        SVector(gψ[2], -gψ[1])
    end
end
function stokes2_f(x, y)
    return sum(STOKES2_GAUSSIANS) do (c, σ, a, b)
        d = SVector(x, y) - c
        r2 = dot(d, d)
        g = exp(-r2 / σ^2)
        gΔ = a * g * (16 / σ^4 - 8r2 / σ^6) * d                   # ∇Δψ
        -SVector(gΔ[2], -gΔ[1]) - 2b / σ^2 * g * d
    end
end
function stokes3_u(x, y, z)
    return sum(STOKES3_GAUSSIANS) do (c, σ, a, b)
        d = SVector(x, y, z) - c
        cross(-2a / σ^2 * exp(-dot(d, d) / σ^2) * d, STOKES3_AXIS)
    end
end
function stokes3_f(x, y, z)
    return sum(STOKES3_GAUSSIANS) do (c, σ, a, b)
        d = SVector(x, y, z) - c
        r2 = dot(d, d)
        g = exp(-r2 / σ^2)
        -cross(a * g * (20 / σ^4 - 8r2 / σ^6) * d, STOKES3_AXIS) - 2b / σ^2 * g * d
    end
end
# the values of a vector field at the leaves' nodes as the box code holds them: component major
function nodal(g, X::Matrix{SVector{D,T}}) where {D,T}
    C = length(g(X[1]...))
    return reshape([g(X[j, c]...)[a] for j in axes(X, 1), a in 1:C, c in axes(X, 2)], C * size(X, 1), size(X, 2))
end
