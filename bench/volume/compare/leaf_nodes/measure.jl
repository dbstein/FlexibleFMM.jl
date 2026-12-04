# Gauss–Legendre leaf nodes against Chebyshev ones: application time (best of 3), downward pass
# and near field, relative error against the exact u. ARGS: problem (many3:<path> | two3 | paper),
# the nodes (legendre, chebyshev, or both as legendre,chebyshev: each case on each, alternating),
# then cases tol:q:p[:n], n omitted for the tensor basis
using LinearAlgebra, FlexibleFMM, StaticArrays, Printf
use_accelerate()
using FlexibleFMM: BoxWorkspace, _near!, downward_pass!
import Logging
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
const PROB = ARGS[1]
const NODES = Symbol.(split(ARGS[2], ","))
const F = PROB == "two3" ? Gaussians([(SVector(0.40, 0.45, 0.52), 0.06, 1.0), (SVector(0.62, 0.57, 0.44), 0.03, 0.7)]) :
          PROB == "paper" ? Gaussians([(SVector(0.5, 0.5, 0.5), 1 / sqrt(160), 1.0)]) :
          Gaussians([(SVector(v[1], v[2], v[3]), v[4], v[5]) for v in
                     (parse.(Float64, split(l)) for l in eachline(split(PROB, ":"; limit=2)[2]) if !isempty(strip(l)))])
best(g, k=3) = (g(); minimum(@elapsed(g()) for _ in 1:k))
for a in ARGS[3:end], nodes in NODES
    s = split(a, ":")
    tol, q, p = parse(Float64, s[1]), parse(Int, s[2]), parse(Int, s[3])
    n = length(s) >= 4 ? parse(Int, s[4]) : nothing
    bc = Logging.with_logger(Logging.NullLogger()) do
        BoxCode(CubeKernelIndependent{3}(Laplace3D(); p=p), F; bbox=(SVector(0.0, 0.0, 0.0), 1.0), tol=tol, order=q, degree=n,
                nodes=nodes, threaded=true)
    end
    ws = BoxWorkspace(bc); u = similar(bc.density)
    t = best(() -> volume_potential!(u, bc, bc.density, ws))
    td = best(() -> downward_pass!(ws.state, bc.fmm))
    tn = best(() -> _near!(n === nothing ? u : ws.U, bc, ws))
    volume_potential!(u, bc, bc.density, ws)
    ue = [potential(F, x) for x in box_nodes(bc)]
    @printf("%-9s %-6s tol %.1e q %2d p %2d n %3s |S| %4d | leaves %7d | apply %.4f down %.4f near %.4f | rel %.2e\n", nodes,
            split(PROB, ":")[1], tol, q, p, n === nothing ? "-" : string(n), n === nothing ? q^3 : size(bc.A, 1), length(bc.leaves),
            t, td, tn, maximum(abs, u - ue) / maximum(abs, ue))
    flush(stdout)
end
