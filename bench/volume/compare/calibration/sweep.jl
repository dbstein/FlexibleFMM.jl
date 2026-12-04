# Calibration sweep of the 3D box code: per problem, order q, cube parameter p and the tolerance
# handed to the refinement t_ref, the leaves, the error over all nodes (relative to the plan's
# scale and to max|u|), one application (best of 3) and the build. ARGS: problem, many3.txt, qs (e.g. 5:12)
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
const QS = eval(Meta.parse(ARGS[3]))
const PS = length(ARGS) >= 4 ? eval(Meta.parse(ARGS[4])) : 4:2:12
# the far field's floor of each p (the calibration of boxcode.md) and the window of t_ref around it
floorp(p) = K isa Stokeslet3D ? exp10(0.5 - 0.815p) : exp10(0.1 - 0.85p)
const KS = length(ARGS) >= 5 ? eval(Meta.parse(ARGS[5])) : 2:18
const GRID = [exp10(-k / 2) for k in KS]                        # default 1e-1 … 1e-9
best(g, k=3) = (g(); minimum(@elapsed(g()) for _ in 1:k))
for q in QS, p in PS
    (q <= 5 && p > 6) && continue
    ts = [t for t in GRID if floorp(p) / 4 <= t <= floorp(p) * 1e6]
    errs = Float64[]; nls = Int[]
    for t in ts
        local bc
        tb = @elapsed bc = Logging.with_logger(Logging.NullLogger()) do
            BoxCode(CubeKernelIndependent{3}(K; p=p), F; bbox=(SVector(0.0, 0.0, 0.0), 1.0), tol=t / SLACK, order=q, threaded=true)
        end
        N = length(bc.density)
        if N > 6e7
            @printf("%-6s q %2d p %2d tref %.1e | skipped: %d leaves, %d unknowns\n", PROB, q, p, t, length(bc.leaves), N)
            break
        end
        ws = BoxWorkspace(bc); u = similar(bc.density)
        ta = best(() -> volume_potential!(u, bc, bc.density, ws))
        X = box_nodes(bc)
        ue = [potential(F, x) for x in X]
        e = K isa Stokeslet3D ? maximum(norm(SVector(u[i, c], u[i+length(bc.xhat), c], u[i+2length(bc.xhat), c]) - ue[i, c])
                                         for c in axes(u, 2), i in 1:length(bc.xhat)) :
                                maximum(abs, u - ue)
        umax = maximum(norm, ue)
        @printf("%-6s q %2d p %2d tref %.1e | leaves %7d N %9d | err/scale %.2e err/umax %.2e scale %.3e | apply %.4f build %.2f%s\n",
                PROB, q, p, t, length(bc.leaves), N, e / bc.scale, e / umax, bc.scale, ta, tb, bc.unresolved > 0 ? " unresolved" : "")
        flush(stdout)
        push!(errs, e / bc.scale); push!(nls, length(bc.leaves))
        # stop: the far field's floor reached (the tree grew over two steps and the error fell less than 2 times), or too slow
        (length(errs) >= 3 && nls[end] > 1.1 * nls[end-2] && errs[end] > 0.5 * errs[end-2]) && break
        ta > 6 && break
    end
end
