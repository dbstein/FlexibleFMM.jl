# The 3D calibration sweep on Metal: Float64 plans applied in Float32 (DeviceBoxCode(bc, MtlArray; eltype=Float32)),
# same output as sweep.jl with the device's error and application. The runs t_ref = c·T, c = 10^(k/2), k = 0 … 6,
# T on half-decades 1e-2 … 1e-6, p the calibrated p(T), orders 5 … 12; stops a (q, p) after an application over
# 2 s (or N > 4e7), and orders ≤ 6 only down to t_ref = 1e-4. ARGS: problem, many3.txt
#     julia --project=bench/gpu -t 12 bench/volume/compare/calibration/metal/sweep3d_metal.jl <problem> bench/volume/compare/logs/many3.txt
using LinearAlgebra, FlexibleFMM, StaticArrays, Printf, Metal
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
# the far field's floor of each p (the calibration of boxcode.md) and the window of t_ref around it
floorp(p) = K isa Stokeslet3D ? exp10(0.5 - 0.815p) : exp10(0.1 - 0.85p)
cur_p(T) = (st = K isa Stokeslet3D; clamp(2 * cld(ceil(Int, (log10(1 / T) - (st ? -0.5 : -0.1)) / (st ? 0.815 : 0.85) - 1e-9), 2), 4, 16))
key(t) = round(Int, -2log10(t))
todo = Set{Tuple{Int,Int,Int}}()
for kT in 4:12, ck in 0:6, q in 5:12
    push!(todo, (q, cur_p(exp10(-kT / 2)), kT - ck))
end
function bestdev(g)
    g(); Metal.synchronize(); t = Inf; t0 = time(); k = 0
    while k < 3 || time() - t0 < 0.2
        t = min(t, @elapsed (g(); Metal.synchronize())); k += 1
    end
    return t
end
for (q, p) in sort(unique((a, b) for (a, b, _) in todo))
    for kt in sort([k for (a, b, k) in todo if a == q && b == p])          # coarse to fine
        (kt <= 0 || (q <= 6 && kt > 8)) && continue
        t = exp10(-kt / 2)
        local bc
        tb = @elapsed bc = Logging.with_logger(Logging.NullLogger()) do
            BoxCode(CubeKernelIndependent{3}(K; p=p), F; bbox=(SVector(0.0, 0.0, 0.0), 1.0), tol=t / SLACK, order=q, threaded=true)
        end
        N = length(bc.density)
        if N > 4e7
            @printf("%-6s q %2d p %2d tref %.1e | skipped: %d leaves, %d unknowns\n", PROB, q, p, t, length(bc.leaves), N)
            break
        end
        dbc = DeviceBoxCode(bc, MtlArray; eltype=Float32); fv = MtlArray(Float32.(bc.density)); uv = similar(fv)
        ta = bestdev(() -> volume_potential!(uv, dbc, fv))
        u = Float64.(Array(uv))
        X = box_nodes(bc)
        ue = [potential(F, x) for x in X]
        e = K isa Stokeslet3D ? maximum(norm(SVector(u[i, c], u[i+length(bc.xhat), c], u[i+2length(bc.xhat), c]) - ue[i, c])
                                         for c in axes(u, 2), i in 1:length(bc.xhat)) :
                                maximum(abs, u - ue)
        umax = maximum(norm, ue)
        @printf("%-6s q %2d p %2d tref %.1e | leaves %7d N %9d | err/scale %.2e err/umax %.2e scale %.3e | apply %.6f build %.2f%s\n",
                PROB, q, p, t, length(bc.leaves), N, e / bc.scale, e / umax, bc.scale, ta, tb, bc.unresolved > 0 ? " unresolved" : "")
        flush(stdout)
        dbc = nothing; fv = nothing; uv = nothing; GC.gc(true)
        ta > 2 && break
    end
end
