# The box code on the Gaussians of many3.jl in Float32: the threaded host (Accelerate) against
# the device (`DeviceBoxCode` through Metal.jl). ARGS: path, then cases tol[:order[:p]] as in ours.jl.
#     julia --project=bench/gpu -t auto bench/volume/compare/ours_metal.jl many3.txt 1e-3:8:6 ...
using FlexibleFMM, Metal, StaticArrays, Printf
import Logging
use_accelerate() || error("Accelerate's ILP64 interface is not available")
const G = [(SVector(v[1], v[2], v[3]), v[4], v[5]) for v in
           (parse.(Float64, split(l)) for l in eachline(ARGS[1]) if !isempty(strip(l)))]
function f(x::Vararg{Real,3})
    s = 0.0
    for (c, σ, a) in G
        r2 = sum(abs2, SVector(x) .- c)
        r2 < 40σ^2 && (s += a * (6 / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return Float32(s)
end
potential(x) = sum(((c, σ, a),) -> (r2 = sum(abs2, x - c); r2 < 40σ^2 ? a * exp(-r2 / σ^2) : 0.0), G)

function case(tol; order=nothing, p=nothing)
    K = Laplace3D(Float32)
    kw = order === nothing ? (;) : (; order)
    bc = Logging.with_logger(Logging.NullLogger()) do
        p === nothing ? BoxCode(K, f; bbox=(SVector(0f0, 0f0, 0f0), 1f0), tol=Float32(tol), threaded=true, kw...) :
                        BoxCode(CubeKernelIndependent{3}(K; p), f; bbox=(SVector(0f0, 0f0, 0f0), 1f0), tol=Float32(tol), threaded=true, kw...)
    end
    ws = BoxWorkspace(bc)
    u0 = similar(bc.density)
    volume_potential!(u0, bc, bc.density, ws)
    t_cpu, t0 = Inf, time()
    for k in 1:1000
        t_cpu = min(t_cpu, @elapsed(volume_potential!(u0, bc, bc.density, ws)))
        k >= 3 && time() - t0 > 1 && break
    end
    t_plan = @elapsed dbc = DeviceBoxCode(bc, MtlArray)
    fv = MtlArray(bc.density)
    u = similar(fv)
    volume_potential!(u, dbc, fv)
    t_dev, t0 = Inf, time()
    while time() - t0 < 0.5
        t_dev = min(t_dev, @elapsed(volume_potential!(u, dbc, fv)))
    end
    ue = [potential(Float64.(x)) for x in box_nodes(bc)]
    umax = maximum(abs, ue)
    err, errh = maximum(abs, Array(u) .- ue), maximum(abs, u0 .- ue)
    m = bc.fmm.method
    @printf("metal many3   tol %.0e order %2d par %2d | leaves %7d unknowns %9d | host %.4f s, Metal %.4f s (%.1fx), plan %.2f s | max|u| %.4g rel %.3e (host %.3e)\n",
            tol, bc.order, m.p, length(bc.leaves), length(u), t_cpu, t_dev, t_cpu / t_dev, t_plan, umax, err / umax, errh / umax)
    flush(stdout)
end

redirect_stdout(devnull) do; case(1e-2); end                    # compilation
for a in ARGS[2:end]
    s = split(a, ":")
    case(parse(Float64, s[1]); order=length(s) >= 2 ? parse(Int, s[2]) : nothing, p=length(s) >= 3 ? parse(Int, s[3]) : nothing)
end
