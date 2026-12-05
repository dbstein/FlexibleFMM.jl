# The Float32 floor at p = 8: a Float32 plan against a Float64 plan lowered to Float32, on Metal, same tol, order and p;
# the error of each on the host (in its own precision) and on the device
#     julia --project=bench/gpu -t 12 bench/volume/compare/calibration/metal/floor.jl
using LinearAlgebra, FlexibleFMM, StaticArrays, Printf, Metal
import Logging
use_accelerate()
rot(v::SVector{3}) = cross(v, normalize(SVector(1.0, 2.0, -1.0)))
G = [(SVector(0.40, 0.45, 0.52), 0.06, 1.0, 0.7), (SVector(0.62, 0.57, 0.44), 0.035, 0.6, -1.0)]
fl(x::Vararg{Real,3}) = sum(G) do (c, σ, a, b)
    d = SVector(Float64.(x)) .- c; r2 = dot(d, d); g = exp(-r2 / σ^2)
    -rot(a * g * (4 * 5 / σ^4 - 8 * r2 / σ^6) * d) - 2b / σ^2 * g * d
end
ul(x) = sum(rot(-2a / σ^2 * exp(-sum(abs2, x - c) / σ^2) * (x - c)) for (c, σ, a, b) in G)
Gl = [(SVector(0.40, 0.45, 0.52), 0.06, 1.0), (SVector(0.62, 0.57, 0.44), 0.03, 0.7)]
fg(x::Vararg{Real,3}) = sum(((c, σ, a),) -> (r2 = sum(abs2, SVector(Float64.(x)) - c); a * (6 / σ^2 - 4r2 / σ^4) * exp(-r2 / σ^2)), Gl)
ug(x) = sum(((c, σ, a),) -> a * exp(-sum(abs2, x - c) / σ^2), Gl)
function err(bc, u, ue, nk)
    n = length(bc.xhat)
    nk == 1 ? maximum(abs, u - ue) : maximum(norm(SVector(u[i, c], u[i+n, c], u[i+2n, c]) - ue[i, c]) for c in axes(u, 2), i in 1:n)
end
for (name, K, f, uex, nk) in (("flow3", Stokeslet3D, fl, ul, 3), ("two3", Laplace3D, fg, ug, 1)), (q, p) in ((8, 8), (6, 6))
    for T in (Float32, Float64)
        bc = Logging.with_logger(Logging.NullLogger()) do
            BoxCode(CubeKernelIndependent{3}(K(T); p=p), (x...) -> T.(f(x...)); bbox=(zero(SVector{3,T}), one(T)), tol=T(1e-4), order=q)
        end
        d = DeviceBoxCode(bc, MtlArray; eltype=Float32)
        fv = MtlArray(Float32.(bc.density)); uv = similar(fv); volume_potential!(uv, d, fv)
        ue = [uex(Float64.(x)) for x in box_nodes(bc)]
        eh = err(bc, Float64.(volume_potential(bc)), ue, nk); em = err(bc, Float64.(Array(uv)), ue, nk)
        @printf("%-6s q %d p %d %s plan: %5d leaves | err/scale host %.1e, Metal %.1e\n", name, q, p, T, length(bc.leaves), eh / bc.scale, em / bc.scale)
        d = nothing; GC.gc(true)
    end
end
