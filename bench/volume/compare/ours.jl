# FlexibleFMM's box code on the problems of vol_bench.cpp. ARGS: problem (paper | two3 | flow3 | paper2d | file:<path>),
# blas (openblas | accelerate), then tol[:order] ...; output one line per case.
const PROBLEM, BLASLIB = ARGS[1], ARGS[2]
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf
BLASLIB == "accelerate" && (use_accelerate() || error("Accelerate's ILP64 interface is not available"))
import Logging

struct Gaussians{V}; g::V; end
function (m::Gaussians)(x::Vararg{Real,D}) where {D}
    s = 0.0
    for (c, σ, a) in m.g
        r2 = sum(abs2, SVector(x) .- c)
        r2 < 40σ^2 && (s += a * (2D / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return s
end
potential(m::Gaussians, x) = sum(((c, σ, a),) -> (r2 = sum(abs2, x - c); r2 < 40σ^2 ? a * exp(-r2 / σ^2) : 0.0), m.g)
struct Flow{V}; g::V; end
rot(v::SVector{3}) = cross(v, normalize(SVector(1.0, 2.0, -1.0)))
function (m::Flow)(x::Vararg{Real,D}) where {D}
    return sum(m.g) do (c, σ, a, b)
        d = SVector(x) .- c; r2 = dot(d, d); g = exp(-r2 / σ^2)
        -rot(a * g * (4 * (D + 2) / σ^4 - 8 * r2 / σ^6) * d) - 2b / σ^2 * g * d
    end
end
potential(m::Flow, x) = sum(rot(-2a / σ^2 * exp(-sum(abs2, x - c) / σ^2) * (x - c)) for (c, σ, a, b) in m.g)

# u = exp(-160 r^2) is the Gaussian of width 1/sqrt(160)
const problems = Dict(
    "paper" => (Laplace3D(), Gaussians([(SVector(0.5, 0.5, 0.5), 1 / sqrt(160), 1.0)]), 3),
    "two3" => (Laplace3D(), Gaussians([(SVector(0.40, 0.45, 0.52), 0.06, 1.0), (SVector(0.62, 0.57, 0.44), 0.03, 0.7)]), 3),
    "flow3" => (Stokeslet3D(), Flow([(SVector(0.40, 0.45, 0.52), 0.06, 1.0, 0.7), (SVector(0.62, 0.57, 0.44), 0.035, 0.6, -1.0)]), 3),
    "paper2d" => (Laplace2D(), Gaussians([(SVector(0.5, 0.5), 1 / sqrt(120), 1.0)]), 2))
# file:<path>: the Gaussians of many3.jl, Laplace3D
const K, F, D = startswith(PROBLEM, "file:") ?
    (Laplace3D(), Gaussians([(SVector(v[1], v[2], v[3]), v[4], v[5]) for v in
                             (parse.(Float64, split(l)) for l in eachline(PROBLEM[6:end]) if !isempty(strip(l)))]), 3) :
    problems[PROBLEM]

function best(f, secs)
    t = Inf; t0 = time(); k = 0
    while k < 3 || time() - t0 < secs
        t = min(t, @elapsed f()); k += 1
    end
    return t
end

function case(tol; kw...)
    box = (zero(SVector{D,Float64}), 1.0)
    tb = @elapsed bc = Logging.with_logger(Logging.NullLogger()) do
        haskey(kw, :method) ? BoxCode(kw[:method], F; bbox=box, tol=tol, threaded=true, Base.structdiff(values(kw), (; method=nothing))...) :
                              BoxCode(K, F; bbox=box, tol=tol, threaded=true, kw...)
    end
    ws = BoxWorkspace(bc); u = similar(bc.density)
    t1 = @elapsed volume_potential!(u, bc, bc.density, ws)
    tt = best(() -> volume_potential!(u, bc, bc.density, ws), 2.0)
    X = box_nodes(bc)
    v = [potential(F, x) for x in X]
    ue = eltype(v) <: Number ? v : reshape([v[j, c][a] for j in axes(X, 1), a in 1:3, c in axes(X, 2)], :, size(X, 2))
    err = maximum(abs, u - ue); umax = maximum(abs, ue)
    m = bc.fmm.method
    par = hasproperty(m, :p) ? m.p : hasproperty(m, :nequiv) ? m.nequiv : FlexibleFMM.order(m)
    @printf("ours  %-7s %-10s %-40s tol %.0e order %2d par %2d threads %2d | leaves %7d unknowns %9d | build %.3f first %.4f run %.4f | max|u| %.4g err %.3e rel %.3e\n",
            startswith(PROBLEM, "file:") ? basename(PROBLEM[6:end]) : PROBLEM, BLASLIB, string(BLAS.get_config().loaded_libs[end].libname)[end-20:end], tol, bc.order, par, Threads.nthreads(), length(bc.leaves), length(u), tb, t1, tt, umax, err, err / umax)
    flush(stdout)
end

# compile on a small case, untimed
Logging.with_logger(Logging.NullLogger()) do
    redirect_stdout(devnull) do; case(1e-2); end
end
for a in ARGS[3:end]
    s = split(a, ":")
    # tol[:order[:p[:min_level]]]: p, when given, fixes the cube method's order and tol sets only the tree
    tol = parse(Float64, s[1])
    kw = length(s) >= 2 ? (; order=parse(Int, s[2])) : (;)
    length(s) >= 4 && (kw = (; kw..., min_level=parse(Int, s[4])))
    length(s) >= 3 ? case(tol; method=CubeKernelIndependent{3}(K; p=parse(Int, s[3])), kw...) : case(tol; kw...)
end
