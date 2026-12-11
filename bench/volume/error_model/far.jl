# far(p) of the planner's error model for the Stokeslet (src/volume/plan.jl): the far field's error over max|u|, the
# box code at p against p = `pref` on the same tree, order and densities (the near field is the same), at the nodes,
# the Euclidean norm of the difference over the largest of u; per p the largest over the problems and trees. The trees:
# each problem's at the refinement tolerances `tols`, order `q`.
#
#     julia --project=. -t auto bench/volume/error_model/far.jl [ps=4:2:12] [pref=14] [q=6] [tols=1e-3,1e-5]
#           [problems=multi,packet,off,aniso] [log=path]
include(joinpath(@__DIR__, "problems.jl"))
using Printf
import Logging
const FM = FlexibleFMM

args = Dict(split(a, "="; limit=2) for a in ARGS)
ps = collect(eval(Meta.parse(get(args, "ps", "4:2:12"))))
pref = parse(Int, get(args, "pref", "14"))
q = parse(Int, get(args, "q", "6"))
tols = parse.(Float64, split(get(args, "tols", "1e-3,1e-5"), ","))
problems = String.(split(get(args, "problems", join(CALIBRATION, ",")), ","))
logpath = get(args, "log", "")
const K = Stokeslet3D()
io = isempty(logpath) ? stdout : open(logpath, "a")
# the largest Euclidean norm over the nodes of a field of three components (component major columns)
nodemax(U) = (n = size(U, 1) ÷ 3; maximum(sqrt(U[k, j]^2 + U[n+k, j]^2 + U[2n+k, j]^2) for j in axes(U, 2) for k in 1:n))
worst = Dict(p => 0.0 for p in ps)
tb = @elapsed nt = FM.near_tables(K, Val(3), q)
@printf(io, "tables of order %d: %.1f s\n", q, tb)
for pname in problems, t in tols
    F = FLOWS[pname]
    bc = Logging.with_logger(Logging.NullLogger()) do
        BoxCode(CubeKernelIndependent{3}(K; p=4), F; bbox=BOX, tol=1e-6, order=q, refine_tol=t, threaded=true)
    end
    tree, dens = bc.fmm.tree, bc.density
    U = Dict{Int,Matrix{Float64}}()
    for p in [ps; pref]
        tm = @elapsed begin
            b = FM._boxcode(CubeKernelIndependent{3}(K; p=p), tree, q, dens, 1e-6, 1.0, 0; tables=nt)
            U[p] = volume_potential(b)
        end
        @printf(io, "%-7s t %.0e: p %2d built and applied in %.1f s\n", pname, t, p, tm)
        flush(io)
    end
    um = nodemax(U[pref])
    for p in ps
        e = nodemax(U[p] - U[pref]) / um
        worst[p] = max(worst[p], e)
        @printf(io, "%-7s q %d t %.0e | leaves %6d | p %2d: far %.3e of max|u| %.4e\n", pname, q, t, length(bc.leaves), p, e, um)
    end
    flush(io)
end
println(io, "\n# p => far(p), the largest over the problems and trees")
for p in ps
    @printf(io, "%d => %.3g,\n", p, worst[p])
end
isempty(logpath) || close(io)
