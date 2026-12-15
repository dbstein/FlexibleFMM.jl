# far(p) of the black box in the box code (`BlackBox`, its compressed translations), for the planner's error model
# (src/volume/plan.jl): the box code at p against the cube at p = `pref` on the same tree, order and densities (the
# near field is the same), at the nodes, over max|u| (Euclidean norms for the Stokeslet); per p the largest over the
# problems and trees (each problem's at the refinement tolerances `tols`, order `q`). Two parts:
#   (A) the interpolation: the black box at its own cutoff (its interpolation error / 100: the box code's at a tol of
#       1e-14), every p in `ps`;
#   (B) the compression: at `pc` (its interpolation well below), the box code's tolerances `cuts` (its cutoff then
#       0.3·tol, `_BB_CUT`): the error over 0.3·tol.
#
#     julia --project=. -t auto bench/volume/error_model/far_bb.jl kernel=laplace|stokes [ps=3:12] [pc=10]
#           [cuts=1e-3,1e-4,1e-5,1e-6,1e-7] [pref=14] [q=6] [tols=1e-3,1e-5] [problems=multi,packet,off,aniso] [log=path]
include(joinpath(@__DIR__, "problems.jl"))
using Printf
import Logging
const FM = FlexibleFMM

args = Dict(split(a, "="; limit=2) for a in ARGS)
const STOKES = get(args, "kernel", "laplace") == "stokes"
const K = STOKES ? Stokeslet3D() : Laplace3D()
const C = STOKES ? 3 : 1
ps = collect(eval(Meta.parse(get(args, "ps", STOKES ? "3:10" : "3:12"))))
pc = parse(Int, get(args, "pc", STOKES ? "8" : "10"))
cuts = parse.(Float64, split(get(args, "cuts", "1e-3,1e-4,1e-5,1e-6,1e-7"), ","))
pref = parse(Int, get(args, "pref", "14"))
q = parse(Int, get(args, "q", "6"))
tols = parse.(Float64, split(get(args, "tols", "1e-3,1e-5"), ","))
problems = String.(split(get(args, "problems", join(CALIBRATION, ",")), ","))
logpath = get(args, "log", "")
io = isempty(logpath) ? stdout : open(logpath, "a")
density(name) = STOKES ? FLOWS[name] : ((x...) -> lap(FLOWS[name].m, SVector{3,Float64}(x)))
# the largest (Euclidean norm) over the nodes of a field of C components (component major columns)
function nodemax(U)
    n = size(U, 1) ÷ C
    return maximum(sqrt(sum(U[a*n+k, j]^2 for a in 0:C-1)) for j in axes(U, 2) for k in 1:n)
end
worst = Dict(p => 0.0 for p in ps)
worstc = Dict(c => 0.0 for c in cuts)
tb = @elapsed nt = FM.near_tables(K, Val(3), q)
@printf(io, "%s, tables of order %d: %.1f s\n", nameof(typeof(K)), q, tb)
for pname in problems, t in tols
    F = density(pname)
    bc = Logging.with_logger(Logging.NullLogger()) do
        BoxCode(CubeKernelIndependent{3}(K; p=4), F; bbox=BOX, tol=1e-6, order=q, refine_tol=t, threaded=true)
    end
    tree, dens = bc.fmm.tree, bc.density
    tm = @elapsed Uref = volume_potential(FM._boxcode(CubeKernelIndependent{3}(K; p=pref), tree, q, dens, 1e-6, 1.0, 0; tables=nt))
    um = nodemax(Uref)
    @printf(io, "%-7s t %.0e: %d leaves, the cube at p %d in %.1f s, max|u| %.4e\n", pname, t, length(bc.leaves), pref, tm, um)
    for p in ps
        tm = @elapsed (U = volume_potential(FM._boxcode(BlackBox(K; p=p), tree, q, dens, 1e-14, 1.0, 0; tables=nt)))
        e = nodemax(U - Uref) / um
        worst[p] = max(worst[p], e)
        @printf(io, "%-7s t %.0e | p %2d (A, its own cutoff): far %.3e  (%.1f s)\n", pname, t, p, e, tm)
        flush(io)
    end
    for c in cuts
        tm = @elapsed (U = volume_potential(FM._boxcode(BlackBox(K; p=pc), tree, q, dens, c, 1.0, 0; tables=nt)))
        e = nodemax(U - Uref) / um
        worstc[c] = max(worstc[c], e / (FM._BB_CUT * c))
        @printf(io, "%-7s t %.0e | p %2d (B, box tol %.0e, cutoff %.1e): far %.3e = %.3f of the cutoff  (%.1f s)\n",
                pname, t, pc, c, FM._BB_CUT * c, e, e / (FM._BB_CUT * c), tm)
        flush(io)
    end
end
println(io, "\n# (A) p => far(p), the largest over the problems and trees")
for p in ps
    @printf(io, "%d => %.3g,\n", p, worst[p])
end
println(io, "\n# (B) box tol => the largest far at p $pc over its cutoff 0.3·tol")
for c in cuts
    @printf(io, "%.0e => %.3g,\n", c, worstc[c])
end
isempty(logpath) || close(io)
