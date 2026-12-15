# ρ(Float32, q, p) of the planner's error model for the Stokeslet (src/volume/plan.jl): the device box code's rounding
# in Float32 off the nodes over max|u|, against the host's box code in Float64 on the same tree and densities, through
# the leaves' interpolants at the q³ first-kind Chebyshev points and 8 random points of each leaf (the Euclidean norm of
# the difference, over the largest of u at the nodes); per order and p the largest over the problems, trees and bases
# (the tensor one and degree q + 2), then made nondecreasing in q and in p. Unlike Laplace's it grows with p: the far
# field's rounding, 6e-7, 4e-6 and 9e-6 of max|u| at p = 4, 6 and 8 on `off` at order 6 (in Float64 alike, 1.4e-15,
# 7.3e-15 and 3.4e-14). Trees of more than `max_leaves` leaves are left out.
#
# device=cuda (bench/cuda's environment), metal (bench/gpu's) or ka_cpu (KernelAbstractions' CPU backend).
# kernel=laplace: Laplace's problems (each flow's Laplacian of ψ). method=bb: the black box (`BlackBox`) at each p in
# both, its cutoff that of a box code of tolerance `btol` (0.3·btol, or its interpolation error's hundredth), the
# reference the host's black box at the same p and cutoff (its operators are the device's, in Float64).
#
#     julia --project=bench/cuda -t auto bench/volume/error_model/rho32.jl [device=cuda] [kernel=stokes|laplace]
#           [method=cube|bb] [btol=1e-6] [orders=6:12] [ps=4,6,8] [tols=1e-3]
#           [problems=multi,packet,off,aniso,flow,many] [max_leaves=20000] [log=path]
include(joinpath(@__DIR__, "problems.jl"))
using Printf
const FM = FlexibleFMM

args = Dict(split(a, "="; limit=2) for a in ARGS)
device = get(args, "device", "cuda")
device in ("cuda", "metal", "ka_cpu") || error("device must be cuda, metal or ka_cpu")
device == "cuda" && using CUDA
device == "metal" && using Metal
to = device == "cuda" ? CuArray : device == "metal" ? MtlArray : identity
orders = collect(eval(Meta.parse(get(args, "orders", "6:12"))))
ps = parse.(Int, split(get(args, "ps", "4,6,8"), ","))
max_leaves = parse(Int, get(args, "max_leaves", "20000"))
tols = parse.(Float64, split(get(args, "tols", "1e-3"), ","))
problems = String.(split(get(args, "problems", "multi,packet,off,aniso,flow,many"), ","))
logpath = get(args, "log", "")
const STOKES = get(args, "kernel", "stokes") == "stokes"
const BB = get(args, "method", "cube") == "bb"
btol = parse(Float64, get(args, "btol", "1e-6"))
const K = STOKES ? Stokeslet3D() : Laplace3D()
const C = STOKES ? 3 : 1
density(name) = STOKES ? FLOWS[name] : ((x...) -> lap(FLOWS[name].m, SVector{3,Float64}(x)))
method(p) = BB ? BlackBox(K; p=p) : CubeKernelIndependent{3}(K; p=p)
io = isempty(logpath) ? stdout : open(logpath, "a")

# BoxCode's tree and densities at refine_tol t, without its tables (`BoxCode(m, f; …)`)
function tree_density(F, q, degree, t)
    a = FM.table_scaling(K, Val(3))[1] - 3
    rule = FM.DensityRule(F, Float64, BOX..., q, a, t, 3, 20, true, C; degree=degree)
    tree, _ = FM._refine(rule)
    lv = [i for i in 1:FM.nnodes(tree) if tree.leaf[i]]
    dens = Matrix{Float64}(undef, C * q^3, length(lv))
    for (c, i) in enumerate(lv)
        v = get(rule.samples, (tree.level[i], tree.cell[i]), nothing)
        v === nothing ? FM._sample!(view(dens, :, c), F, rule.xhat, FM.center(tree, i), FM.width(tree, tree.level[i]), C) :
                        (dens[:, c] .= v)
    end
    return tree, dens, rule.mass, rule.unresolved
end
function offnode(bc)
    tree = bc.fmm.tree
    rng = Xoshiro(1)
    ref = vcat(FM.leaf_tensor_nodes(Val(3), bc.order; nodes=:chebyshev), [SVector{3}(2 .* rand(rng, 3) .- 1) for _ in 1:8])
    return vec([FM.center(tree, l) + (FM.width(tree, tree.level[l]) / 2) * t for t in ref, l in bc.leaves])
end
nodemax(U) = (n = size(U, 1) ÷ C; maximum(sqrt(sum(U[a*n+k, j]^2 for a in 0:C-1)) for j in axes(U, 2) for k in 1:n))

worst = Dict{Tuple{Int,Int},Float64}()
for q in orders
    tt = @elapsed nt = FM.near_tables(K, Val(3), q)
    @printf(io, "tables of order %d: %.1f s\n", q, tt)
    for pname in problems, t in tols, b in (nothing, q + 2)
        F = density(pname)
        tree, dens, mass, unres = tree_density(F, q, b, t)
        (unres > 0 || size(dens, 2) > max_leaves) && continue
        Y = nothing
        for p in ps
            tm = @elapsed begin
                bc = FM._boxcode(method(p), tree, q, dens, btol, mass, 0; degree=b, tables=nt)
                U = volume_potential(bc)
                d = DeviceBoxCode(bc, to; eltype=Float32)
                fv = to(Float32.(bc.density))
                u32 = similar(fv)
                volume_potential!(u32, d, fv)
                D = Float64.(Array(u32)) - U
                Y === nothing && (Y = offnode(bc))
                um = nodemax(U)
                e = maximum(norm, evaluate(bc, D, Y)) / um
                en = nodemax(D) / um
            end
            worst[(q, p)] = max(get(worst, (q, p), 0.0), e)
            @printf(io, "%-7s q %2d n %-3s p %d t %.0e | leaves %6d | ρ off %.3e at nodes %.3e | max|u| %.4e | %.1f s\n",
                    pname, q, something(b, "-"), p, t, length(bc.leaves), e, en, um, tm)
            flush(io)
            d = nothing; GC.gc(false)
        end
    end
    nt = nothing; GC.gc()
end
println(io, "\n# (q, p) => ρ(Float32, q, p), the largest over the problems, trees and bases, made nondecreasing in q and p")
let qs = sort(unique(first.(keys(worst)))), ps = sort(unique(last.(keys(worst))))
    for p in ps, q in qs
        haskey(worst, (q, p)) || continue
        m = maximum(worst[(q1, p1)] for (q1, p1) in keys(worst) if q1 <= q && p1 <= p)
        @printf(io, "(%d, %d) => %.3g,   # measured %.3g\n", q, p, m, worst[(q, p)])
    end
end
isempty(logpath) || close(io)
