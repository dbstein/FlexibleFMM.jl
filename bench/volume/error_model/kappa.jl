# κ of the planner's error model for a kernel (src/volume/plan.jl): per order and basis, the error of the tree alone off
# the nodes over S·η. The exact u at the leaves' nodes, projected onto the basis (with a degree V·A), through the
# leaves' interpolants at the q³ first-kind Chebyshev points and 64 random points of each leaf, against the exact u (the
# Euclidean norm of the difference), over S = ĝ₆·m and the tree's η (`_refine`). The trees: each problem's at the
# refinement tolerances 10^(-k/2), k = 4 … 16, loosest first, each distinct tree once, until a tree's first pass would
# examine more than `max_boxes` boxes or a box at max_level stays unresolved. One line per tree; then per order and
# basis the largest κ and its 90% quantile over the trees.
#
#     julia --project=. -t auto bench/volume/error_model/kappa.jl [orders=6:12] [problems=multi,packet,off,aniso]
#           [max_boxes=50000] [log=path]
include(joinpath(@__DIR__, "problems.jl"))
using Printf, Statistics
const FM = FlexibleFMM

args = Dict(split(a, "="; limit=2) for a in ARGS)
orders = eval(Meta.parse(get(args, "orders", "6:12")))
problems = String.(split(get(args, "problems", join(CALIBRATION, ",")), ","))
max_boxes = parse(Int, get(args, "max_boxes", "50000"))
logpath = get(args, "log", "")
const K = Stokeslet3D()
const C = 3
const GHAT6 = 0.12158790133865761       # the order-6 self table's largest row sum of a component (`_boxcode`'s ĝ)
a = FM.table_scaling(K, Val(3))[1] - 3

tv(x, q) = (v = zeros(q); v[1] = 1; q >= 2 && (v[2] = x); for n in 3:q; v[n] = 2x * v[n-1] - v[n-2]; end; v)
function tree_error(F, tree, q, degree, Kvi, Eref, ref)
    leaves = [i for i in 1:FM.nnodes(tree) if tree.leaf[i]]
    xhat = FM.leaf_tensor_nodes(Val(3), q)
    nq = length(xhat)
    P = degree === nothing ? nothing : (AV = FM.coefficient_maps(Val(3), q, degree); AV[2] * AV[1])
    chunks = collect(Iterators.partition(eachindex(leaves), 256))
    errs = zeros(length(chunks))
    Threads.@threads :dynamic for ic in eachindex(chunks)
        ch = chunks[ic]
        U = zeros(nq, length(ch), C)
        X = zeros(length(ref), length(ch), C)
        for (j, c) in enumerate(ch)
            i = leaves[c]
            ctr, h = FM.center(tree, i), FM.width(tree, tree.level[i]) / 2
            for (k, t) in enumerate(xhat)
                U[k, j, :] .= potential(F, ctr + h * t)
            end
            for (k, t) in enumerate(ref)
                X[k, j, :] .= potential(F, ctr + h * t)
            end
        end
        e = 0.0
        Y = zeros(length(ref), length(ch), C)
        for c in 1:C
            Uc = view(U, :, :, c)
            P === nothing || (Uc .= P * Uc)
            Y[:, :, c] .= Eref * (Kvi * Uc)
        end
        for j in axes(Y, 2), k in axes(Y, 1)
            e = max(e, sqrt(sum(abs2(Y[k, j, c] - X[k, j, c]) for c in 1:C)))
        end
        errs[ic] = e
    end
    return maximum(errs), length(leaves)
end

io = isempty(logpath) ? stdout : open(logpath, "a")
rows = Dict{Tuple{Union{Nothing,Int},Int},Vector{Float64}}()
for q in orders
    VI = FM.leaf_vandermonde_inverse(q, Float64)
    Kvi = kron(VI, VI, VI)
    rng = Xoshiro(1)
    ref = vcat(FM.leaf_tensor_nodes(Val(3), q; nodes=:chebyshev), [SVector{3}(2 .* rand(rng, 3) .- 1) for _ in 1:64])
    Eref = permutedims(reduce(hcat, [kron(tv(t[3], q), tv(t[2], q), tv(t[1], q)) for t in ref]))
    for pname in problems
        F = FLOWS[pname]
        samples = Dict{Tuple{Int,SVector{3,Int}},Vector{Float64}}()
        for b in (nothing, q + 1, q + 2, q + 3)
            err = Dict{Tuple{Int,SVector{3,Int}},Float64}()
            seen = Set{UInt}()
            for k in 4:16
                t = exp10(-k / 2)
                rule = FM.DensityRule(F, Float64, BOX..., q, a, t, 3, 20, true, C; degree=b, samples=samples, err=err)
                tm = @elapsed r = FM._refine(rule; max_boxes=max_boxes)
                (r === nothing || rule.unresolved > 0) && break
                tree, η = r
                h = hash((tree.level, tree.cell))
                (h in seen || η == 0) && continue
                push!(seen, h)
                S = GHAT6 * rule.mass
                te = @elapsed E, nl = tree_error(F, tree, q, b, Kvi, Eref, ref)
                κ = E / (S * η)
                push!(get!(rows, (b === nothing ? nothing : b - q, q), Float64[]), κ)
                @printf(io, "%-7s q %2d n %-3s t %.2e | leaves %6d η %.3e S %.4e E/S %.3e κ %.4f | %.1f + %.1f s\n",
                        pname, q, something(b, "-"), t, nl, η, S, E / S, κ, tm, te)
                flush(io)
            end
        end
    end
end
println(io, "\n# (n - q, q) => (largest, 90%) over the trees")
for k in sort(collect(keys(rows)); by=k -> (something(k[1], 0), k[2]))
    v = rows[k]
    @printf(io, "(%s, %d) => (%.3g, %.3g),   # %d trees\n", something(k[1], "nothing"), k[2], maximum(v), quantile(v, 0.9), length(v))
end
isempty(logpath) || close(io)
