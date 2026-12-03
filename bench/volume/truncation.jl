# Truncating the tensor Chebyshev basis of a leaf (docs/notes/volume_codes_report.md):
# at which box width does a leaf of q^D first-kind nodes represent a feature to ε, with
# all coefficients (tensor), those of total degree ≤ q-1 (PVFMM's leaves), or those of
# Euclidean degree ≤ q-1? The interpolant on the q^D nodes, its coefficients outside
# the set dropped, sup error over the box, worst over the positions of the box relative
# to the feature (a Gaussian, 1/(1 + r²), a plane wave), in 2D and 3D.
#     julia -t auto bench/volume/truncation.jl
using LinearAlgebra, Printf
cheb(q) = [cos((2k - 1) * π / (2q)) for k in q:-1:1]
function vander(x, q)
    V = ones(length(x), q)
    q >= 2 && (V[:, 2] .= x)
    for j in 3:q
        V[:, j] .= 2 .* x .* V[:, j-1] .- V[:, j-2]
    end
    return V
end
vinv(q) = Diagonal([j == 1 ? 1 / q : 2 / q for j in 1:q]) * vander(cheb(q), q)'
function applyall(M, A::Array{T,D}) where {T,D}
    for _ in 1:D
        sz = size(A)
        A = reshape(M * reshape(A, sz[1], :), size(M, 1), sz[2:end]...)
        A = permutedims(A, ntuple(i -> i == D ? 1 : i + 1, D))
    end
    return A
end
masks(q, D) = (tensor=trues(ntuple(_ -> q, D)),
               total=[sum(Tuple(I)) - D <= q - 1 for I in CartesianIndices(ntuple(_ -> q, D))],
               euclid=[sum(abs2, Tuple(I) .- 1) <= (q - 1)^2 for I in CartesianIndices(ntuple(_ -> q, D))])
# sup over the box of centre c and width h of |f - Π_S I_q f|, for every set
function box_errors(f, c::NTuple{D,Float64}, h, q, VI, E, xq, xe, ms) where {D}
    F = [f(ntuple(d -> c[d] + h / 2 * xq[I[d]], D)) for I in CartesianIndices(ntuple(_ -> q, D))]
    C = applyall(VI, F)
    G = [f(ntuple(d -> c[d] + h / 2 * xe[I[d]], D)) for I in CartesianIndices(ntuple(_ -> length(xe), D))]
    return map(m -> maximum(abs, applyall(E, C .* m) .- G), ms)
end
# the families: a feature of unit size at the origin, boxes at positions `pos` (in units of the feature)
gauss(x) = exp(-sum(abs2, x))
runge(x) = 1 / (1 + sum(abs2, x))
function positions(D, family)
    if family === :wave                     # directions of the positive orthant and phases, as (direction…, phase)
        dirs = D == 2 ? [(cos(t), sin(t)) for t in range(0, π / 2, 7)] :
                        [(sin(a) * cos(b), sin(a) * sin(b), cos(a)) for a in range(0, π / 2, 5) for b in range(0, π / 2, 5)]
        return [(d, φ) for d in dirs for φ in (0.0, π / 4, π / 2)]
    end
    g = family === :gauss ? (0.0:0.5:2.5) : (0.0:0.75:3.75)
    return vec([Tuple(I) for I in Iterators.product(ntuple(_ -> g, D)...)])
end
function sweep(D, family, q, hs)
    xq = cheb(q); VI = vinv(q)
    xe = [cos(π * j / (3q - 1)) for j in 0:3q-1]; E = vander(xe, q)
    ms = masks(q, D)
    err = zeros(length(hs), 3)
    pos = positions(D, family)
    Threads.@threads for ih in eachindex(hs)
        h = hs[ih]
        e = (0.0, 0.0, 0.0)
        for p in pos
            r = if family === :wave
                dir, φ = p
                box_errors(x -> cos(sum(dir .* x) + φ), ntuple(_ -> 0.0, D), h, q, VI, E, xq, xe, ms)
            else
                box_errors(family === :gauss ? gauss : runge, p, h, q, VI, E, xq, xe, ms)
            end
            e = max.(e, Tuple(r))
        end
        err[ih, :] .= e
    end
    return err, map(count, ms)
end
# the largest h with the error below ε for all smaller h (log-log interpolation on the grid)
function hstar(hs, e, ε)
    i = findfirst(>(ε), e)
    i === nothing && return hs[end]
    i == 1 && return NaN
    t = (log(ε) - log(e[i-1])) / (log(e[i]) - log(e[i-1]))
    return exp(log(hs[i-1]) + t * (log(hs[i]) - log(hs[i-1])))
end
const QS = Dict(2 => (4, 6, 8, 10, 12, 14, 16, 20), 3 => (4, 6, 8, 10, 12, 14, 16))
const EPS = (1e-3, 1e-6, 1e-9)
for D in (2, 3), family in (:gauss, :runge, :wave)
    hs = family === :wave ? exp10.(range(-1.0, 1.9, 59)) : exp10.(range(-1.7, 0.9, 53))
    res = Dict(q => sweep(D, family, q, hs) for q in QS[D])
    println("\n== D = $D, $family: h* is the largest box width (in units of the feature: σ, or 1/k) resolving it to ε")
    println("   per q: |S|/q^D for (total, euclid); then per ε: h*(tensor), and for total and euclid: ρ = h*/h*(tensor), leaves × = ρ^-D, unknowns × = (|S|/q^D) ρ^-D, two-sided table work × = (|S|/q^D)² ρ^-D")
    for q in QS[D]
        err, n = res[q]
        @printf("q = %2d  |S| %5d %5d %5d (%.2f %.2f)", q, n..., n[2] / n[1], n[3] / n[1])
        for ε in EPS
            h = [hstar(hs, err[:, s], ε) for s in 1:3]
            @printf(" | ε %.0e h* %6.3f", ε, h[1])
            for s in 2:3
                ρ = h[s] / h[1]; fr = n[s] / n[1]
                @printf("  %s ρ %.2f lv %.2f unk %.2f tw %.2f", s == 2 ? "T" : "E", ρ, ρ^-D, fr * ρ^-D, fr^2 * ρ^-D)
            end
        end
        println()
    end
    # the cheapest q of each set per ε, for three costs per unit volume
    for (cname, cost) in (("unknowns |S|/h^D", (n, q, h) -> n / h^D), ("two-sided tables |S|²/h^D", (n, q, h) -> n^2 / h^D),
                          ("one-sided tables q^D·|S|/h^D", (n, q, h) -> q^D * n / h^D), ("samples q^D/h^D", (n, q, h) -> q^D / h^D))
        @printf("   best q by %-28s", cname)
        for ε in EPS
            best = map(1:3) do s
                c, q = findmin(Dict(q => (h = hstar(hs, res[q][1][:, s], ε); isnan(h) ? Inf : cost(res[q][2][s], q, h)) for q in QS[D]))
                (c, q)
            end
            @printf(" | ε %.0e: tensor q=%d, total q=%d cost × %.2f, euclid q=%d cost × %.2f", ε, best[1][2], best[2][2], best[2][1] / best[1][1], best[3][2], best[3][1] / best[1][1])
        end
        println()
    end
end
