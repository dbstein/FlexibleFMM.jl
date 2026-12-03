# The question of bench/volume/truncation.jl for the potential, with the 2D box code on
# a uniform tree: the density of a Gaussian u = exp(-|x - c|²/σ²), f = -Δu, sampled on
# the leaves, its Chebyshev coefficients outside a set dropped (source side; and of u
# as well), the error of the potential at the nodes against u, worst over centres.
# h*(ε): the largest h/σ with error ≤ ε·max|u|.
#     julia -t auto --project=. bench/volume/truncation_potential.jl
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf
import Logging
const F = FlexibleFMM
function hstar(hs, e, ε)
    i = findfirst(>(ε), e)
    i === nothing && return hs[end]
    i == 1 && return NaN
    t = (log(ε) - log(e[i-1])) / (log(e[i]) - log(e[i-1]))
    return exp(log(hs[i-1]) + t * (log(hs[i]) - log(hs[i-1])))
end
function truncate!(G, V2, VI2, mask, g)          # values → coefficients, masked, → values, per leaf
    mul!(G, VI2, g); G .*= mask; return V2 * G
end
const level = 6
for q in (6, 8, 12)
    bc = Logging.with_logger(Logging.NullLogger()) do
        BoxCode(Laplace2D(), (x, y) -> 1.0; bbox=(SVector(0.0, 0.0), 1.0), tol=1e-12, order=q, min_level=level, max_level=level)
    end
    X = box_nodes(bc)
    h = 1 / 2^level
    V = F.chebyshev_vandermonde(F.chebyshev_points(q), q); VI = F.chebyshev_vandermonde_inverse(q)
    V2 = kron(V, V); VI2 = kron(VI, VI)
    idx = vec([(i - 1, j - 1) for i in 1:q, j in 1:q])
    masks = (tensor=ones(q^2), total=[Float64(i + j <= q - 1) for (i, j) in idx], euclid=[Float64(i^2 + j^2 <= (q - 1)^2) for (i, j) in idx])
    ratios = exp10.(range(log10(0.25), log10(9.0), 33))          # h/σ
    centres = [SVector(0.5, 0.5), SVector(0.5 + 0.5h, 0.5 + 0.5h), SVector(0.5 + 0.3h, 0.5 + 0.1h), SVector(0.5 + 0.5h, 0.5)]
    e1 = zeros(length(ratios), 3); e2 = zeros(length(ratios), 3); ef = zeros(length(ratios), 3)
    G = similar(bc.density)
    for (ir, r) in enumerate(ratios), c in centres
        σ = h / r
        u = [exp(-sum(abs2, x - c) / σ^2) for x in X]
        f = [(4 / σ^2 - 4 * sum(abs2, x - c) / σ^4) * exp(-sum(abs2, x - c) / σ^2) for x in X]
        for (s, m) in enumerate(masks)
            fs = truncate!(G, V2, VI2, m, f)
            us = volume_potential(bc, fs)
            ef[ir, s] = max(ef[ir, s], maximum(abs, fs .- f) * σ^2 / 4)       # relative to max|f|
            e1[ir, s] = max(e1[ir, s], maximum(abs, us .- u))
            e2[ir, s] = max(e2[ir, s], maximum(abs, truncate!(G, V2, VI2, m, us) .- u))
        end
    end
    @printf("q = %2d (level %d, floor of the tensor code %.1e): |S| = %d, %d, %d\n", q, level, minimum(e1[:, 1]), map(m -> Int(sum(m)), masks)...)
    for ε in (1e-3, 1e-6, 1e-9)
        hu = [hstar(ratios, e1[:, s], ε) for s in 1:3]; h2 = [hstar(ratios, e2[:, s], ε) for s in 1:3]
        @printf("   ε %.0e  h*/σ of the tensor code %.3f | source truncated: total ρ %.2f, euclid ρ %.2f | source and potential truncated: tensor %.2f, total ρ %.2f, euclid ρ %.2f\n",
                ε, hu[1], hu[2] / hu[1], hu[3] / hu[1], h2[1] / hu[1], h2[2] / hu[1], h2[3] / hu[1])
    end
end
