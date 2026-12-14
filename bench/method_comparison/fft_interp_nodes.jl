# Chebyshev against equally spaced interpolation nodes for 1/r between well-separated boxes (Float64, CPU):
# the source side of a black box's far field, K(x, y) ≈ Σ_j K(x, y_j) ℓ_j(y), y in [-1,1]^3, x in the box
# centred two widths away (the nearest far box: a face neighbour's neighbour) and in the corner one.
# julia bench/method_comparison/fft_interp_nodes.jl
using LinearAlgebra, Random, Printf
cheb(p) = [cos((2k + 1) * π / (2p)) for k in 0:p-1]
unif(p) = [-1 + 2k / (p - 1) for k in 0:p-1]
lag(nodes, x) = [prod((x - nodes[m]) / (nodes[j] - nodes[m]) for m in eachindex(nodes) if m != j) for j in eachindex(nodes)]
lebesgue(nodes) = maximum(sum(abs, lag(nodes, x)) for x in range(-1, 1, length=4001))
K(x, y) = 1 / norm(x .- y)
function interp_error(nodes, centre; n=3000, rng=MersenneTwister(1))
    p = length(nodes)
    num = 0.0; den = 0.0
    for _ in 1:n
        y = 2 .* rand(rng, 3) .- 1
        x = centre .+ 2 .* rand(rng, 3) .- 1
        l1, l2, l3 = lag(nodes, y[1]), lag(nodes, y[2]), lag(nodes, y[3])
        a = 0.0
        for k in 1:p, j in 1:p, i in 1:p
            a += K(x, (nodes[i], nodes[j], nodes[k])) * l1[i] * l2[j] * l3[k]
        end
        e = K(x, y)
        num = max(num, abs(a - e)); den = max(den, abs(e))
    end
    num / den
end
println("p | Chebyshev: face error, corner error, Lebesgue | equally spaced: face error, corner error, Lebesgue")
for p in 3:14
    c, u = cheb(p), unif(p)
    @printf("%2d | %.1e %.1e %6.2f | %.1e %.1e %8.2f\n", p, interp_error(c, [4.0, 0, 0]), interp_error(c, [4.0, 4, 4]), lebesgue(c),
            interp_error(u, [4.0, 0, 0]), interp_error(u, [4.0, 4, 4]), lebesgue(u))
end
