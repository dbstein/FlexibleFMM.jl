# A 3D sum of Gaussians u = Σ a exp(-|x-c|²/σ²) with random centres, widths and signs, the 3D
# analogue of docs/boxcode.md's 400 Gaussians: written as "cx cy cz σ a" lines for ours.jl
# (problem file:<path>) and vol_bench.cpp (-test 4 -g <path>). ARGS: path [n=60 [seed=1]].
# σ is log-uniform in [0.005, 0.04]; the centres lie in [0.3, 0.7]³, so the density of the widest
# is exp(-56) at the boundary and the free-space u is the potential of the density on the box.
using Random, Printf
path = ARGS[1]
n = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 60
rng = MersenneTwister(length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1)
open(path, "w") do io
    for _ in 1:n
        c = 0.3 .+ 0.4 .* rand(rng, 3)
        σ = 0.005 * 8^rand(rng)
        a = randn(rng)
        @printf(io, "%.17g %.17g %.17g %.17g %.17g\n", c..., σ, a)
    end
end
