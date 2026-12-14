# The planner's results, to compare before and after a change to it (docs/boxcode.md, "Setup: the plan and the build"):
#   julia --project=bench/cuda -t 16 bench/method_comparison/plan_ref.jl out.jls   (then compare two files, the build times aside)
# The planner's candidates and a ladder's trees, to compare before and after a change: writes a Serialization file
using FlexibleFMM, StaticArrays, LinearAlgebra, Random, Serialization, CUDA
struct Gaussians{V}; g::V; end
function (m::Gaussians)(x::Vararg{Real,D}) where {D}
    s = 0.0
    for (c, σ, a) in m.g
        r2 = sum(abs2, SVector(x) .- c)
        r2 < 40σ^2 && (s += a * (2D / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return s
end
many(n, seed) = (rng = MersenneTwister(seed); Gaussians([(SVector{3}(0.3 .+ 0.4 .* rand(rng, 3)), 0.005 * 8^rand(rng), randn(rng)) for _ in 1:n]))
box = (zero(SVector{3,Float64}), 1.0)
import_boxcode_wisdom("/mnt/home/dstein/repos/FlexibleFMM.jl/cuda_f32_wisdom.toml")
out = Any[]
for (F, tol) in ((Gaussians([(SVector(0.40, 0.45, 0.52), 0.06, 1.0), (SVector(0.62, 0.57, 0.44), 0.03, 0.7)]), 1e-5),
                 (many(60, 1), 1e-3), (many(20, 3), 1e-4))
    for thr in (true, false)
        t = @elapsed pl = plan_boxcode(Laplace3D(), F; bbox=box, tol=tol, device=CuArray, eltype=Float32, threaded=thr)
        println("tol $tol threaded $thr: $(round(t, digits=2)) s, q $(pl.order) n $(pl.degree) p $(pl.p)")
        push!(out, (pl.candidates, pl.umax))
    end
    lad = FlexibleFMM._ladder(F, Float64, box[1], box[2], 8, -1, (1e-3, 1e-4), (nothing, 9); threaded=true)
    push!(out, [(r.degree, r.refine_tol, r.tree.cell, r.tree.level, r.tree.leaf, r.η, r.mass, r.unresolved) for r in lad.rungs])
    bc = BoxCode(Laplace3D(), F; bbox=box, tol=tol, threaded=true)
    push!(out, (bc.leaves, bc.density))
end
serialize(ARGS[1], out)
