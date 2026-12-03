# The box code on Apple Silicon through Metal.jl in Float32 (`DeviceBoxCode`) against
# the threaded host box code: uniform trees and an adaptive one, the error against
# an exact solution, and the recovery from a non-finite density (Metal's matrix
# multiply reads its output at β = 0; the suite's CPU backend cannot show it).
#     julia --project=bench/gpu -t auto bench/gpu/metal_boxcode.jl
using FlexibleFMM, Metal, StaticArrays, Random, Printf, LinearAlgebra
import Logging
const bbox = (SVector(0f0, 0f0), 1f0)
# u = Σ a·exp(-|x - c|²/σ²), f = -Δu; the Gaussians are below rounding at the boundary
struct Gaussians{V}
    g::V
end
function (m::Gaussians)(x, y)
    s = 0.0
    for (c, σ, a) in m.g
        r2 = (x - c[1])^2 + (y - c[2])^2
        r2 < 40σ^2 && (s += a * (4 / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return Float32(s)
end
function potential(m::Gaussians, x)
    s = 0.0
    for (c, σ, a) in m.g
        r2 = (x[1] - c[1])^2 + (x[2] - c[2])^2
        r2 < 40σ^2 && (s += a * exp(-r2 / σ^2))
    end
    return s
end
const two = Gaussians([(SVector(0.40, 0.45), 0.05, 1.0), (SVector(0.70, 0.60), 0.004, 1.0)])
const many = let rng = MersenneTwister(1)
    Gaussians([(SVector(0.2 + 0.6rand(rng), 0.2 + 0.6rand(rng)), 0.002 * 15^rand(rng), randn(rng)) for _ in 1:400])
end
function run(f; order, method, kw...)
    tol = 1f-4
    bc = Logging.with_logger(Logging.NullLogger()) do          # a forced depth may leave boxes unresolved
        BoxCode(Laplace2D(Float32), f; bbox=bbox, tol=tol, order=order, method=method, threaded=true, kw...)
    end
    N = length(bc.density)
    ws = BoxWorkspace(bc)
    u0 = similar(bc.density)
    volume_potential!(u0, bc, bc.density, ws)
    t_cpu = minimum(@elapsed(volume_potential!(u0, bc, bc.density, ws)) for _ in 1:3)
    t_plan = @elapsed dbc = DeviceBoxCode(bc, MtlArray)
    fv = MtlArray(bc.density)
    u = similar(fv)
    volume_potential!(u, dbc, fv)
    # the best of 0.5 s of applications: the first ones after the host's threaded work
    # take up to twice the steady time (8 against 4.7 ms on the adaptive tree)
    t_dev, t0 = Inf, time()
    while time() - t0 < 0.5
        t_dev = min(t_dev, @elapsed(volume_potential!(u, dbc, fv)))
    end
    ue = potential.(Ref(f), box_nodes(bc))
    err = maximum(abs, Array(u) .- ue)
    tr = bc.fmm.tree
    @printf("%-7s order %2d  %2d levels %6d leaves %5d ghosts  N = %8d | host %.4f s = %5.1f M pts/s | Metal %.4f s = %6.1f M pts/s (%.1fx), plan %.2f s | error %.1e (host %.1e) = %.2g tol·scale\n",
            method === KernelIndependent ? "circles" : "squares", order, FlexibleFMM.nlevels(tr), length(bc.leaves), count(tr.ghost), N,
            t_cpu, N / t_cpu / 1e6, t_dev, N / t_dev / 1e6, t_cpu / t_dev, t_plan, err, maximum(abs, u0 .- ue), err / (tol * bc.scale))
    return bc, dbc, fv, u
end
println("Metal device: ", Metal.current_device().name, ", Julia threads ", Threads.nthreads())
run(two; order=6, method=SquareKernelIndependent, min_level=5, max_level=5)      # compilation
println("uniform trees (min_level = max_level), two Gaussians:")
for (method, order, ml) in ((KernelIndependent, 8, 8), (KernelIndependent, 8, 9), (SquareKernelIndependent, 6, 10), (SquareKernelIndependent, 8, 8),
                            (SquareKernelIndependent, 8, 9), (SquareKernelIndependent, 8, 10), (SquareKernelIndependent, 12, 8),
                            (SquareKernelIndependent, 16, 8))
    run(two; order=order, method=method, min_level=ml, max_level=ml)
end
println("adaptive, 400 Gaussians of widths 0.002 to 0.03:")
for (method, order) in ((KernelIndependent, 6), (SquareKernelIndependent, 6), (SquareKernelIndependent, 8))
    run(many; order=order, method=method, min_level=7)
end
println("a non-finite density, then a clean one:")
bc, dbc, fv, u = run(two; order=8, method=SquareKernelIndependent, min_level=4)
clean = Array(u)
bad = copy(bc.density)
bad[3, 7] = NaN32
bad[1, end] = Inf32
volume_potential!(u, dbc, MtlArray(bad))
println("   non-finite outputs with the bad density: ", count(!isfinite, Array(u)), " of ", length(u))
volume_potential!(u, dbc, fv)
println("   the next application equals the clean one bitwise: ", Array(u) == clean)
