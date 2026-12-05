# The box code on Apple Silicon through Metal.jl in Float32 (`DeviceBoxCode`) against
# the threaded host box code: uniform trees and an adaptive one in two dimensions,
# adaptive trees in three, the Stokeslets of both, the error against an exact solution, and the
# recovery from a non-finite density (Metal's matrix multiply reads its output at
# β = 0; the suite's CPU backend cannot show it), and the device's memory given back by
# box codes that were applied and dropped.
#     julia --project=bench/gpu -t auto bench/gpu/metal_boxcode.jl
using FlexibleFMM, Metal, StaticArrays, Random, Printf, LinearAlgebra
import Logging
const bbox = (SVector(0f0, 0f0), 1f0)
const bbox3 = (SVector(0f0, 0f0, 0f0), 1f0)
# u = Σ a·exp(-|x - c|²/σ²), f = -Δu; the Gaussians are below rounding at the boundary
struct Gaussians{V}
    g::V
end
function (m::Gaussians)(x::Vararg{Real,D}) where {D}
    s = 0.0
    for (c, σ, a) in m.g
        r2 = sum(abs2, SVector(x) .- c)
        r2 < 40σ^2 && (s += a * (2D / σ^2 - 4 * r2 / σ^4) * exp(-r2 / σ^2))
    end
    return Float32(s)
end
function potential(m::Gaussians, x)
    s = 0.0
    for (c, σ, a) in m.g
        r2 = sum(abs2, x - c)
        r2 < 40σ^2 && (s += a * exp(-r2 / σ^2))
    end
    return s
end
const two = Gaussians([(SVector(0.40, 0.45), 0.05, 1.0), (SVector(0.70, 0.60), 0.004, 1.0)])
const many = let rng = MersenneTwister(1)
    Gaussians([(SVector(0.2 + 0.6rand(rng), 0.2 + 0.6rand(rng)), 0.002 * 15^rand(rng), randn(rng)) for _ in 1:400])
end
const two3 = Gaussians([(SVector(0.40, 0.45, 0.52), 0.06, 1.0), (SVector(0.62, 0.57, 0.44), 0.03, 0.7)])
# a Stokes flow: u = ∇^⊥ψ in two dimensions and ∇ψ × e in three, ψ = Σ a·exp(-|x - c|²/σ²), with the pressure
# p = Σ b·exp(-|x - c|²/σ²): f = -Δu + ∇p, and u is the potential of f with the Stokeslet
struct Flow{V}
    g::V
end
rot(v::SVector{2}) = SVector(v[2], -v[1])
rot(v::SVector{3}) = cross(v, normalize(SVector(1.0, 2.0, -1.0)))
function (m::Flow)(x::Vararg{Real,D}) where {D}
    return Float32.(sum(m.g) do (c, σ, a, b)
        d = SVector(x) .- c
        r2 = dot(d, d)
        g = exp(-r2 / σ^2)
        -rot(a * g * (4 * (D + 2) / σ^4 - 8 * r2 / σ^6) * d) - 2b / σ^2 * g * d
    end)
end
potential(m::Flow, x) = sum(rot(-2a / σ^2 * exp(-sum(abs2, x - c) / σ^2) * (x - c)) for (c, σ, a, b) in m.g)
const flow2 = Flow([(SVector(0.40, 0.45), 0.05, 1.0, 0.7), (SVector(0.66, 0.58), 0.02, 0.5, -1.0)])
const flow3 = Flow([(SVector(0.40, 0.45, 0.52), 0.06, 1.0, 0.7), (SVector(0.62, 0.57, 0.44), 0.035, 0.6, -1.0)])
# the exact potential at the nodes, as the box code holds a field: component major
function nodal(f, X)
    v = [potential(f, Float64.(x)) for x in X]
    C = length(first(v))
    return C == 1 ? v : reshape([v[j, c][a] for j in axes(X, 1), a in 1:C, c in axes(X, 2)], :, size(X, 2))
end
# `K`: a kernel, with `method` among the keywords, or a method
function run(K, f, box; tol=1f-4, kw...)
    bc = Logging.with_logger(Logging.NullLogger()) do          # a forced depth may leave boxes unresolved
        BoxCode(K, f; bbox=box, tol=tol, threaded=true, kw...)
    end
    N = length(bc.density)
    ws = BoxWorkspace(bc)
    u0 = similar(bc.density)
    volume_potential!(u0, bc, bc.density, ws)
    t_cpu, t0 = Inf, time()
    for k in 1:1000
        t_cpu = min(t_cpu, @elapsed(volume_potential!(u0, bc, bc.density, ws)))
        k >= 3 && time() - t0 > 1 && break
    end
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
    ue = nodal(f, box_nodes(bc))
    ud = Array(u)
    err = maximum(abs, ud .- ue)
    tr = bc.fmm.tree
    m = bc.fmm.method
    @printf("%-11s %-7s order %2d  %2d levels %6d leaves %5d ghosts  N = %8d | host %.4f s = %5.1f M/s | Metal %.4f s = %6.1f M/s (%.1fx), plan %.2f s | against the host %.1e scale | error %.1e (host %.1e) = %.2g tol·scale\n",
            nameof(typeof(FlexibleFMM.near_kernel(m))), m isa KernelIndependent ? "circles" : length(box[1]) == 2 ? "squares" : "cubes",
            bc.order, FlexibleFMM.nlevels(tr), length(bc.leaves), count(tr.ghost), N, t_cpu, N / t_cpu / 1e6, t_dev, N / t_dev / 1e6,
            t_cpu / t_dev, t_plan, maximum(abs, ud .- u0) / bc.scale, err, maximum(abs, u0 .- ue), err / (tol * bc.scale))
    return bc, dbc, fv, u
end
println("Metal device: ", Metal.current_device().name, ", Julia threads ", Threads.nthreads())
const K2 = Laplace2D(Float32)
run(K2, two, bbox; order=6, method=SquareKernelIndependent, min_level=5, max_level=5)      # compilation
println("uniform trees (min_level = max_level), two Gaussians:")
for (method, order, ml) in ((KernelIndependent, 8, 8), (KernelIndependent, 8, 9), (SquareKernelIndependent, 6, 10), (SquareKernelIndependent, 8, 8),
                            (SquareKernelIndependent, 8, 9), (SquareKernelIndependent, 8, 10), (SquareKernelIndependent, 12, 8),
                            (SquareKernelIndependent, 16, 8))
    run(K2, two, bbox; order=order, method=method, min_level=ml, max_level=ml)
end
println("adaptive, 400 Gaussians of widths 0.002 to 0.03:")
for (method, order) in ((KernelIndependent, 6), (SquareKernelIndependent, 6), (SquareKernelIndependent, 8))
    run(K2, many, bbox; order=order, method=method, min_level=7)
end
println("three dimensions, two Gaussians of widths 0.06 and 0.03, adaptive:")
run(Laplace3D(Float32), two3, bbox3; tol=1f-2)                                              # compilation
for (tol, order, p) in ((1f-2, 4, 4), (1f-3, 4, 4), (1f-4, 6, 6), (1f-4, 8, 6), (1f-4, 12, 6))
    run(CubeKernelIndependent{3}(Laplace3D(Float32); p=p), two3, bbox3; tol=tol, order=order)
end
println("Stokeslets, a flow of two Gaussian stream functions; N counts the components:")
run(Stokeslet2D(Float32), flow2, bbox; method=SquareKernelIndependent)                      # compilation
run(Stokeslet2D(Float32), flow2, bbox; method=SquareKernelIndependent, order=8, min_level=8, max_level=8)
run(Stokeslet2D(Float32), flow2, bbox; method=SquareKernelIndependent, order=8, min_level=9, max_level=9)
run(Stokeslet2D(Float32), flow2, bbox; method=SquareKernelIndependent)
run(Stokeslet2D(Float32), flow2, bbox)
run(Stokeslet3D(Float32), flow3, bbox3; tol=1f-2)
run(Stokeslet3D(Float32), flow3, bbox3; tol=1f-3)
run(Stokeslet3D(Float32), flow3, bbox3; order=8)
println("a non-finite density, then a clean one:")
bc, dbc, fv, u = run(K2, two, bbox; order=8, method=SquareKernelIndependent, min_level=4)
clean = Array(u)
bad = copy(bc.density)
bad[3, 7] = NaN32
bad[1, end] = Inf32
volume_potential!(u, dbc, MtlArray(bad))
println("   non-finite outputs with the bad density: ", count(!isfinite, Array(u)), " of ", length(u))
volume_potential!(u, dbc, fv)
println("   the next application equals the clean one bitwise: ", Array(u) == clean)
println("the device's memory, three box codes built, applied and dropped:")
bc = dbc = fv = u = nothing
GC.gc(true)
allocated() = Metal.device().currentAllocatedSize / 2^20
a0 = allocated()
held = 0.0
for _ in 1:3
    r = run(CubeKernelIndependent{3}(Laplace3D(Float32); p=6), two3, bbox3; tol=1f-4, order=8)
    global held = max(held, allocated() - a0)
    r = nothing
    GC.gc(true)
end
@printf("   %.0f MB held by one, %.0f MB left after the three are dropped\n", held, allocated() - a0)
