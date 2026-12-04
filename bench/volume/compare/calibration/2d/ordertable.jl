# the order table of docs/boxcode.md on the current code: Gaussians of widths 0.05 and 0.01, min_level 5, KernelIndependent
# with its calibrated nequiv, the refinement at c·tol (c given; the code's own factor divided out)
using LinearAlgebra, FlexibleFMM, StaticArrays, Printf
use_accelerate() || error("no Accelerate")
using FlexibleFMM: BoxWorkspace, method_for_tolerance
const C = parse(Float64, ARGS[1])
const SLACK = isdefined(FlexibleFMM, :_refinement_slack) ? FlexibleFMM._refinement_slack(Val(2)) : 1.0
const G = ((SVector(0.40, 0.45), 0.05), (SVector(0.62, 0.57), 0.01))
f(x, y) = sum(((c, σ),) -> (r2 = (x - c[1])^2 + (y - c[2])^2; (4 / σ^2 - 4r2 / σ^4) * exp(-r2 / σ^2)), G)
u(x) = sum(((c, σ),) -> exp(-sum(abs2, x - c) / σ^2), G)
function best(g); g(); t = Inf; t0 = time(); k = 0; while k < 5 || time() - t0 < 0.3; t = min(t, @elapsed g()); k += 1; end; t; end
for T in (1e-3, 1e-6, 1e-9, 1e-12)
    cells = String[]
    for q in 4:2:16
        bc = BoxCode(method_for_tolerance(KernelIndependent, Laplace2D(), T), f; bbox=(SVector(0.0, 0.0), 1.0), tol=C * T / SLACK, order=q, min_level=5, threaded=true)
        N = length(bc.density)
        N > 4e6 && (push!(cells, ""); continue)
        ws = BoxWorkspace(bc); v = similar(bc.density)
        t = best(() -> volume_potential!(v, bc, bc.density, ws))
        e = maximum(abs, v - [u(x) for x in box_nodes(bc)]) / (T * bc.scale)
        push!(cells, @sprintf("%.1f, %.1f ms (%.2f)", N / 1e3, 1e3t, e))
    end
    println("| `", T, "` | ", join(cells, " | "), " |"); flush(stdout)
end
