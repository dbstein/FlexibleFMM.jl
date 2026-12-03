# FlexibleFMM's box code on volumential's 2D benchmark problem, u = exp(-120 |x|^2) on the unit
# square centred at the Gaussian, f = -Δu. ARGS: blas, then cases "tol" (everything from tol) or
# "tol:order:level" (a uniform tree of that level, root = level 1).
const BLASLIB = ARGS[1]
using LinearAlgebra
if BLASLIB == "accelerate"
    const libacc = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
    BLAS.lbt_forward(libacc; clear=false, suffix_hint="\x1a\$NEWLAPACK"); BLAS.lbt_forward(libacc; suffix_hint="\x1a\$NEWLAPACK\$ILP64")
end
using FlexibleFMM, StaticArrays, Printf
import Logging
const α = 120.0
f(x, y) = (r2 = (x - 0.5)^2 + (y - 0.5)^2; (4α - 4α^2 * r2) * exp(-α * r2))
uex(x) = exp(-α * ((x[1] - 0.5)^2 + (x[2] - 0.5)^2))
function best(g, secs)
    t = Inf; t0 = time(); k = 0
    while k < 3 || time() - t0 < secs
        t = min(t, @elapsed g()); k += 1
    end
    return t
end
function case(tol; kw...)
    tb = @elapsed bc = Logging.with_logger(Logging.NullLogger()) do
        BoxCode(Laplace2D(), f; bbox=(SVector(0.0, 0.0), 1.0), tol=tol, threaded=true, kw...)
    end
    ws = BoxWorkspace(bc); u = similar(bc.density)
    t1 = @elapsed volume_potential!(u, bc, bc.density, ws)
    tt = best(() -> volume_potential!(u, bc, bc.density, ws), 1.0)
    ue = uex.(box_nodes(bc))
    e = u - ue
    @printf("ours2d %-10s tol %.0e order %2d nequiv %2d | leaves %6d nodes %8d | build %.3f first %.4f run %.5f | nodes/s %.3g | relmax %.3e rel_l2 %.3e\n",
            BLASLIB, tol, bc.order, bc.fmm.method.nequiv, length(bc.leaves), length(u), tb, t1, tt, length(u) / tt,
            maximum(abs, e) / maximum(abs, ue), norm(e) / norm(ue))
    flush(stdout)
end
Logging.with_logger(Logging.NullLogger()) do
    redirect_stdout(devnull) do; case(1e-3); case(1e-3; order=4, min_level=4, max_level=4); end
end
for a in ARGS[2:end]
    s = split(a, ":")
    tol = parse(Float64, s[1])
    length(s) == 1 ? case(tol) : case(tol; order=parse(Int, s[2]), min_level=parse(Int, s[3]), max_level=parse(Int, s[3]))
end
