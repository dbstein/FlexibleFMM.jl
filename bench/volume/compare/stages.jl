# stage split of one application for a few grid points of ours.jl (papers' Gaussian, Accelerate)
const libacc = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
using LinearAlgebra
BLAS.lbt_forward(libacc; clear=false, suffix_hint="\x1a\$NEWLAPACK"); BLAS.lbt_forward(libacc; suffix_hint="\x1a\$NEWLAPACK\$ILP64")
using FlexibleFMM, StaticArrays, Printf
using FlexibleFMM: BoxWorkspace, VolumeS2M, _set_densities!, _far!, _near!, upward_pass!, downward_pass!
import Logging
const σ = 1 / sqrt(160)
f(x, y, z) = (r2 = (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2; (6 / σ^2 - 4r2 / σ^4) * exp(-r2 / σ^2))
best(g) = (g(); minimum(@elapsed(g()) for _ in 1:7))
for (tol, q, p) in ((1e-2, 10, 6), (1e-3, 12, 8), (1e-5, 12, 10))
    bc = Logging.with_logger(Logging.NullLogger()) do
        BoxCode(CubeKernelIndependent{3}(Laplace3D(); p=p), f; bbox=(SVector(0.0, 0.0, 0.0), 1.0), tol=tol, order=q, threaded=true)
    end
    ws = BoxWorkspace(bc); u = similar(bc.density)
    tt = best(() -> volume_potential!(u, bc, bc.density, ws))
    t1 = best(() -> _set_densities!(ws, bc, bc.density))
    t2 = best(() -> upward_pass!(ws.state, bc.fmm, VolumeS2M(bc, ws)))
    t3 = best(() -> downward_pass!(ws.state, bc.fmm))
    t4 = best(() -> _far!(u, bc, ws))
    t5 = best(() -> _near!(u, bc, ws))
    @printf("order %2d p %2d leaves %4d ghosts %4d | apply %.4f = dens %.4f up %.4f down %.4f L2T %.4f near %.4f\n",
            q, p, length(bc.leaves), count(bc.fmm.tree.ghost), tt, t1, t2, t3, t4, t5)
end
