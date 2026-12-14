# Where the black box's extra time goes in the host box code: the stages of one application (best of 5 each),
# the cube at its planned p against the black box at the p that matches its error.
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf
using FlexibleFMM: BoxWorkspace, _set_densities!, upward_pass!, downward_pass!, VolumeS2M, _far!, _near!, _values!
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
best(f) = (f(); minimum(@elapsed(f()) for _ in 1:5))
for (name, tol, pc, pb) in [("two", 1e-5, 6, 7), ("many", 1e-5, 6, 7), ("flow", 1e-5, 8, 8)]
    line = first(l for l in eachline(PLANS) if split(l)[1] == name && parse(Float64, split(l)[2]) == tol)
    s = split(line); q, n = parse.(Int, s[3:4]); rt = parse(Float64, s[6]); lo, hi = parse.(Int, s[7:8])
    K, F = PROBLEMS[name]
    for m in (CubeKernelIndependent{3}(K; p=pc), BlackBox(K; p=pb))
        bc = BoxCode(m, F; bbox=box, tol=tol, order=q, degree=n, refine_tol=rt, min_level=lo, max_level=hi)
        ws = BoxWorkspace(bc, eltype(bc.density)); fv = bc.density
        nb = FlexibleFMM.BLAS.get_num_threads(); FlexibleFMM.BLAS.set_num_threads(1)
        _set_densities!(ws, bc, fv)
        tup = best(() -> upward_pass!(ws.state, bc.fmm, VolumeS2M(bc, ws)))
        tdn = best(() -> downward_pass!(ws.state, bc.fmm))
        tfar = best(() -> (fill!(ws.U, 0); _far!(ws.U, bc, ws)))
        tnear = best(() -> _near!(ws.U, bc, ws))
        FlexibleFMM.BLAS.set_num_threads(nb)
        @printf("%-5s %-22s up %7.1f  down %7.1f  far (L2T) %6.1f  near %7.1f ms\n", name,
                string(nameof(typeof(m)), " p ", m isa BlackBox ? FlexibleFMM.order(m) : m.p), 1e3tup, 1e3tdn, 1e3tfar, 1e3tnear)
        flush(stdout)
    end
end
