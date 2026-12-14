# The host box code with the black box against the cube method on the same trees (the planned "two 1e-5",
# "flow 1e-5" and "many 1e-5" trees): error against the cube at p = 12 on that tree, in units of tol·scale, and
# the time of an application (best of 5). CUTS=c,… adds the black box compressed at c·tol (its default otherwise).
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
FlexibleFMM.BLAS.set_num_threads(min(16, Sys.CPU_THREADS ÷ 2))
const CUTS = [nothing; [parse(Float64, c) for c in split(get(ENV, "CUTS", ""), ",") if !isempty(c)]]
for (name, tol) in [("two", 1e-5), ("flow", 1e-5), ("many", 1e-5)]
    line = first(l for l in eachline(PLANS) if split(l)[1] == name && parse(Float64, split(l)[2]) == tol)
    s = split(line); q, n, p0 = parse.(Int, s[3:5]); rt = parse(Float64, s[6]); lo, hi = parse.(Int, s[7:8])
    K, F = PROBLEMS[name]
    mk(m) = BoxCode(m, F; bbox=box, tol=tol, order=q, degree=n == 0 ? nothing : n, refine_tol=rt, min_level=lo, max_level=hi)
    ref = mk(CubeKernelIndependent{3}(K; p=12))
    uref = volume_potential!(similar(ref.density), ref)
    S = ref.scale
    @printf("%s tol %.0e: q %d n %d, %d leaves, reference cube p 12 (planned p %d)\n", name, tol, q, n, length(ref.leaves), p0)
    for m in [CubeKernelIndependent{3}(K; p=4), CubeKernelIndependent{3}(K; p=6), CubeKernelIndependent{3}(K; p=8),
              [BlackBox(K; p=p, tol=c === nothing ? nothing : c * tol) for p in 4:8 for c in CUTS]...]
        tb = @elapsed bc = mk(m)
        length(bc.leaves) == length(ref.leaves) || error("tree differs")
        u = similar(bc.density); ws = BoxWorkspace(bc, eltype(bc.density))
        volume_potential!(u, bc, bc.density, ws)
        t = minimum(@elapsed(volume_potential!(u, bc, bc.density, ws)) for _ in 1:5)
        err = maximum(abs, u .- uref) / (tol * S)
        @printf("  %-34s build %7.2f s  run %8.1f ms  off %.3f tol·scale\n", string(nameof(typeof(m)), " p ", m isa BlackBox ? FlexibleFMM.order(m) : m.p, m isa BlackBox && !isnan(m.tol) ? string(" cut ", m.tol / tol, "·tol") : ""), tb, 1e3t, err)
        flush(stdout)
    end
end
