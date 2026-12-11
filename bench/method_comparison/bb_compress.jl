# The black box's compression routes at high orders (`_bb_compress`): time, ranks and the compressed translations'
# error (the largest |M2L_f − U·C_f·Vᴴ| over the far offsets, of the largest entry), at the default cutoff (a
# hundredth of the interpolation error), for the 3D kernels.
#   julia --project=. -t auto bench/method_comparison/bb_compress.jl [kernel=laplace|stokes] [p=10,12]
#         [routes=qr,plain,sectors]
# qr: the QR of the stacked forms; plain: the deflated Gram; sectors: the deflated Gram by the reflections' parities
# (the default for a covariant kernel). Below a cutoff of 1e-8 the default is the deflated route, above it the Gram
# route (with the sectors), which this script runs as `gram` (routes=gram).
using FlexibleFMM, LinearAlgebra, Printf
const F = FlexibleFMM
kv = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
ps = parse.(Int, split(get(kv, "p", "10,12"), ","))
kern = get(kv, "kernel", "laplace") == "stokes" ? Stokeslet3D() : Laplace3D()
routes = split(get(kv, "routes", "qr,plain,sectors"), ",")
println("Julia threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads(), ", ", Sys.cpu_info()[1].model,
        ", kernel ", nameof(typeof(kern)))
for p in ps
    m = BlackBox{3}(kern; p=p)
    nc = F.ncomp(kern, Val(3))
    w = 0.25
    ta = @elapsed ((A, sc) = F._bb_forms(m, w))
    interp = F._bb_interpolation_error(m, w, A, sc)
    tol = interp / 100
    nf = length(F.far_offsets(Val(3)))
    secs = F._bb_sectors(Val(3), p, nc)
    function err(c)
        e = 0.0; big = 0.0
        for f in 1:nf
            a = F._bb_dense(A, sc, f)
            e = max(e, maximum(abs, a - c.U * c.C[:, :, f] * c.Vt)); big = max(big, maximum(abs, a))
        end
        return e / big
    end
    @printf("p %2d  N %4d  forms %.1f s  interpolation error %.1e  cutoff %.1e\n", p, size(A[1], 1), ta, interp, tol)
    for r in routes
        kw = r == "qr" ? (; route=:qr) : r == "plain" ? (; route=:deflated) : r == "gram" ? (; sectors=secs, route=:gram) :
             (; sectors=secs, route=:deflated)
        t = @elapsed (c = F._bb_compress(A, sc, tol, interp, nf; kw...))
        @printf("  %-8s %7.1f s  ranks %d %d  error %.2e\n", r, t, size(c.U, 2), size(c.Vt, 1), err(c))
        flush(stdout)
    end
    # the whole of the level's operators, as an FMM builds them (the default route)
    tl = @elapsed F.level_operators(m, w)
    @printf("  level_operators, the default route: %.1f s\n", tl)
    flush(stdout)
end
