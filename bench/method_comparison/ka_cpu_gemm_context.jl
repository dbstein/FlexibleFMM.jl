# The device box code's coarse-pair and translation GEMMs on the CPU backend, on their own arrays: alone (best of
# repeats), right after the launch that fills their input (as an application runs them), after that launch and a
# pause, and on fresh arrays of the same shapes; GFlop/s each. For a gap between the products in an application
# and the same shapes in ka_cpu_gemm_split.jl. The coarse pairs' are the kernels' near field's (`near_kernels=true`).
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_cpu_gemm_context.jl [names...]
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using KernelAbstractions
using FlexibleFMM: DeviceBoxCode, _gemm!, _coarse_gather!, _block_gather!, _split_gemm_blocks
function best(g; mintime=0.5)
    g(); t, k, t0 = Inf, 0, time()
    while k < 5 || time() - t0 < mintime
        t = min(t, @elapsed g()); k += 1
    end
    return t
end
gf(A, n, t) = 2.0 * size(A, 1) * size(A, 2) * n / t / 1e9
function report(what, A, X, Y, fill_input!)
    be = get_backend(X)
    n = size(X, 2)
    rb, cb = _split_gemm_blocks(size(A, 1), size(A, 2), n, sizeof(A), Threads.nthreads())
    t_alone = best(() -> _gemm!(Y, A, X))
    ts = Inf
    for _ in 1:10
        fill_input!(); synchronize(be)
        t0 = time_ns(); _gemm!(Y, A, X); ts = min(ts, 1e-9 * (time_ns() - t0))
    end
    tp = Inf
    for _ in 1:10
        fill_input!(); synchronize(be); sleep(0.02)
        t0 = time_ns(); _gemm!(Y, A, X); tp = min(tp, 1e-9 * (time_ns() - t0))
    end
    A2, X2, Y2 = randn(size(A)...), randn(size(X)...), similar(Y)
    t_fresh = best(() -> _gemm!(Y2, A2, X2))
    @printf("    %-8s %5d × %5d × %5d (A %6.1f MB) %2d×%-2d | alone %6.0f | after its launch %6.0f | after a pause %6.0f | fresh arrays %6.0f GF/s\n",
            what, size(A, 1), size(A, 2), n, sizeof(A) / 2^20, rb, cb, gf(A, n, t_alone), gf(A, n, ts), gf(A, n, tp), gf(A, n, t_fresh))
    flush(stdout)
end
println(config_line())
for (name, tol, bc) in stage_cases(isempty(ARGS) ? ["many", "flow"] : ARGS)
    d = DeviceBoxCode(bc; near_kernels=true)
    be = get_backend(d.F)
    fv = randn(d.nv, d.nleaves); u = similar(fv)
    volume_potential!(u, d, fv)
    @printf("%-6s tol %.0e\n", name, tol)
    gv = min(d.nq, 256)
    for cl in eachindex(d.coarse), (k, (ra, nr, pa, np)) in enumerate(d.coarse_chunks[cl])
        len = FlexibleFMM._fine_len(max(d.near_chunk, size(d.same_src, 1)), d.coarse_chunks[cl], k)
        X, Y = d.Xc[len], d.Yc[len]
        g!() = _coarse_gather!(be, gv)(X, d.F, d.coarse_src[cl], d.coarse_perm[cl], d.nodes, d.sgn, Int32(pa), Int32(np); ndrange=gv * size(X, 2))
        report("coarse $cl", d.coarse[cl], X, Y, g!)
    end
    bm = d.blocks
    if bm !== nothing
        Mp = d.plan.multipoles
        nb = size(bm.idx, 1); gb = min(nb, 256)
        for ch in bm.chunks
            Gc, Yc = bm.Gc[ch.len], bm.Yc[ch.len]
            g!() = _block_gather!(be, gb)(Gc, Mp, bm.src, bm.f, Int32(ch.a), Int32(ch.npk), bm.idx, bm.sgn; ndrange=gb * size(Gc, 2))
            report("M2L $(ch.class)", bm.B[ch.class], Gc, Yc, g!)
        end
    end
end
