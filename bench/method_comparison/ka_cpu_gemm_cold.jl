# The box code's product shapes (C = A·B) split over Julia threads with BLAS on one thread (`_split_gemm!`), each
# split into rb row blocks × cb column blocks, with the caches warm (the product repeated) and cold (a threaded
# write of 2 GB before each, as an application's gathers and scatters leave them): GFlop/s, best of 5. "rule" is
# `_split_gemm_blocks`'s choice.
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_cpu_gemm_cold.jl
using FlexibleFMM, LinearAlgebra, Printf
using FlexibleFMM: @_threads, _split_gemm_blocks, _blas_hold, _blas_release
function split!(C, A, B, rb::Int, cb::Int)
    m, n = size(C)
    mb, nb = cld(m, rb), cld(n, cb)
    h = _blas_hold()
    @_threads for t in 1:rb*cb
        i, j = (t - 1) % rb, (t - 1) ÷ rb
        r = i*mb+1:min((i + 1) * mb, m)
        c = j*nb+1:min((j + 1) * nb, n)
        isempty(r) || isempty(c) || mul!(view(C, r, c), view(A, r, :), view(B, :, c))
    end
    _blas_release(h)
    return C
end
const W = zeros(2^28)                                       # 2 GB
function flush!()
    nt = Threads.nthreads(); b = cld(length(W), nt)
    @_threads for t in 1:nt
        v = view(W, (t-1)*b+1:min(t * b, length(W)))
        v .+= 1.0
    end
end
function rate(C, A, B, rb, cb; cold::Bool)
    split!(C, A, B, rb, cb)
    t = Inf
    for _ in 1:5
        cold && flush!()
        t0 = time_ns(); split!(C, A, B, rb, cb); t = min(t, 1e-9 * (time_ns() - t0))
    end
    return 2.0 * size(A, 1) * size(A, 2) * size(B, 2) / t / 1e9
end
nt = Threads.nthreads()
println("Julia threads $nt, BLAS threads ", BLAS.get_num_threads())
shapes = [("many same cat", 335, 9018, 2048), ("many fine cat", 335, 2672, 2048), ("many coarse", 2680, 334, 3840),
          ("many M2L", 1216, 1216, 4096), ("many M2L short", 1216, 1216, 1536), ("many S2M", 1216, 334, 8000),
          ("many L2T", 334, 1216, 8000), ("flow same cat", 1278, 34425, 1024), ("flow coarse", 10224, 1275, 352),
          ("flow M2L", 7112, 7112, 768), ("two same cat", 426, 11475, 1024), ("paper same cat", 257, 6912, 128)]
for (name, m, k, n) in shapes
    A, B = randn(m, k), randn(k, n); C = zeros(m, n)
    rr, rc = _split_gemm_blocks(m, k, n, sizeof(A), nt)
    splits = unique([(rr, rc); [(rb, nt ÷ rb) for rb in (1, 2, 4, 8, 16) if nt ÷ rb >= 1 && rb <= m ÷ 32]])
    for cold in (false, true)
        line = @sprintf("%-15s %5d × %5d × %5d (A %6.1f MB) %s |", name, m, k, n, sizeof(A) / 2^20, cold ? "cold" : "warm")
        for (rb, cb) in splits
            line *= @sprintf(" %s%d×%d %5.0f", (rb, cb) == (rr, rc) ? "rule " : "", rb, cb, rate(C, A, B, rb, cb; cold=cold))
        end
        println(line); flush(stdout)
    end
end
