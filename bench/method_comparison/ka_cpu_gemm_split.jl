# Run: OPENBLAS_THREAD_TIMEOUT=4 OPENBLAS_NUM_THREADS=nb julia --project=. -t N bench/method_comparison/ka_cpu_gemm_split.jl
# The box code's product shapes (C = A·B) on the CPU: BLAS's threads, and over Julia threads with BLAS on one thread,
# split into rb row blocks × cb column blocks (rb·cb ≈ tasks), each task one BLAS call on its block. "auto" chooses
# rb to minimize the bytes the tasks read, |A|·cb + |B|·rb, rows a block at least 64.
using LinearAlgebra, Printf
function best(g; mintime=0.3)
    g(); t, k, t0 = Inf, 0, time()
    while k < 3 || time() - t0 < mintime
        t = min(t, @elapsed g()); k += 1
    end
    return t
end
function split!(C, A, B, rb::Int, cb::Int)
    m, n = size(C)
    rows = collect(Iterators.partition(1:m, cld(m, rb)))
    cols = collect(Iterators.partition(1:n, cld(n, cb)))
    jobs = [(r, c) for c in cols for r in rows]
    nb = BLAS.get_num_threads(); BLAS.set_num_threads(1)
    Threads.@threads :static for (r, c) in jobs
        mul!(view(C, r, c), view(A, r, :), view(B, :, c))
    end
    BLAS.set_num_threads(nb)
    C
end
function auto(m, k, n, T)
    best_rb, best_cost = 1, Inf
    for rb in 1:min(T, cld(m, 64))
        cb = cld(T, rb)
        cb > cld(n, 8) && continue
        cost = 8.0 * (m * k * cb + k * n * rb)
        cost < best_cost && ((best_rb, best_cost) = (rb, cost))
    end
    return best_rb, cld(T, best_rb)
end
T = Threads.nthreads()
println("Julia threads $T, BLAS threads ", BLAS.get_num_threads())
shapes = [("same cat", 335, 9018, 2048), ("fine cat", 335, 2672, 2048), ("coarse", 2680, 334, 2048), ("M2L", 1216, 1216, 4096),
          ("M2L small", 1216, 1216, 1536), ("S2M", 1216, 334, 8000), ("L2T", 334, 1216, 8000), ("M2M", 152, 1216, 2000),
          ("flow same cat", 1278, 34425, 1024), ("flow coarse", 10224, 1275, 1024), ("flow M2L", 7112, 7112, 1024),
          ("two same cat", 426, 11475, 1024), ("paper same cat", 257, 6912, 128)]
for (name, m, k, n) in shapes
    A, B, C = randn(m, k), randn(k, n), zeros(m, n)
    f = 2.0 * m * k * n
    rb, cb = auto(m, k, n, T)
    line = @sprintf("%-14s %5d × %5d × %5d (A %6.1f MB, B %6.1f MB): BLAS %5.0f GF/s | auto %d×%d %5.0f",
                    name, m, k, n, 8m * k / 1e6, 8k * n / 1e6, f / best(() -> mul!(C, A, B)) / 1e9, rb, cb, f / best(() -> split!(C, A, B, rb, cb)) / 1e9)
    for r in (1, 2, 4, 8, 16)
        r <= cld(m, 32) || continue
        line *= @sprintf(" | %d×%d %5.0f", r, cld(T, r), f / best(() -> split!(C, A, B, r, cld(T, r))) / 1e9)
    end
    println(line); flush(stdout)
end
