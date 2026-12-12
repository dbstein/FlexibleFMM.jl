# `_batched_mul!` on the CPU by slice shape: over Julia threads with BLAS on one thread, against a loop of
# BLAS-threaded GEMMs, and the cost of toggling BLAS's threads. Env: SHAPES="m:k:n:ns,..." (Float64).
# OPENBLAS_NUM_THREADS=24 julia --project=. -t 96 bench/method_comparison/ka_cpu_bmul.jl
using FlexibleFMM, LinearAlgebra, Printf
const F = FlexibleFMM
nb = BLAS.get_num_threads()
t = minimum(@elapsed((BLAS.set_num_threads(1); BLAS.set_num_threads(nb))) for _ in 1:20)
@printf "BLAS threads %d, Julia threads %d; toggling BLAS to 1 and back: %.1f µs\n" nb Threads.nthreads() 1e6t
for s in split(get(ENV, "SHAPES", "107:107:96:316,107:107:256:316,473:473:64:316,473:473:64:40,473:473:64:4,216:216:4096:27,1000:1000:4096:8"), ",")
    m, k, n, ns = parse.(Int, split(s, ":"))
    A = randn(m, k, ns); X = randn(k, n, ns); Y = zeros(m, n, ns)
    loop!() = (for i in 1:ns; mul!(view(Y, :, :, i), view(A, :, :, i), view(X, :, :, i)); end)
    best(fn) = (fn(); minimum(@elapsed(fn()) for _ in 1:5))
    tl = best(loop!); tt = best(() -> F._batched_mul_threaded!(Y, A, X)); tb = best(() -> F._batched_mul!(Y, A, X))
    gf = 2.0 * m * k * n * ns / 1e9
    @printf "%4d × %4d × %5d × %3d slices (%6.2f GFlop): loop %8.2f ms (%5.0f GF/s), threaded %8.2f ms (%5.0f GF/s), _batched_mul! %8.2f ms (%s)\n" m k n ns gf 1e3tl gf / tl 1e3tt gf / tt 1e3tb (F._threaded_slices(Y, A, X) ? "threaded" : "loop")
end
