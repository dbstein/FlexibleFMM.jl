# Where the fixed cost of GEMMs over Julia threads comes from (473 × 473 × 64, Float64).
using LinearAlgebra, Printf
nb = BLAS.get_num_threads()
m, k, n = 473, 473, 64
f!(Y, A, X, i) = mul!(view(Y, :, :, i), view(A, :, :, i), view(X, :, :, i))
function thr_dyn!(Y, A, X)
    Threads.@threads :dynamic for i in axes(Y, 3)
        f!(Y, A, X, i)
    end
end
function thr_static!(Y, A, X)
    Threads.@threads :static for i in axes(Y, 3)
        f!(Y, A, X, i)
    end
end
ser!(Y, A, X) = foreach(i -> f!(Y, A, X, i), axes(Y, 3))
toggled!(Y, A, X) = (BLAS.set_num_threads(1); thr_dyn!(Y, A, X); BLAS.set_num_threads(nb))
one_after_toggle!(Y, A, X) = (BLAS.set_num_threads(1); BLAS.set_num_threads(nb); f!(Y, A, X, 1))
best(fn, a...) = (fn(a...); minimum(@elapsed(fn(a...)) for _ in 1:7))
for ns in (4, 40, 316)
    A = randn(m, k, ns); X = randn(k, n, ns); Y = zeros(m, n, ns)
    t1 = best(toggled!, Y, A, X)
    t2 = best(thr_dyn!, Y, A, X)
    BLAS.set_num_threads(1)
    t3 = best(thr_dyn!, Y, A, X); t5 = best(thr_static!, Y, A, X); t4 = best(ser!, Y, A, X)
    BLAS.set_num_threads(nb)
    t6 = best(one_after_toggle!, Y, A, X); t7 = best(f!, Y, A, X, 1)
    @printf "%3d slices: toggled+threaded %7.2f, threaded at BLAS %d %7.2f, BLAS 1 threaded %7.2f (static %7.2f), BLAS 1 serial %7.2f; one GEMM after a toggle %6.2f, without %6.2f ms\n" ns 1e3t1 nb 1e3t2 1e3t3 1e3t5 1e3t4 1e3t6 1e3t7
end
