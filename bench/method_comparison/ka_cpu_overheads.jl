# The fixed costs on the CPU of the device path's pieces: BLAS.set_num_threads to 1 and back; a threaded loop of one
# iteration a thread (`@_threads`); a small product (1216 × 334 by 334 × n) by BLAS's threads, split over Julia
# threads (`_split_gemm!`), split with BLAS already on one thread, and on one thread; and a KernelAbstractions launch
# of one small workgroup with its synchronize, alone and right after a threaded loop, a product on BLAS's threads or
# another launch. Medians of 41.
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_cpu_overheads.jl
using FlexibleFMM, LinearAlgebra, Printf, KernelAbstractions
using FlexibleFMM: @_threads, _split_gemm!
med(f; n=41) = (f(); 1e3 * sort([@elapsed(f()) for _ in 1:n])[cld(n, 2)])
# the median time of g() run right after f()
function after(f, g; n=41)
    ts = Float64[]
    for _ in 1:n
        f()
        push!(ts, @elapsed g())
    end
    return 1e3 * sort(ts)[cld(n, 2)]
end
const X = zeros(Threads.nthreads())
loop!() = @_threads for i in eachindex(X)
    X[i] += 1
end
be = get_backend(zeros(2))
@kernel function _tiny!(y)
    i = @index(Global, Linear)
    @inbounds y[i] += 1.0
end
const Y = zeros(256)
launch() = (_tiny!(be, 256)(Y; ndrange=256); synchronize(be))

nb = BLAS.get_num_threads()
println("Julia threads ", Threads.nthreads(), ", BLAS threads ", nb, ", schedule ", FlexibleFMM._thread_schedule())
@printf("set_num_threads(1) and back: %.3f ms\n", med(() -> (BLAS.set_num_threads(1); BLAS.set_num_threads(nb))))
@printf("@_threads, one iteration a thread: %.3f ms\n", med(loop!))
BLAS.set_num_threads(1)
@printf("  with BLAS already on one thread: %.3f ms\n", med(loop!))
BLAS.set_num_threads(nb)
for n in (200, 2000)
    A, B, C = randn(1216, 334), randn(334, n), zeros(1216, n)
    f = 2.0 * 1216 * 334 * n / 1e9
    t1 = med(() -> mul!(C, A, B)); t2 = med(() -> _split_gemm!(C, A, B, false))
    BLAS.set_num_threads(1); t3 = med(() -> _split_gemm!(C, A, B, false)); t4 = med(() -> mul!(C, A, B)); BLAS.set_num_threads(nb)
    @printf("1216 × 334 × %4d (%.2f GFlop): BLAS threads %.3f ms, split %.3f, split with BLAS held at 1 %.3f, one thread %.3f\n",
            n, f, t1, t2, t3, t4)
end
A, B, C = randn(1216, 334), randn(334, 2000), zeros(1216, 2000)
@printf("KA launch and synchronize: %.3f ms\n", med(launch))
@printf("  right after @_threads:   %.3f ms\n", after(loop!, launch))
@printf("  right after BLAS's mul!: %.3f ms\n", after(() -> mul!(C, A, B), launch))
@printf("  right after a launch:    %.3f ms\n", after(launch, launch))
BLAS.set_num_threads(1)
@printf("  right after a split product, BLAS held at 1: %.3f ms\n", after(() -> _split_gemm!(C, A, B, false), launch))
BLAS.set_num_threads(nb)
# a product right after a launch (POCL's threads may still spin), at the S2M's shape of a level of "many"
A2, B2, C2 = randn(152, 334), randn(334, 8000), zeros(152, 8000)
@printf("152 × 334 × 8000 by BLAS's threads: %.3f ms alone, %.3f ms right after a launch\n", med(() -> mul!(C2, A2, B2)), after(launch, () -> mul!(C2, A2, B2)))
@printf("  split: %.3f ms alone, %.3f ms right after a launch\n", med(() -> _split_gemm!(C2, A2, B2, false)), after(launch, () -> _split_gemm!(C2, A2, B2, false)))
G = zeros(334, 8000); src = Int32.(rand(1:8000, 8000)); F2 = randn(334, 8000)
@kernel function _gcols!(G, @Const(F), @Const(src))
    c = @index(Group, Linear); l = @index(Local, Linear); gs = @groupsize()[1]
    @inbounds begin
        s = Int(src[c]); j = l
        while j <= size(G, 1)
            G[j, c] = F[j, s]; j += gs
        end
    end
end
gat() = (_gcols!(be, 256)(G, F2, src; ndrange=256 * 8000); synchronize(be))
@printf("  split right after a gather of its columns: %.3f ms; the gather alone %.3f ms\n", after(gat, () -> _split_gemm!(C2, A2, G, false)), med(gat))
BLAS.set_num_threads(1)
@printf("  split, BLAS held at 1, right after the gather: %.3f ms\n", after(gat, () -> _split_gemm!(C2, A2, G, false)))
BLAS.set_num_threads(nb)
