# A gather of columns (X[:, c] = F[:, src[c]], 334 rows, 4·10⁵ columns of a 334 × 15800 F, the box code's colleague
# stack of "many") on the CPU: KernelAbstractions (POCL) a workgroup per column, and a threaded Julia loop; with a
# fill of the same bytes and a copy for reference.
#   julia --project=. -t N bench/method_comparison/ka_cpu_gather.jl
using KernelAbstractions, Printf, Random
be = get_backend(zeros(2))
@kernel function gather1!(X, @Const(F), @Const(src))
    c = @index(Group, Linear)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        nq = size(X, 1); s = Int(src[c]); o = (c - 1) * nq
        j = l
        while j <= nq
            X[o+j] = F[j, s]
            j += gs
        end
    end
end
function jl_gather!(X, F, src)
    nq = size(X, 1)
    Threads.@threads :static for c in axes(X, 2)
        s = src[c]
        @inbounds @simd for j in 1:nq
            X[j, c] = F[j, s]
        end
    end
end
function jl_fill!(X)
    Threads.@threads :static for c in axes(X, 2)
        @inbounds @simd for j in axes(X, 1)
            X[j, c] = 0.0
        end
    end
end
best(f) = (f(); synchronize(be); t = Inf; for _ in 1:7; t = min(t, @elapsed (f(); synchronize(be))); end; 1e3t)
nq = 334; nl = 15800; ncols = 400_000
Random.seed!(1)
F = randn(nq, nl); src = Int32.(rand(1:nl, ncols)); X = zeros(nq, ncols)
GB = 8nq * ncols / 1e9
println("Julia threads ", Threads.nthreads(), "; gather of $ncols columns of $nq ($(round(GB; digits=2)) GB written)")
for gs in (64, 256)
    t = best(() -> gather1!(be, gs)(X, F, src; ndrange=gs * ncols))
    @printf("  KernelAbstractions, %3d work-items: %8.2f ms (%5.0f GB/s written)\n", gs, t, GB / t * 1e3)
end
t = best(() -> jl_gather!(X, F, src)); @printf("  threaded Julia loop:               %8.2f ms (%5.0f GB/s)\n", t, GB / t * 1e3)
t = best(() -> jl_fill!(X)); @printf("  threaded fill:                     %8.2f ms (%5.0f GB/s)\n", t, GB / t * 1e3)
t = best(() -> fill!(X, 0.0)); @printf("  fill! (one thread):                %8.2f ms (%5.0f GB/s)\n", t, GB / t * 1e3)
