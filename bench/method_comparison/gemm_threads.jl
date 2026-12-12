# Concurrent single-threaded GEMMs, one per Julia thread, as a near field run by threads would make them: the
# aggregate rate of (nq × nq)·(nq × N) products with a table shared by all threads (CLASSES tables in turn), against
# one BLAS-threaded product of all the columns.  julia --project=. -t N gemm_threads.jl
using LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "common.jl"))
println(config_line())
nth = Threads.nthreads()
nb0 = BLAS.get_num_threads()
ncl = parse(Int, get(ENV, "CLASSES", "22"))
for nq in (256, 334, 425, 1275), N in (64, 128, 256, 512)
    tabs = [rand(nq, nq) for _ in 1:ncl]
    G = [rand(nq, N) for _ in 1:nth]; R = [zeros(nq, N) for _ in 1:nth]
    reps = max(1, round(Int, 3e9 / (2.0 * nq^2 * N)))       # ≈ 3 GFlop per thread, ≈ 50 ms at full rate
    function run()
        BLAS.set_num_threads(1)
        try
            Threads.@threads :static for t in 1:nth
                for r in 1:reps
                    mul!(R[t], tabs[mod1(r + t, ncl)], G[t])
                end
            end
        finally
            BLAS.set_num_threads(nb0)
        end
    end
    run()
    t = minimum(@elapsed(run()) for _ in 1:3)
    fl = 2.0 * nq^2 * N * nth * reps
    # the same columns as one BLAS-threaded product per table
    Gb = rand(nq, N * nth); Rb = zeros(nq, N * nth)
    rb() = for r in 1:reps; mul!(Rb, tabs[mod1(r, ncl)], Gb); end
    rb()
    tb = minimum(@elapsed(rb()) for _ in 1:3)
    @printf("nq %5d N %4d | threads × 1-thread BLAS %7.1f GF/s (%5.1f per thread) | one BLAS-threaded product (%d threads) %7.1f GF/s\n",
            nq, N, fl / t / 1e9, fl / t / 1e9 / nth, nb0, fl / tb / 1e9)
end
