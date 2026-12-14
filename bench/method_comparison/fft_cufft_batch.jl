# Batched 3D real FFTs of the cube's padded surface lattice, (2p)^3 per box, Float32 on CUDA:
# the cost of the transforms an FFT M2L would add (one forward per source box, one inverse per target box).
# julia --project=bench/cuda bench/method_comparison/fft_cufft_batch.jl
using CUDA, CUDA.CUFFT, LinearAlgebra
function best(f; n=20)
    f(); CUDA.synchronize()
    t = Inf
    for _ in 1:n
        t0 = time_ns(); f(); CUDA.synchronize(); t = min(t, (time_ns() - t0) / 1e6)
    end
    t
end
println(CUDA.name(CUDA.device()))
for p in (4, 6, 8), nb in (1_000, 19_000)
    n = 2p
    x = CUDA.rand(Float32, n, n, n, nb)
    P = plan_rfft(x, 1:3)
    X = P * x
    Pi = plan_irfft(X, n, 1:3)
    y = similar(x)
    tf = best(() -> mul!(X, P, x))
    ti = best(() -> mul!(y, Pi, X))
    nf = (p + 1) * n^2
    bytes = nb * (n^3 * 4 + nf * 8)
    println("p $p  boxes $(lpad(nb, 6)) | grid $(n)^3, $nf frequencies | forward $(round(tf, digits=3)) ms  inverse $(round(ti, digits=3)) ms | ",
            round(bytes / (tf * 1e-3) / 1e9, digits=0), " GB/s forward")
end
