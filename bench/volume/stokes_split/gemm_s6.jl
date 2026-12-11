# On the A6000: the near field's same-level product for the Stokeslet (27 slots of (3k × 3k)·(3k × len), batched) against
# the six-product form with the blocks' symmetry (162 of (k × k)·(k × len), batched), with the adds it needs (the
# inputs x_a + x_b, three per slot; the outputs Q_a + P_ab + P_ac, six adds of k × len per slot), and Laplace's (27 of
# (k × k)·(k × len)). len is the device box code's near chunk.
#     julia --project=bench/cuda -t auto bench/volume/stokes_split/gemm_s6.jl
using CUDA, FlexibleFMM, Printf
using CUDA.CUBLAS
const FM = FlexibleFMM
function best(g; mintime=0.5)
    g(); CUDA.synchronize()
    t = Inf; k = 0; t0 = time()
    while k < 5 || time() - t0 < mintime
        t = min(t, CUDA.@elapsed g())
        k += 1
    end
    return t
end
bgemm!(Y, A, X) = CUBLAS.gemm_strided_batched!('N', 'N', 1f0, A, X, 0f0, Y)
for (q, n) in ((6, 8), (7, 9), (8, 10), (9, 11), (10, 13))
    k = FM._basis_rows(q, n)
    for len in unique((FM._near_chunk(Val(3), 3k, CuArray), FM._near_chunk(Val(3), k, CuArray)))
        A3 = CUDA.rand(Float32, 3k, 3k, 27); X3 = CUDA.rand(Float32, 3k, len, 27); Y3 = CUDA.zeros(Float32, 3k, len, 27)
        A1 = CUDA.rand(Float32, k, k, 162); X1 = CUDA.rand(Float32, k, len, 162); Y1 = CUDA.zeros(Float32, k, len, 162)
        AL = CUDA.rand(Float32, k, k, 27); XL = CUDA.rand(Float32, k, len, 27); YL = CUDA.zeros(Float32, k, len, 27)
        t3 = best(() -> bgemm!(Y3, A3, X3))
        t1 = best(() -> bgemm!(Y1, A1, X1))
        tL = best(() -> bgemm!(YL, AL, XL))
        # the adds: three input sums and six output adds per slot, each k × len (as broadcasts over views of whole arrays)
        Xs = view(X1, :, :, 1:81); Xa = view(X1, :, :, 82:162)
        ta = best(() -> (Xs .= Xs .+ Xa; Y1v = view(Y1, :, :, 1:81); Y1v .= Y1v .+ view(Y1, :, :, 82:162);
                         Y1w = view(Y1, :, :, 1:81); Y1w .= Y1w .+ view(Y1, :, :, 82:162)))
        f3 = 2.0 * 27 * (3k)^2 * len; f1 = 2.0 * 162 * k^2 * len
        @printf("q %2d n %2d k %3d len %5d | Stokes 27×(3k)² %7.3f ms %5.1f TF/s | six 162×k² %7.3f ms %5.1f TF/s + adds %6.3f | Laplace 27×k² %6.3f ms %5.1f TF/s | six+adds / Stokes %.2f\n",
                q, n, k, len, 1e3t3, f3 / t3 / 1e12, 1e3t1, f1 / t1 / 1e12, 1e3ta, 1e3tL, 2.0 * 27 * k^2 * len / tL / 1e12, (t1 + ta) / t3)
        flush(stdout)
        A3 = X3 = Y3 = A1 = X1 = Y1 = AL = XL = YL = nothing; GC.gc(); CUDA.reclaim()
    end
end
