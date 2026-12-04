# Metal's Float32 GEMM against the CPU's as the inner dimension K grows: the error of C = A·B relative to
# |A|·|B|, on positive and on signed random data, and the same product as b sums of K/b terms (b GEMMs added
# with β = 1). The near field's stacked GEMM had K = 3^D·q^D (docs/boxcode.md, the device's near field).
#     julia --project=bench/gpu bench/gpu/metal_gemm_sums.jl
using Metal, LinearAlgebra, Random, Printf
rng = MersenneTwister(1)
m, n = 512, 1024
err(C, A, B) = maximum(abs.(Float64.(C) - Float64.(A) * Float64.(B)) ./ (abs.(Float64.(A)) * abs.(Float64.(B))))
for K in (2304, 5832, 13824, 46656), signed in (false, true)
    A = signed ? randn(rng, Float32, m, K) : rand(rng, Float32, m, K)
    B = signed ? randn(rng, Float32, K, n) : rand(rng, Float32, K, n)
    Cc = A * B
    dA, dB = MtlArray(A), MtlArray(B); dC = MtlArray(zeros(Float32, m, n))
    mul!(dC, dA, dB); Cm = Array(dC)
    blk = String[]
    for b in (3, 9, 27)
        K % b == 0 || continue
        kb = K ÷ b
        fill!(dC, 0)
        for j in 1:b
            mul!(dC, MtlArray(A[:, (j-1)*kb+1:j*kb]), MtlArray(B[(j-1)*kb+1:j*kb, :]), 1f0, 1f0)
        end
        push!(blk, @sprintf("%d blocks %.1e", b, err(Array(dC), A, B)))
    end
    @printf("K %6d %-8s CPU %.1e  Metal %.1e  | %s\n", K, signed ? "signed" : "positive", err(Cc, A, B), err(Cm, A, B), join(blk, "  "))
end
