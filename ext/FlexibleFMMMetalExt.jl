module FlexibleFMMMetalExt

using FlexibleFMM, Metal

# The box code's batched products as one MPS batched GEMM (`MPSMatrixMultiplication` on
# 3-D arrays). It is as fast as one GEMM over the stacked slices at the near field's
# shapes, and it keeps each inner sum to a slice: Metal sums the inner dimension in
# Float32 one term after the other (`src/volume/device_boxcode.jl`).
function FlexibleFMM._batched_mul!(Y::MtlArray{T,3}, A::MtlArray{T,3}, X::MtlArray{T,3}) where {T}
    Metal.MPS.matmul!(Y, A, X)
    return Y
end

end
