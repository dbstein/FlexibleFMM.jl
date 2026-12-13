module FlexibleFMMMetalExt

using FlexibleFMM, Metal

# The box code's batched products as one MPS batched GEMM (`MPSMatrixMultiplication` on
# 3-D arrays). It is as fast as one GEMM over the stacked slices at the near field's
# shapes, and it keeps each inner sum to a slice: Metal sums the inner dimension in
# Float32 one term after the other (`src/volume/device_boxcode.jl`). Up to Metal 1.12 in an
# autorelease pool, as Metal's own `mul!` there: `MPS.matmul!` leaves an autoreleased command
# buffer that holds the operands' buffers, and without a pool to drain it they outlive their
# arrays. Metal 1.13 (ObjectiveC 7) owns what each call returns and has no `@autoreleasepool`.
@static if isdefined(Metal, Symbol("@autoreleasepool"))
    Metal.@autoreleasepool function FlexibleFMM._batched_mul!(Y::MtlArray{T,3}, A::MtlArray{T,3}, X::MtlArray{T,3}) where {T}
        Metal.MPS.matmul!(Y, A, X)
        return Y
    end
else
    function FlexibleFMM._batched_mul!(Y::MtlArray{T,3}, A::MtlArray{T,3}, X::MtlArray{T,3}) where {T}
        Metal.MPS.matmul!(Y, A, X)
        return Y
    end
end

end
