module FlexibleFMMCUDAExt

using FlexibleFMM, CUDA, LinearAlgebra
using CUDA: CUBLAS, CUDABackend, CuContext, StridedCuArray, StridedCuMatrix

const _BlasFloat = Union{Float32,Float64,ComplexF32,ComplexF64}

# One and zero on the device, per context and type, for cuBLAS's α and β. CUDA.jl's
# cuBLAS takes them by device pointer, and `mul!` allocates and uploads both for every
# product: two pool allocations and two pageable copies a GEMM, which in an application
# of 1.2·10⁷ values on an RTX A6000 (1332 GEMMs) were 15 of its 50 ms of host calls and
# 1.3 ms of the device's time.
const _UNITS = Dict{Tuple{CuContext,DataType},Any}()
const _UNITS_LOCK = ReentrantLock()
function _units(::Type{T}) where {T}
    key = (CUDA.context(), T)
    u = @lock _UNITS_LOCK get!(() -> (CuRef{T}(one(T)), CuRef{T}(zero(T))), _UNITS, key)
    return u::NTuple{2,CUDA.CUDACore.CuRefValue{T}}
end

function FlexibleFMM._gemm!(C::StridedCuMatrix{T}, A::StridedCuMatrix{T}, B::StridedCuMatrix{T}) where {T<:_BlasFloat}
    (isempty(C) || size(A, 2) == 0) && return mul!(C, A, B)
    α, β = _units(T)
    CUBLAS.gemm!('N', 'N', α, A, B, β, C)
    return C
end
function FlexibleFMM._gemm_add!(C::StridedCuMatrix{T}, A::StridedCuMatrix{T}, B::StridedCuMatrix{T}) where {T<:_BlasFloat}
    (isempty(C) || size(A, 2) == 0) && return C
    α, _ = _units(T)
    CUBLAS.gemm!('N', 'N', α, A, B, α, C)
    return C
end

# The batched products as one strided-batched GEMM, in place of a GEMM per slice: 3.3
# times faster at the near field's shapes (27 slices of 335 × 334 by 334 × 512, 18 against
# 5.5 TFLOP/s on an RTX A6000), and one launch.
function FlexibleFMM._batched_mul!(Y::CuArray{T,3}, A::CuArray{T,3}, X::CuArray{T,3}) where {T<:_BlasFloat}
    (isempty(Y) || size(A, 2) == 0) && return invoke(FlexibleFMM._batched_mul!, Tuple{AbstractArray{<:Any,3},AbstractArray{<:Any,3},AbstractArray{<:Any,3}}, Y, A, X)
    α, β = _units(T)
    CUBLAS.gemm_strided_batched!('N', 'N', α, A, X, β, Y)
    return Y
end

# The relaxed kernels' 1/√r² in Float32 as the device's one reciprocal-root instruction (`rsqrt.approx.ftz.f32`,
# MUFU.RSQ, relative error below 2⁻²²): `@fastmath 1/sqrt(r²)` compiles to a root and a reciprocal there, two
# instructions of the special-function unit that bounds the near field. Flushed to zero: without, a guard
# rescales subnormal r² (three more instructions an interaction); r² below 1.2e-38 is then 0, and 1/√r² infinite
# as at r = 0. Device code only; Float64 keeps its root and division (the approximate double root is
# single-precision accurate).
CUDA.@device_override @inline FlexibleFMM._rinv(::FlexibleFMM.FastMath, r2::Float32) =
    ccall("llvm.nvvm.rsqrt.approx.ftz.f", llvmcall, Cfloat, (Cfloat,), r2)

# cuBLAS does not read C at β = 0, so the buffers a GEMM writes need no zeroing
FlexibleFMM._gemm_reads_output(::CuArray) = false

# The near field's chunks of about 1.6·10⁷ gathered values (64 MB in Float32), four times the default: its pairs
# with refined colleagues are then GEMMs of a few waves of tiles, not one. On an RTX A6000, 8% off an application of
# 1.2·10⁷ values (2048 leaves a chunk against 512) and 3% off one of 3·10⁶ (8192 against 2048).
FlexibleFMM._near_values(::Type{<:CuArray}) = 1 << 24

# The near field's slots in one GEMM (`_near_concatenated`), not a strided-batched one with the scatter summing the
# slots, in Float64. On an RTX A6000 in Float32, the planned cases' applications: "paper 1e-3" 0.410 → 0.348 ms, "two
# 1e-5" 2.12 → 1.95, "many 1e-5" 22.1 → 21.8, "flow 1e-5" 19.1 both (`bench/method_comparison/cuda_near_cat.jl`,
# `logs/cuda_near_cat_a6000.log`), but the near field's rounding 10 to 15 times larger on the planner's problems in
# the tensor basis (1.0e-5 of max|u| at order 8, against 7e-7 per slot: the stack's sum is 27 times longer); that
# check had taken random densities, whose potentials cancel little. So Float32 keeps the slots.
FlexibleFMM._near_concatenated(::CUDABackend, ::Type{Float64}) = true

# The particle plans' translations in GEMMs of up to 16384 pairs, four times the default: at 4096 a GEMM of the cube
# method at p = 8 (296 × 296 by 296 × 4096) is about one tile per SM of an RTX PRO 6000 Blackwell (188 SMs) and runs
# at 25 TFLOP/s. The matvec of 10⁶ points (ppl 800) takes 14 to 17% less there (uniform 13.4 → 11.5 ms, clustered
# 26.7 → 22.2), 0 to 4% less on an RTX A6000.
FlexibleFMM._m2l_chunk(::Type{<:CuArray}) = 16384
# the column moves one entry a work-item, and the scatters that run a workgroup per column split its rows over
# several (`_tile_per`, `_split_rows`, device_passes.jl: measured on an RTX A6000 and an RTX PRO 6000 Blackwell)
FlexibleFMM._tile_per(::CUDABackend) = 1
# the device's memory, for the budget of the compressed translations' group operators (an eighth)
FlexibleFMM._device_memory(::CUDABackend) = Int(CUDA.totalmem(CUDA.device()))
FlexibleFMM._split_rows(::CUDABackend) = true

# An application is the same launches on the same arrays every time, so it is captured
# in a graph and the graph launched: one launch for the few hundred to few thousand of the
# stages, which bound the application of a tree of a few 10⁵ values by the host's time to
# make them. The arrays of a call (their type, address, size and strides) are the key; any
# but strided device arrays always run directly. Arrays first seen run directly (so arrays
# used once cost no capture); the second time they are captured, and the graph launched
# from then on. A graph keeps the memory it uses alive, so a box code keeps at most
# `_MAX_GRAPHS`, the least recently used dropped. Should a capture fail, the box code runs
# its stages directly from then on.
const _MAX_GRAPHS = 4
const _MAX_SEEN = 16
function FlexibleFMM._run_application!(stages, ::CUDABackend, runs::Dict{Any,Any}, args::Tuple)
    (get(runs, :direct, false) || !all(a -> a isa StridedCuArray, args)) && return (stages(); nothing)
    key = map(a -> (typeof(a), pointer(a), size(a), strides(a)), args)
    graphs = get!(() -> Pair{Any,CUDA.CuGraphExec}[], runs, :graphs)::Vector{Pair{Any,CUDA.CuGraphExec}}
    i = findfirst(p -> p.first == key, graphs)
    if i !== nothing
        p = graphs[i]
        i == length(graphs) || (deleteat!(graphs, i); push!(graphs, p))      # the most recent last
        CUDA.launch(p.second)
        return nothing
    end
    seen = get!(() -> Any[], runs, :seen)::Vector{Any}
    if !(key in seen)
        push!(seen, key)
        length(seen) > _MAX_SEEN && popfirst!(seen)
        stages()
        return nothing
    end
    graph = CUDA.capture(stages; throw_error=false)
    if graph === nothing
        runs[:direct] = true
        stages()
        return nothing
    end
    exec = CUDA.instantiate(graph)
    push!(graphs, key => exec)
    length(graphs) > _MAX_GRAPHS && popfirst!(graphs)
    filter!(!=(key), seen)
    CUDA.launch(exec)
    return nothing
end

end
