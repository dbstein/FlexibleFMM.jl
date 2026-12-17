# The compilation a new threaded loop costs: the first call of each of 23 loops that differ only in their closure (as
# `@_threads` sites, or one site in another type combination of the code around it, do), after one loop that sets up
# the schedule, against a second call of each. Run in a fresh process, once per schedule to compare
# (`FLEXIBLEFMM_THREADS=measure` for `Threads.@threads`):
#   julia --project=. -t auto bench/method_comparison/threads_compile.jl
#   FLEXIBLEFMM_THREADS=measure julia --project=. -t auto bench/method_comparison/threads_compile.jl
include(joinpath(@__DIR__, "..", "common.jl"))
using FlexibleFMM: @_threads
println(config_line())
const N = 24
for k in 1:N
    @eval function loop_k(::Val{$k}, x::Vector{T}) where {T}
        @_threads for i in eachindex(x)
            @inbounds x[i] = x[i] * $k + one(T)
        end
        return x
    end
end
x = rand(1000)
loop_k(Val(1), x)
t = [@elapsed(loop_k(Val(k), x)) for k in 2:N]
t2 = [@elapsed(loop_k(Val(k), x)) for k in 2:N]
xf = rand(Float32, 1000)
t3 = [@elapsed(loop_k(Val(k), xf)) for k in 2:N]
med(v) = sort(v)[(length(v) + 1) ÷ 2]
println("schedule ", FlexibleFMM._thread_schedule(), ": a new loop's first call ", round(1e3 * med(t); digits=1),
        " ms (median of ", length(t), "; in Float32, another type combination, ", round(1e3 * med(t3); digits=1),
        " ms), its second ", round(1e6 * med(t2); digits=1), " µs")
