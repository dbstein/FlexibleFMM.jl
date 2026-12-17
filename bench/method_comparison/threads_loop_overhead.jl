# The cost of a compiled `@_threads` loop called again: loops of 12 and of 1000 trivial iterations, and 600 loops of
# 100 nested in a threaded loop (where they run serially); the median of 2000 calls, and the bytes a call allocates.
#   julia --project=. -t auto bench/method_comparison/threads_loop_overhead.jl
include(joinpath(@__DIR__, "..", "common.jl"))
using FlexibleFMM: @_threads
using Printf
println(config_line())
function plain!(x)
    @_threads for i in eachindex(x)
        @inbounds x[i] += 1.0
    end
    return x
end
function nested!(y, xs)
    @_threads for j in eachindex(xs)
        plain!(xs[j])
        @inbounds y[j] = xs[j][1]
    end
    return y
end
function med_us(f, k)
    f(); f()
    t = Vector{Float64}(undef, k)
    for i in 1:k
        t0 = time_ns(); f(); t[i] = (time_ns() - t0) / 1e3
    end
    sort!(t)
    return t[(k + 1) ÷ 2], t[max(1, k ÷ 10)]
end
x12, x1k = zeros(12), zeros(1000)
xs = [zeros(100) for _ in 1:600]; y = zeros(600)
println("schedule ", FlexibleFMM._thread_schedule())
for (name, f) in (("12 iterations", () -> plain!(x12)), ("1000 iterations", () -> plain!(x1k)),
                  ("600 nested loops of 100", () -> nested!(y, xs)))
    m, lo = med_us(f, 2000)
    a = (f(); @allocated f())
    @printf("%-24s median %8.2f µs (10th percentile %8.2f), %6d bytes a call\n", name, m, lo, a)
end
