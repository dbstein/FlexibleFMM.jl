# The host particle FMM's near field on one thread: source-target pairs per second of
# the 3D Laplace potential and the Stokeslet velocity, the package's loop (four targets
# of a leaf at a time, `_direct_range4`, and one at a time, `_direct_range`) against the
# same loop with 1/r from a Float32 estimate and two Newton steps in Float64 (x86's
# Float64 square root and division are a few cycles per element on AVX-512; the
# estimate's are a fraction of one). 800 sources and 800 targets in a unit cube,
# best of 5 passes of ≥ 0.2 s. Prints the instructions the four-target loop compiles
# to and the largest relative deviation from the precise kernel.
#
#   julia --project=. -t 1 bench/method_comparison/near_kernel.jl
using FlexibleFMM, StaticArrays, Random, Printf, InteractiveUtils
using FlexibleFMM: _direct_range4, _direct_range, Potential, fastmath, Laplace3D, Stokeslet3D

const n = 800
Random.seed!(1)
const xs = [rand(SVector{3,Float64}) for _ in 1:n]
const ts = [rand(SVector{3,Float64}) .+ 0.5 for _ in 1:n]          # a neighbouring leaf
const q = rand(n) .- 0.5
const f = [rand(SVector{3,Float64}) .- 0.5 for _ in 1:n]

# 1/sqrt(r2): the Float32 estimate (under @fastmath, LLVM's reciprocal-root estimate
# where it has one) refined by two Newton steps, ≈ 2e-16 relative from 14 bits
@inline function rinv_nr(r2::Float64)
    y = Float64(@fastmath 1.0f0 / sqrt(Float32(r2)))
    h = 0.5 * r2
    y = y * muladd(-h * y, y, 1.5)
    return y * muladd(-h * y, y, 1.5)
end

@inline function lap4(xs, q, x::NTuple{4,SVector{3,Float64}}, rinv::F) where {F}
    a1 = a2 = a3 = a4 = 0.0
    x1, x2, x3, x4 = x
    @inbounds @simd for j in eachindex(xs)
        y = xs[j]; c = q[j]
        a1 = @fastmath a1 + c * rinv(sum(abs2, x1 - y))
        a2 = @fastmath a2 + c * rinv(sum(abs2, x2 - y))
        a3 = @fastmath a3 + c * rinv(sum(abs2, x3 - y))
        a4 = @fastmath a4 + c * rinv(sum(abs2, x4 - y))
    end
    return (a1, a2, a3, a4) ./ (4π)
end
# the same with the sources' coordinates in three arrays (structure of arrays)
const X1, X2, X3 = getindex.(xs, 1), getindex.(xs, 2), getindex.(xs, 3)
@inline function lap4soa(q, x::NTuple{4,SVector{3,Float64}}, rinv::F) where {F}
    a1 = a2 = a3 = a4 = 0.0
    x1, x2, x3, x4 = x
    @inbounds @simd for j in eachindex(X1)
        y = SVector(X1[j], X2[j], X3[j]); c = q[j]
        a1 = @fastmath a1 + c * rinv(sum(abs2, x1 - y))
        a2 = @fastmath a2 + c * rinv(sum(abs2, x2 - y))
        a3 = @fastmath a3 + c * rinv(sum(abs2, x3 - y))
        a4 = @fastmath a4 + c * rinv(sum(abs2, x4 - y))
    end
    return (a1, a2, a3, a4) ./ (4π)
end
@inline function stk(y, t, g, rinv::F) where {F}
    d = t - y
    ir = rinv(sum(abs2, d))
    return (ir * g + (ir * ir * ir * (d' * g)) * d) / (8π)
end
@inline function stk4(xs, f, x::NTuple{4,SVector{3,Float64}}, rinv::F) where {F}
    z = zero(SVector{3,Float64})
    a1 = a2 = a3 = a4 = z
    x1, x2, x3, x4 = x
    @inbounds @simd for j in eachindex(xs)
        y = xs[j]; g = f[j]
        a1 = @fastmath a1 + stk(y, x1, g, rinv)
        a2 = @fastmath a2 + stk(y, x2, g, rinv)
        a3 = @fastmath a3 + stk(y, x3, g, rinv)
        a4 = @fastmath a4 + stk(y, x4, g, rinv)
    end
    return (a1, a2, a3, a4)
end

function pass4(g, out)
    @inbounds for i in 1:4:n
        r = g((ts[i], ts[i+1], ts[i+2], ts[i+3]))
        out[i], out[i+1], out[i+2], out[i+3] = r
    end
    return out
end
function pass1(g, out)
    @inbounds for i in 1:n
        out[i] = g(ts[i])
    end
    return out
end
function rate(pass, g, out)
    pass(g, out)
    best = Inf
    for _ in 1:5
        k = 0; t0 = time_ns()
        while true
            pass(g, out); k += 1
            (time_ns() - t0) > 2e8 && break
        end
        best = min(best, (time_ns() - t0) / 1e9 / k)
    end
    return n * n / best
end

KL, KLf = Laplace3D(), fastmath(Laplace3D())
KS, KSf = Stokeslet3D(), fastmath(Stokeslet3D())
r1 = 1:n
P = Potential()
precise_inv(r2) = 1 / sqrt(r2)
fast_inv(r2) = @fastmath 1 / sqrt(r2)

println(Sys.CPU_NAME, ", Julia ", VERSION, ", threads ", Threads.nthreads())
uL = pass4(x -> _direct_range4(KL, xs, q, x, r1, (0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0), P), zeros(n))
uS = pass4(x -> _direct_range4(KS, xs, f, x, r1, (0, 0, 0, 0), ntuple(_ -> zero(SVector{3,Float64}), 4), P),
           zeros(SVector{3,Float64}, n))
dev(u, v) = maximum(norm.(u .- v)) / maximum(norm.(v))
using LinearAlgebra: norm
for (name, pass, g, out, ref) in (
        ("Laplace, package, 4 targets, precise", pass4, x -> _direct_range4(KL, xs, q, x, r1, (0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0), P), zeros(n), uL),
        ("Laplace, package, 4 targets, fast", pass4, x -> _direct_range4(KLf, xs, q, x, r1, (0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0), P), zeros(n), uL),
        ("Laplace, package, 1 target, fast", pass1, x -> _direct_range(KLf, xs, q, x, r1, 0, 0.0, P), zeros(n), uL),
        ("Laplace, loop, 4 targets, fast 1/sqrt", pass4, x -> lap4(xs, q, x, fast_inv), zeros(n), uL),
        ("Laplace, loop, 4 targets, f32 + 2 Newton", pass4, x -> lap4(xs, q, x, rinv_nr), zeros(n), uL),
        ("Laplace, SoA loop, 4 targets, fast 1/sqrt", pass4, x -> lap4soa(q, x, fast_inv), zeros(n), uL),
        ("Laplace, SoA loop, 4 targets, f32 + 2 Newton", pass4, x -> lap4soa(q, x, rinv_nr), zeros(n), uL),
        ("Stokes, package, 4 targets, precise", pass4, x -> _direct_range4(KS, xs, f, x, r1, (0, 0, 0, 0), ntuple(_ -> zero(SVector{3,Float64}), 4), P), zeros(SVector{3,Float64}, n), uS),
        ("Stokes, package, 1 target, fast", pass1, x -> _direct_range(KSf, xs, f, x, r1, 0, zero(SVector{3,Float64}), P), zeros(SVector{3,Float64}, n), uS),
        ("Stokes, loop, 4 targets, fast 1/sqrt", pass4, x -> stk4(xs, f, x, fast_inv), zeros(SVector{3,Float64}, n), uS),
        ("Stokes, loop, 4 targets, f32 + 2 Newton", pass4, x -> stk4(xs, f, x, rinv_nr), zeros(SVector{3,Float64}, n), uS))
    ρ = rate(pass, g, out)
    @printf("%-44s %6.0f M pairs/s   deviation %.1e\n", name, ρ / 1e6, dev(out, ref))
end

# the instructions of the four-target loops
asm(fn, args) = sprint(io -> code_native(io, fn, typeof.(args); debuginfo=:none, syntax=:intel))
count_ins(s, pats) = join(("$p $(count(l -> occursin(Regex("\\b" * p * "\\b"), l), split(s, '\n')))" for p in pats), ", ")
pats = Sys.ARCH === :x86_64 ? ["vsqrtpd", "vdivpd", "vsqrtsd", "vdivsd", "vrsqrt14ps", "vrsqrtps", "vsqrtps", "vdivps", "vcvtpd2ps", "vgatherdpd", "vgatherqpd", "vpermt2pd"] :
       ["fsqrt", "fdiv", "frsqrte", "fcvtn", "ld3"]
x4 = (ts[1], ts[2], ts[3], ts[4])
println("package Laplace fast:  ", count_ins(asm(_direct_range4, (KLf, xs, q, x4, r1, (0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0), P)), pats))
println("loop Laplace f32+2NR:  ", count_ins(asm(lap4, (xs, q, x4, rinv_nr)), pats))
println("SoA Laplace f32+2NR:   ", count_ins(asm(lap4soa, (q, x4, rinv_nr)), pats))
println("loop Stokes f32+2NR:   ", count_ins(asm(stk4, (xs, f, x4, rinv_nr)), pats))

# the package's own loops with the fast policy's Float64 1/r replaced by `rinv_nr`
@eval FlexibleFMM @inline _rinv(::FastMath, r2::Float64) = Main.rinv_nr(r2)
for (name, pass, g, out, ref) in (
        ("Laplace, package, 4 targets, fast → f32 + 2 Newton", pass4, x -> _direct_range4(KLf, xs, q, x, r1, (0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0), P), zeros(n), uL),
        ("Laplace, package, 1 target, fast → f32 + 2 Newton", pass1, x -> _direct_range(KLf, xs, q, x, r1, 0, 0.0, P), zeros(n), uL),
        ("Stokes, package, 1 target, fast → f32 + 2 Newton", pass1, x -> _direct_range(KSf, xs, f, x, r1, 0, zero(SVector{3,Float64}), P), zeros(SVector{3,Float64}, n), uS))
    ρ = rate(pass, g, out)
    @printf("%-52s %6.0f M pairs/s   deviation %.1e\n", name, ρ / 1e6, dev(out, ref))
end
