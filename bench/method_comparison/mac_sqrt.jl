# The 3D Laplace interaction τ_s/|t − s| on KernelAbstractions' CPU backend (on POCL, Base's `fma` and `sqrt` are
# OpenCL builtins; `Base.sqrt_llvm` and `muladd` are LLVM intrinsics), a work-item per target over M sources, best
# of 5, against the same formula in a plain threaded loop (Julia's `fma`, `sqrt`). r² by `fma` (as FlexibleFMM's
# `_sqnorm`), `muladd` or plain arithmetic; 1/r by `1/sqrt_llvm` (as `_rinv`), `1/sqrt` (Base, the builtin on POCL),
# OpenCL's `rsqrt` (POCL only; the loop takes 1/sqrt) or `@fastmath 1/sqrt`. Agreement: the largest difference from
# the loop's output, relative to its largest value.
# julia --project=$KA10 -t 12 bench/method_comparison/mac_sqrt.jl (log: logs/mac_math_m3max.log)
using KernelAbstractions, Printf
const KA = KernelAbstractions
const SPIRV = Base.loaded_modules[Base.PkgId(Base.UUID("71d1d633-e7e8-4a92-83a1-de8814b09ba8"), "SPIRVIntrinsics")]
@inline sq_fma(dx, dy, dz) = fma(dz, dz, fma(dy, dy, dx * dx))
@inline sq_muladd(dx, dy, dz) = muladd(dz, dz, muladd(dy, dy, dx * dx))
@inline sq_plain(dx, dy, dz) = dx * dx + dy * dy + dz * dz
@inline ri_llvm(r2) = 1 / Base.sqrt_llvm(r2)
@inline ri_base(r2) = 1 / sqrt(r2)
@inline ri_rsqrt(r2) = SPIRV.rsqrt(r2)
@inline ri_fast(r2) = @fastmath 1 / sqrt(r2)
@kernel function near3d!(out, @Const(tx), @Const(ty), @Const(tz), @Const(sx), @Const(sy), @Const(sz), @Const(τ), sq, ri, M::Int)
    q = @index(Global, Linear)
    @inbounds begin
        x, y, z = tx[q], ty[q], tz[q]
        acc = 0.0
        for j in 1:M
            acc += ri(sq(x - sx[j], y - sy[j], z - sz[j])) * τ[j]
        end
        out[q] = acc
    end
end
function host_near3d!(out, tx, ty, tz, sx, sy, sz, τ, sq, ri, M)
    Threads.@threads for q in eachindex(out)
        @inbounds begin
            x, y, z = tx[q], ty[q], tz[q]; acc = 0.0
            for j in 1:M
                acc += ri(sq(x - sx[j], y - sy[j], z - sz[j])) * τ[j]
            end
            out[q] = acc
        end
    end
end
N, M = 1 << 18, 1024
tx, ty, tz, sx, sy, sz = rand(N), rand(N), rand(N), 2 .+ rand(M), rand(M), rand(M); τ = randn(M)   # sources apart: r ≥ 1
be = KA.CPU()
best(f) = (f(); minimum(_ -> @elapsed((f(); KA.synchronize(be))), 1:5))
n = N * M / 1e9
println(Threads.nthreads(), " threads, KernelAbstractions ", pkgversion(KA), ", backend ", be)
out, ref = zeros(N), zeros(N)
for (sqn, sq) in (("fma", sq_fma), ("muladd", sq_muladd), ("plain", sq_plain)),
    (rin, ri, rih) in (("1/sqrt_llvm", ri_llvm, ri_llvm), ("1/sqrt", ri_base, ri_base), ("rsqrt", ri_rsqrt, ri_base), ("fastmath", ri_fast, ri_fast))
    rin == "rsqrt" && !isdefined(KA, :POCL) && continue
    t = best(() -> near3d!(be, 256)(out, tx, ty, tz, sx, sy, sz, τ, sq, ri, M; ndrange=N))
    th = best(() -> host_near3d!(ref, tx, ty, tz, sx, sy, sz, τ, sq, rih, M))
    @printf("r² %-7s 1/r %-12s KA %6.1f ms (%5.2f G/s) | loop %6.1f ms (%5.2f G/s) | KA/loop %4.2f | agree %.0e\n",
            sqn, rin, 1e3t, n / t, 1e3th, n / th, t / th, maximum(abs, out .- ref) / maximum(abs, ref))
end
