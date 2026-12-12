# The 2D near field's logarithm on KernelAbstractions' CPU backend: a work-item per target, M "sources" each,
# best of 5, against a plain threaded loop. Variants: Base `log` (on POCL the OpenCL builtin, SPIRVIntrinsics'
# device override), Julia's own `log` called as `Base.Math._log` (the override does not catch it, so POCL compiles
# the Julia code), `1/sqrt` (the 3D kernel's), and the 2D interaction `c·log(r²)·τ` both ways.
# julia --project=$KA10 -t 12 bench/method_comparison/mac_log.jl (or --project=. for KernelAbstractions 0.9);
# log: logs/mac_log_m3max.log
using KernelAbstractions, Printf
const KA = KernelAbstractions
jlog(x::Float64) = Base.Math._log(x, Val(:ℯ), :log)
@inline f_log(x) = log(x)
@inline f_jlog(x) = jlog(x)
@inline f_rsqrt(x) = inv(sqrt(x))
@kernel function sums!(out, @Const(xs), @Const(ys), @Const(τ), f, M::Int)
    q = @index(Global, Linear)
    @inbounds begin
        x = xs[q]
        acc = 0.0
        for j in 1:M
            acc += f(x + ys[j])
        end
        out[q] = acc
    end
end
# the 2D Laplace interaction: c·log(|t − s|²)·τ_s, the points as two arrays
@kernel function near2d!(out, @Const(tx), @Const(ty), @Const(sx), @Const(sy), @Const(τ), lg, M::Int)
    q = @index(Global, Linear)
    @inbounds begin
        x, y = tx[q], ty[q]
        acc = 0.0
        for j in 1:M
            dx, dy = x - sx[j], y - sy[j]
            acc += -0.07957747154594767 * lg(dx * dx + dy * dy + 1e-30) * τ[j]
        end
        out[q] = acc
    end
end
function host_sums!(out, xs, ys, f, M)
    Threads.@threads for q in eachindex(out)
        @inbounds begin
            x = xs[q]; acc = 0.0
            for j in 1:M
                acc += f(x + ys[j])
            end
            out[q] = acc
        end
    end
end
N, M = 1 << 18, 1024
xs, ys = 1 .+ rand(N), rand(M)
τ = randn(M); tx, ty, sx, sy = rand(N), rand(N), rand(M), rand(M)
out = zeros(N)
be = KA.CPU()
best(f) = (f(); minimum(_ -> @elapsed((f(); KA.synchronize(be))), 1:5))
n = N * M / 1e9
println(Threads.nthreads(), " threads, KernelAbstractions ", pkgversion(KA), ", backend ", be)
for (name, f) in (("Base log", f_log), ("Julia log (_log)", f_jlog), ("1/sqrt", f_rsqrt))
    t = best(() -> sums!(be, 256)(out, xs, ys, τ, f, M; ndrange=N))
    r = copy(out)
    th = best(() -> host_sums!(out, xs, ys, f, M))
    @printf("%-18s KA %7.1f ms (%5.2f G/s) | threaded loop %7.1f ms (%5.2f G/s) | KA/loop %4.2f | agree %.0e\n",
            name, 1e3t, n / t, 1e3th, n / th, t / th, maximum(abs, r .- out) / maximum(abs, out))
end
for (name, lg) in (("2D, Base log", f_log), ("2D, Julia log", f_jlog))
    t = best(() -> near2d!(be, 256)(out, tx, ty, sx, sy, τ, lg, M; ndrange=N))
    @printf("%-18s KA %7.1f ms (%5.2f G interactions/s)\n", name, 1e3t, n / t)
end
