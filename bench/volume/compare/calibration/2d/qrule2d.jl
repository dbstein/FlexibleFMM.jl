# Order rules q = clamp(round(a + b·log10(1/T)), lo, 16) at a fixed c, the method's calibrated parameter: geomean
# speedup over the current rule (old_order, c = 1), worst and geomean slowdown against each problem's optimum,
# feasible when every (problem, T) is within T. ARGS: method, logs
using Printf, Statistics, FlexibleFMM
using FlexibleFMM: method_for_tolerance
old_order(T) = clamp(2ceil(Int, 2 / 3 * log10(1 / T) - 1e-9), 4, 16)     # the 2D order rule before the calibration
struct Run; prob::String; q::Int; n::Int; t::Float64; es::Float64; ta::Float64; end
const MTH = ARGS[1]
runs = Run[]
for f in ARGS[2:end]
    occursin("_$(MTH).log", f) || continue
    for l in eachline(f)
        m = match(r"^(\w+)\s+q\s+(\d+) p\s+(\d+) tref ([\d.e+-]+) \| leaves\s+\d+ N\s+\d+ \| err/scale ([\d.e+-]+) .*apply ([\d.e+-]+)", l)
        m === nothing || push!(runs, Run(m[1], parse(Int, m[2]), parse(Int, m[3]), parse(Float64, m[4]), parse(Float64, m[5]), parse(Float64, m[6])))
    end
end
probs = sort(unique(r.prob for r in runs))
key(t) = round(Int, -2log10(t))
lookup = Dict((r.prob, r.q, r.n, key(r.t)) => r for r in runs)
const M = MTH == "ki" ? KernelIndependent : SquareKernelIndependent
param(m::KernelIndependent) = m.nequiv
param(m) = m.p
const N0 = Dict((pr, kT) => param(method_for_tolerance(M, pr == "flow2" ? Stokeslet2D() : Laplace2D(), exp10(-kT / 2))) for pr in probs, kT in 4:24)
const KT = 4:24
opt = Dict((pr, kT) => minimum(r.ta for r in runs if r.prob == pr && r.es <= exp10(-kT / 2)) for pr in probs, kT in KT)
function score(qf, ck)
    sp = Float64[]; sl = Float64[]; over = 0; miss = 0; we = 0.0
    for kT in KT, pr in probs
        T = exp10(-kT / 2)
        r = get(lookup, (pr, qf(T), N0[(pr, kT)], max(kT - ck, 1)), nothing)
        r0 = get(lookup, (pr, old_order(T), N0[(pr, kT)], kT), nothing)
        (r === nothing || r0 === nothing) && (miss += 1; continue)
        r.es > T && (over += 1); we = max(we, r.es / T)
        push!(sp, r0.ta / r.ta); push!(sl, r.ta / opt[(pr, kT)])
    end
    return (sp = exp(mean(log.(sp))), worst = maximum(sl), gm = exp(mean(log.(sl))), over, miss, we)
end
pr(name, s) = @printf("  %-34s speedup %5.2f×  slowdown worst %5.2f× geomean %4.2f×  worst err/T %.2f  over %d  missing %d\n", name, s.sp, s.worst, s.gm, s.we, s.over, s.miss)
println("== $MTH ($(join(probs, ", ")))")
for ck in (0, 1)
    c = exp10(ck / 2)
    println("c = $(round(c; digits=2))")
    pr("old_order", score(old_order, ck))
    for q in (10, 12, 14, 16); pr("q = $q", score(T -> q, ck)); end
    best = []
    for a in 0:0.5:14, b in 0:0.25:2, lo in 4:2:12
        qf = T -> clamp(round(Int, a + b * log10(1 / T)), lo, 16)
        s = score(qf, ck)
        s.over == 0 && s.miss == 0 && push!(best, ((a, b, lo), s))
    end
    sort!(best; by=x -> -x[2].sp)
    seen = Set{Vector{Int}}()
    k = 0
    for (p, s) in best
        qs = [clamp(round(Int, p[1] + p[2] * log10(1 / exp10(-kT / 2))), p[3], 16) for kT in KT]
        qs in seen && continue; push!(seen, qs); k += 1
        pr(@sprintf("a %.1f b %.2f lo %d", p...), s); println("      q by T 1e-2…1e-12: ", join(qs, " "))
        k == 5 && break
    end
end
println("candidates, c = 3.16: all T, then T ≤ 1e-7 only")
old(T) = 2ceil(Int, 2 / 3 * log10(1 / T) - 1e-9)
function score2(qf, ck, kts)
    sp = Float64[]; over = 0
    for kT in kts, p in probs
        T = exp10(-kT / 2)
        r = get(lookup, (p, qf(T), N0[(p, kT)], max(kT - ck, 1)), nothing); r0 = get(lookup, (p, old_order(T), N0[(p, kT)], kT), nothing)
        (r === nothing || r0 === nothing) && continue
        r.es > T && (over += 1); push!(sp, r0.ta / r.ta)
    end
    return exp(mean(log.(sp))), over
end
for (name, qf) in (("old_order", old_order), ("old + 4, 8…16", T -> clamp(old(T) + 4, 8, 16)), ("old + 4, 8…14", T -> clamp(old(T) + 4, 8, 14)),
                   ("old + 2, 8…16", T -> clamp(old(T) + 2, 8, 16)), ("old + 4, 8…12", T -> clamp(old(T) + 4, 8, 12)),
                   ("max(old, 10)…16", T -> clamp(old(T), 10, 16)), ("max(old, 12)…16", T -> clamp(old(T), 12, 16)), ("12…14", T -> clamp(old(T) + 4, 12, 14)))
    a = score2(qf, 1, KT); b = score2(qf, 1, 14:24); c0 = score2(qf, 1, 4:13)
    @printf("  %-20s all %.2f× (over %d)   T ≥ 3e-7: %.2f×   T ≤ 1e-7: %.2f×   q: %s\n", name, a..., c0[1], b[1], join([qf(exp10(-k / 2)) for k in KT], " "))
end
