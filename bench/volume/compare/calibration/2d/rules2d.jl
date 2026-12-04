# The 2D sweep's logs (<problem>_<ki|sq>.log), per method: (1) per T and c, the best order with t_ref = c·T and the
# calibrated parameter, feasible on every problem (error ≤ T·scale), its worst and geometric-mean slowdown against
# each problem's fastest run within T, its worst error/T, and the problems over T at some order; (2) rules with
# old_order and a constant c: speedup over the current rule (c = 1), worst error/T, cases over T; (3) the
# parameter one step either side of the calibrated one, at the rule's order and c. ARGS: method, c for (3), logs
using Printf, Statistics, FlexibleFMM
using FlexibleFMM: method_for_tolerance
old_order(T) = clamp(2ceil(Int, 2 / 3 * log10(1 / T) - 1e-9), 4, 16)     # the 2D order rule before the calibration
struct Run; prob::String; q::Int; n::Int; t::Float64; es::Float64; ta::Float64; end
const MTH = ARGS[1]
const C3 = parse(Float64, ARGS[2])
runs = Run[]
for f in ARGS[3:end]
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
const STEP = MTH == "ki" ? 4 : 2
param(m::KernelIndependent) = m.nequiv
param(m) = m.p
n0(pr, T) = param(method_for_tolerance(M, pr == "flow2" ? Stokeslet2D() : Laplace2D(), T))
KT = 4:24
opt = Dict((pr, kT) => (c = [r.ta for r in runs if r.prob == pr && r.es <= exp10(-kT / 2)]; isempty(c) ? NaN : minimum(c)) for pr in probs, kT in KT)
println("== $MTH: problems ", join(probs, ", "))
println("(1) best order per (T, c): order, worst and geomean slowdown against the optima, worst err/T; !xx: over T at some order")
@printf("%-8s", "T \\ c"); for ck in 0:6; @printf(" %-26s", @sprintf("c = %.3g", exp10(ck / 2))); end; println()
for kT in KT
    T = exp10(-kT / 2)
    @printf("%-8.1e", T)
    for ck in 0:6
        kT - ck <= 0 && (@printf(" %-26s", "(t_ref ≥ 1)"); continue)
        best = nothing; bad = Set{String}()
        for q in 4:16
            rs = [get(lookup, (pr, q, n0(pr, T), kT - ck), nothing) for pr in probs]
            any(isnothing, rs) && continue
            for r in rs; r.es > T && push!(bad, r.prob); end
            all(r -> r.es <= T, rs) || continue
            sl = [r.ta / opt[(r.prob, kT)] for r in rs]
            (best === nothing || maximum(sl) < best[2]) && (best = (q, maximum(sl), exp(mean(log.(sl))), maximum(r.es for r in rs) / T))
        end
        s = best === nothing ? "-" : @sprintf("q%-2d %5.1f× %4.1f× %4.2f", best...)
        isempty(bad) || (s *= " !" * join(sort([b[1:end-1] for b in bad]), ","))
        @printf(" %-26s", s)
    end
    println()
end
println("\n(2) old_order and a constant c: geomean speedup over c = 1, worst err/T, cases over T (which), missing")
function score(ck; qf=old_order)
    sp = Float64[]; we = 0.0; over = String[]; miss = 0
    for kT in KT, pr in probs
        T = exp10(-kT / 2)
        r = get(lookup, (pr, qf(T), n0(pr, T), max(kT - ck, 1)), nothing)
        r0 = get(lookup, (pr, qf(T), n0(pr, T), kT), nothing)
        (r === nothing || r0 === nothing) && (miss += 1; continue)
        r.es > T && push!(over, @sprintf("%s@%.0e", pr, T))
        we = max(we, r.es / T)
        push!(sp, r0.ta / r.ta)
    end
    return exp(mean(log.(sp))), we, over, miss
end
for ck in 0:6
    s = score(ck)
    @printf("  c %7.1f: speedup %5.2f×, worst err/T %5.2f, over %d %s, missing %d\n", exp10(ck / 2), s[1], s[2], length(s[3]), join(s[3][1:min(6, end)], " "), s[4])
end
println("\n(3) the parameter one step down / up, at old_order and c = $C3: time ratio to the calibrated one (geomean), err/T")
ckC = round(Int, 2log10(C3))
for kT in KT
    T = exp10(-kT / 2)
    line = String[]
    for dn in (-STEP, STEP)
        rat = Float64[]; we = 0.0; over = 0
        for pr in probs
            r0 = get(lookup, (pr, old_order(T), n0(pr, T), max(kT - ckC, 1)), nothing)
            r = get(lookup, (pr, old_order(T), n0(pr, T) + dn, max(kT - ckC, 1)), nothing)
            (r === nothing || r0 === nothing) && continue
            push!(rat, r.ta / r0.ta); we = max(we, r.es / T); r.es > T && (over += 1)
        end
        push!(line, isempty(rat) ? "-" : @sprintf("%+d: %.2f×, err/T %.2f%s", dn, exp(mean(log.(rat))), we, over > 0 ? " ($over over T)" : ""))
    end
    @printf("  T %.1e  n0 %s   %s\n", T, join([string(n0(pr, T)) for pr in ("paper2", "flow2")], "/"), join(line, "   "))
end
