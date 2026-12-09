# The 2D Metal sweep (sweep2d_metal.jl): order rules against the host's (s + 4 within 8:16, c = √10), against each
# problem's fastest run within T, and circles against squares at the host's rule. ARGS: the logs (<problem>_<ki|sq>_metal.log)
using Printf, Statistics, FlexibleFMM
using FlexibleFMM: method_for_tolerance
# the parameter the sweep ran for T (a (q, tref) cell holds runs of several: tref = c·T recurs over T)
n0(p, mth, T) = (K = p == "flow2" ? Stokeslet2D() : Laplace2D(); mth == "ki" ? method_for_tolerance(KernelIndependent, K, T).nequiv : method_for_tolerance(SquareKernelIndependent, K, T).p)
struct Run; prob::String; m::String; q::Int; n::Int; t::Float64; es::Float64; ta::Float64; N::Int; end
runs = Run[]
for f in ARGS
    mth = occursin("_ki", basename(f)) ? "ki" : "sq"
    for l in eachline(f)
        m = match(r"^(\w+)\s+q\s+(\d+) p\s+(\d+) tref ([\d.e+-]+) \| leaves\s+\d+ N\s+(\d+) \| err/scale ([\d.e+-]+) .*apply ([\d.e+-]+)", l)
        m === nothing || push!(runs, Run(m[1], mth, parse(Int, m[2]), parse(Int, m[3]), parse(Float64, m[4]), parse(Float64, m[6]), parse(Float64, m[7]), parse(Int, m[5])))
    end
end
key(t) = round(Int, -2log10(t))
L = Dict((r.prob, r.m, r.q, r.n, key(r.t)) => r for r in runs)
probs = ["paper2", "two2", "multi2", "packet2", "flow2", "many2"]
s(T) = 2ceil(Int, 2 / 3 * log10(1 / T) - 1e-9)
rules = [("old: s 4:16, c 1", T -> clamp(s(T), 4, 16), 0), ("host new: s+4 8:16, c √10", T -> clamp(s(T) + 4, 8, 16), 1),
         ("s+4, c 10", T -> clamp(s(T) + 4, 8, 16), 2), ("s+6 10:16, c √10", T -> clamp(s(T) + 6, 10, 16), 1),
         ("s+8 12:16, c √10", T -> clamp(s(T) + 8, 12, 16), 1), ("16, c √10", T -> 16, 1), ("12, c √10", T -> 12, 1), ("s+2, c √10", T -> clamp(s(T) + 2, 6, 16), 1)]
for mth in ("ki", "sq")
    println("== $mth on Metal: speedup over the host's new rule (geomean over problems × T 1e-2…1e-4), worst err/T, over T, missing; slowdown vs per-problem optimum")
    base = Dict()
    for (name, qf, ck) in rules
        sp = Float64[]; sl = Float64[]; we = 0.0; over = 0; miss = 0
        for kT in 4:8, p in probs
            T = exp10(-kT / 2)
            r = get(L, (p, mth, qf(T), n0(p, mth, T), kT - ck), nothing); r0 = get(L, (p, mth, clamp(s(T) + 4, 8, 16), n0(p, mth, T), kT - 1), nothing)
            opt = minimum([x.ta for x in runs if x.prob == p && x.m == mth && x.es <= T]; init=Inf)
            (r === nothing || r0 === nothing) && (miss += 1; continue)
            r.es > T && (over += 1); we = max(we, r.es / T)
            push!(sp, r0.ta / r.ta); push!(sl, r.ta / opt)
        end
        @printf("  %-28s speedup %5.2f×  worst err/T %5.2f  over %2d  missing %2d | vs optimum: geomean %4.2f× worst %5.2f×\n", name, exp(mean(log.(sp))), we, over, miss, exp(mean(log.(sl))), maximum(sl))
    end
    println("  per T: the order and c (k: c = 10^(k/2)) of each problem's fastest run within T")
    for kT in 4:8
        T = exp10(-kT / 2)
        cells = String[]
        for p in probs
            c = [x for x in runs if x.prob == p && x.m == mth && x.es <= T]
            isempty(c) && (push!(cells, "-"); continue)
            b = c[argmin([x.ta for x in c])]
            push!(cells, @sprintf("q%d k%d %.2fms", b.q, kT - key(b.t), 1e3b.ta))
        end
        @printf("    T %.0e (rule q %2d): %s\n", T, clamp(s(T) + 4, 8, 16), join(cells, " | "))
    end
end
println("== ki against sq on Metal, each at the host's new rule: time ratio ki/sq per problem, geomean over T")
for p in probs
    rt = Float64[]
    for kT in 4:8
        T = exp10(-kT / 2); q = clamp(s(T) + 4, 8, 16)
        a = get(L, (p, "ki", q, n0(p, "ki", T), kT - 1), nothing); b = get(L, (p, "sq", q, n0(p, "sq", T), kT - 1), nothing)
        (a === nothing || b === nothing) || push!(rt, a.ta / b.ta)
    end
    @printf("  %-8s %s  geomean %.2f\n", p, join([@sprintf("%.2f", x) for x in rt], " "), exp(mean(log.(rt))))
end
