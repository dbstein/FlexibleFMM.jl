# q(T) = clamp(round(a + b·L), lo, 12), L = log10(1/T), with c fixed: over all half-decade T in 1e-2…1e-8 and all
# problems, the worst and geomean slowdown against each problem's optimum, the geomean speedup over the current
# rule (c = 1, current q), worst err/T, and the cases missing or over T. ARGS: logs
using Printf, Statistics
struct Run; prob::String; q::Int; p::Int; t::Float64; es::Float64; ta::Float64; end
runs = Run[]
for f in ARGS, l in eachline(f)
    m = match(r"^(\w+)\s+q\s+(\d+) p\s+(\d+) tref ([\d.e+-]+) \| leaves\s+\d+ N\s+\d+ \| err/scale ([\d.e+-]+) .*apply ([\d.]+)", l)
    m === nothing || push!(runs, Run(m[1], parse(Int, m[2]), parse(Int, m[3]), parse(Float64, m[4]), parse(Float64, m[5]), parse(Float64, m[6])))
end
probs = sort(unique(r.prob for r in runs))
key(t) = round(Int, -2log10(t))
lookup = Dict((r.prob, r.q, r.p, key(r.t)) => r for r in runs)
cur_q(T) = clamp(2 * ceil(Int, 2 * log10(1 / T) / 3 - 1e-9), 6, 12)
cur_p(T, st) = clamp(2 * cld(ceil(Int, (log10(1 / T) - (st ? -0.5 : -0.1)) / (st ? 0.815 : 0.85) - 1e-9), 2), 4, 16)
opt = Dict((pr, kT) => minimum(r.ta for r in runs if r.prob == pr && r.es <= exp10(-kT / 2)) for pr in probs, kT in 4:16)
function score(qf, ck)
    sl = Float64[]; sp = Float64[]; worst_e = 0.0; miss = 0; over = 0
    for kT in 4:16, pr in probs
        T = exp10(-kT / 2); kt = max(kT - ck, 1)                        # t_ref capped below 1
        r = get(lookup, (pr, qf(T), cur_p(T, pr == "flow3"), kt), nothing)
        r0 = get(lookup, (pr, cur_q(T), cur_p(T, pr == "flow3"), kT), nothing)
        r === nothing && (miss += 1; continue)
        r.es > T && (over += 1)
        worst_e = max(worst_e, r.es / T)
        push!(sl, r.ta / opt[(pr, kT)])
        r0 === nothing || push!(sp, r0.ta / r.ta)
    end
    return (maximum(sl), exp(mean(log.(sl))), isempty(sp) ? NaN : exp(mean(log.(sp))), length(sp), worst_e, miss, over)
end
pr_(name, s) = @printf("%-34s worst %5.1f× geomean %4.2f× | speedup over current %4.2f× (%d cases) | worst err/T %.2f | missing %d over %d\n", name, s...)
pr_("current (c 1)", score(cur_q, 0))
for ck in (1, 2, 3)
    c = exp10(ck / 2)
    pr_(@sprintf("current q, c %.3g", c), score(cur_q, ck))
    res = []
    for a in 3:0.5:7, b in 0:0.25:1.5, lo in (5, 6)
        qf = T -> clamp(round(Int, a + b * log10(1 / T)), lo, 12)
        s = score(qf, ck)
        s[6] + s[7] > 3 && continue
        push!(res, (s, a, b, lo))
    end
    sort!(res; by=x -> x[1][2])
    for (s, a, b, lo) in res[1:min(4, end)]
        pr_(@sprintf("q = clamp(round(%.1f + %.2f L), %d, 12), c %.3g", a, b, lo, c), s)
    end
end
