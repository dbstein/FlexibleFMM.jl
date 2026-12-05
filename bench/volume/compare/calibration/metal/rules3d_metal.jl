# The same order rules scored on two sets of logs (host, Metal): T on half-decades 1e-2 … 1e-6, p the calibrated p(T)
# only (also for each problem's optimum). Per rule: worst and geomean slowdown against each optimum, geomean speedup
# over the host's rule (clamp(s, 6, 12), c 10), cases over T. ARGS: host logs, "--", Metal logs
#     julia rules3d_metal.jl ../logs/<problem>{,_fill,_fill2}.log … -- logs/<problem>_metal.log …
using Printf, Statistics
struct Run; prob::String; q::Int; p::Int; t::Float64; es::Float64; ta::Float64; end
function readruns(fs)
    runs = Run[]
    for f in fs, l in eachline(f)
        m = match(r"^(\w+)\s+q\s+(\d+) p\s+(\d+) tref ([\d.e+-]+) \| leaves\s+\d+ N\s+\d+ \| err/scale ([\d.e+-]+) .*apply ([\d.]+)", l)
        m === nothing || push!(runs, Run(m[1], parse(Int, m[2]), parse(Int, m[3]), parse(Float64, m[4]), parse(Float64, m[5]), parse(Float64, m[6])))
    end
    return runs
end
i = findfirst(==("--"), ARGS)
R = (host = readruns(ARGS[1:i-1]), metal = readruns(ARGS[i+1:end]))
key(t) = round(Int, -2log10(t))
cur_s(T) = 2 * ceil(Int, 2 * log10(1 / T) / 3 - 1e-9)
cur_q(T) = clamp(cur_s(T), 6, 12)
cur_p(T, st) = clamp(2 * cld(ceil(Int, (log10(1 / T) - (st ? -0.5 : -0.1)) / (st ? 0.815 : 0.85) - 1e-9), 2), 4, 16)
probs = sort(intersect(unique(r.prob for r in R.host), unique(r.prob for r in R.metal)))
const KT = 4:12
function scorer(runs)
    lookup = Dict((r.prob, r.q, r.p, key(r.t)) => r for r in runs)
    opt = Dict()
    for pr in probs, kT in KT
        T = exp10(-kT / 2)
        c = [r for r in runs if r.prob == pr && r.es <= T && r.p == cur_p(T, pr == "flow3")]
        opt[(pr, kT)] = isempty(c) ? nothing : c[argmin([r.ta for r in c])]
    end
    return function (qf, ck)
        sl = Float64[]; sp = Float64[]; over = 0; miss = 0
        for kT in KT, pr in probs
            T = exp10(-kT / 2); o = opt[(pr, kT)]; o === nothing && continue
            st = pr == "flow3"
            r = get(lookup, (pr, qf(T), cur_p(T, st), max(kT - ck, 1)), nothing)
            r0 = get(lookup, (pr, cur_q(T), cur_p(T, st), kT - 2), nothing)
            (r === nothing || r0 === nothing) && (miss += 1; continue)
            r.es > T && (over += 1)
            push!(sl, r.ta / o.ta); push!(sp, r0.ta / r.ta)
        end
        return (maximum(sl), exp(mean(log.(sl))), exp(mean(log.(sp))), over, miss, length(sl))
    end
end
S = (host = scorer(R.host), metal = scorer(R.metal))
println("problems: ", join(probs, " "))
@printf("%-36s | %-44s | %-44s\n", "rule", "host: worst, geomean / opt, × host rule, over", "Metal: worst, geomean / opt, × host rule, over")
rules = Any[("host rule, c 10", cur_q, 2)]
for ck in 1:4, (name, qf) in (("host q", cur_q), ("clamp(s+2, 6, 12)", T -> clamp(cur_s(T) + 2, 6, 12)),
                               ("clamp(s+2, 8, 12)", T -> clamp(cur_s(T) + 2, 8, 12)),
                               ("clamp(round(5 + L/2), 6, 12)", T -> clamp(round(Int, 5 + 0.5log10(1 / T)), 6, 12)),
                               ("clamp(round(7.5 + L/4), 6, 12)", T -> clamp(round(Int, 7.5 + 0.25log10(1 / T)), 6, 12)),
                               ("q = 8", T -> 8), ("q = 9", T -> 9))
    push!(rules, (@sprintf("%s, c %.3g", name, exp10(ck / 2)), qf, ck))
end
for (name, qf, ck) in rules
    f(s) = @sprintf("%5.1f× %4.2f× | %4.2f× | over %d%s", s[1], s[2], s[3], s[4], s[5] > 0 ? " miss $(s[5])" : "")
    @printf("%-36s | %-44s | %-44s\n", name, f(S.host(qf, ck)), f(S.metal(qf, ck)))
end
