# Per (c, T): every q, feasible on all problems or not; the best feasible q, its worst and geomean slowdown,
# worst err/T; and for infeasible q the offending problems. ARGS: logs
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
cur_p(T, st) = clamp(2 * cld(ceil(Int, (log10(1 / T) - (st ? -0.5 : -0.1)) / (st ? 0.815 : 0.85) - 1e-9), 2), 4, 16)
@printf("%-8s", "T \\ c"); for ck in 0:6; @printf(" %-24s", @sprintf("c = %.3g", exp10(ck / 2))); end; println()
for kT in 4:16
    T = exp10(-kT / 2)
    opt = Dict(pr => (c = [r for r in runs if r.prob == pr && r.es <= T]; c[argmin([r.ta for r in c])]) for pr in probs)
    @printf("%-8.1e", T)
    for ck in 0:6
        kT - ck <= 0 && (@printf(" %-24s", "(t_ref ≥ 1)"); continue)
        best = nothing; bad = Set{String}()
        for q in 5:12
            rs = [get(lookup, (pr, q, cur_p(T, pr == "flow3"), kT - ck), nothing) for pr in probs]
            any(isnothing, rs) && continue
            for r in rs; r.es > T && push!(bad, r.prob); end
            all(r -> r.es <= T, rs) || continue
            sl = [r.ta / opt[r.prob].ta for r in rs]
            w = maximum(sl)
            (best === nothing || w < best[2]) && (best = (q, w, exp(mean(log.(sl))), maximum(r.es for r in rs) / T))
        end
        s = best === nothing ? "-" : @sprintf("q%-2d %4.1f× %4.1f× %4.2f", best...)
        isempty(bad) || (s *= " !" * join(sort([b[1:2] for b in bad]), ""))
        @printf(" %-24s", s)
    end
    println()
end
println("(best q, worst and geomean slowdown, worst err/T; !xx: problems over T at some q)")
