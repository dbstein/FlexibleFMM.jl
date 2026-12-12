# The host box code's stages on one machine, for the plans bench/volume/bench.jl picks with the shipped wisdom
# (paper 1e-3, two 1e-5, many 1e-5, flow 1e-5).
#   MODE=plan   julia --project=. boxcode_stages.jl   writes the plans (q, degree, p, refine_tol) to PLANS
#   MODE=stages julia --project=. -t N boxcode_stages.jl   times each stage (best of ≥ 3 and MINTIME s)
# Stages: all (an application), dens, up, down, far, near, values (the coefficients' values); gemm: the near
# field's products alone (one piece per class, as `_near!` makes them), with their rate.
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
Sys.isapple() && use_accelerate()

if get(ENV, "MODE", "stages") == "plan"
    open(PLANS, "w") do io
        for (name, tol) in CASES
            K, F = PROBLEMS[name]
            pl = plan_boxcode(K, F; bbox=box, tol=tol)
            println(io, join((name, tol, pl.order, something(pl.degree, 0), pl.p, repr(pl.refine_tol), pl.min_level, pl.max_level), " "))
            println(join((name, tol, pl.order, something(pl.degree, 0), pl.p, pl.refine_tol), " "))
        end
    end
    exit()
end


function best(g, mintime)
    g()
    t, k, t0 = Inf, 0, time()
    while k < 3 || time() - t0 < mintime
        t = min(t, @elapsed g()); k += 1
    end
    return t
end
mintime = parse(Float64, get(ENV, "MINTIME", "0.5"))
only = split(get(ENV, "CASES", "paper,two,many,flow"), ",")
println(config_line())
for (name, tol, bc) in stage_cases(only)
    q, n, p = bc.order, something(bc.degree, 0), bc.fmm.method.p
    ws = BoxWorkspace(bc)
    fv = bc.density
    u = similar(fv)
    U = bc.degree === nothing ? u : ws.U
    v = VolumeS2M(bc, ws)
    t = Dict{String,Float64}()
    t["all"] = best(() -> volume_potential!(u, bc, fv, ws), mintime)
    # the stages as an application runs them: BLAS on one thread when its products run by threads
    nblas = BLAS.get_num_threads()
    FlexibleFMM._threads_ok(length(bc.leaves)) && BLAS.set_num_threads(1)
    t["dens"] = best(() -> _set_densities!(ws, bc, fv), mintime)
    t["up"] = best(() -> upward_pass!(ws.state, bc.fmm, v), mintime)
    t["down"] = best(() -> downward_pass!(ws.state, bc.fmm), mintime)
    t["far"] = best(() -> _far!(U, bc, ws), mintime)
    t["near"] = best(() -> _near!(U, bc, ws), mintime)
    t["values"] = bc.degree === nothing ? 0.0 : best(() -> FlexibleFMM._values!(u, bc, ws), mintime)
    BLAS.set_num_threads(nblas)
    # the near field's products alone: every class's pieces, as _near! makes them, on the gathered block as it stands
    nt = bc.tables
    nq = size(ws.F, 1)
    nb = size(ws.G, 2)
    G = ws.G; R = ws.R
    rand!(view(G, 1:nq, :))
    flops = 0.0
    function gemms()
        for cl in eachindex(bc.near), ch in FlexibleFMM._pieces(length(bc.near[cl].tgt), nb)
            mul!(view(R, 1:nq, 1:length(ch)), nt.reps[cl], view(G, 1:nq, 1:length(ch)))
        end
    end
    for cl in eachindex(bc.near)
        flops += 2.0 * nq * nq * length(bc.near[cl].tgt)
    end
    t["gemm"] = best(gemms, mintime)
    npairs = sum(nl -> length(nl.tgt), bc.near)
    @printf("%-6s tol %.0e | q %2d n %2d p %d | leaves %6d nq %4d piece %5d pairs %7d classes %3d | all %8.2f ms = dens %6.2f up %6.2f down %7.2f far %6.2f near %8.2f values %6.2f (sum %8.2f) | near gemm %8.2f ms %6.1f GF/s\n",
            name, tol, q, n, p, length(bc.leaves), nq, nb, npairs, length(bc.near),
            1e3t["all"], 1e3t["dens"], 1e3t["up"], 1e3t["down"], 1e3t["far"], 1e3t["near"], 1e3t["values"],
            1e3 * (t["dens"] + t["up"] + t["down"] + t["far"] + t["near"] + t["values"]), 1e3t["gemm"], flops / t["gemm"] / 1e9)
    flush(stdout)
end
