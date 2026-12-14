# ---- the calibration: the wisdom of this machine (plan.jl) ----

# The calibration's trees on the unit box, independent of the order: uniform to levels 3, 4 and 5 (64, 512 and 4096
# leaves), and graded about a point (a box of level 3 or finer split where its centre is within 1.5 of its widths of
# the point, then 2:1 balanced) to levels 5, 6 and 7 (428, 904 and 1562 leaves). By the leaves; `uniform`: the
# index of the uniform one of level 4, whose leaves are all on one level (the leaf steps per leaf).
function _calibration_trees()
    o = zero(SVector{3,Float64})
    P = SVector(0.3, 0.35, 0.4)
    uniform(L) = Tree((l, cells) -> l < L ? collect(eachindex(cells)) : Int[], o, 1.0; max_levels=L, ghosts=false)
    graded(L) = Tree((l, cells) -> l < 3 ? collect(eachindex(cells)) :
                     l < L ? [i for (i, c) in enumerate(cells) if norm((c .+ 0.5) ./ 2^(l - 1) - P) < 1.5 / 2^(l - 1)] : Int[],
                     o, 1.0; max_levels=L, ghosts=false)
    ts = [uniform(3), graded(5), uniform(4), graded(6), graded(7), uniform(5)]
    return (trees=ts, uniform=3)
end
# the trees of a basis of `rows` rows: those of at most `budget` values, at least three
_calibration_set(trees, rows::Int, budget::Integer) = 1:max(3, count(t -> count(t.leaf) * rows <= budget, trees))

# the best time of g() then sync(), of at least 3 runs and `mintime` seconds, after a first run and a collection
function _best_time(g, sync, mintime::Real)
    g(); sync(); GC.gc()
    t = Inf
    k = 0
    t0 = time()
    while k < 3 || time() - t0 < mintime
        t = min(t, @elapsed (g(); sync()))
        k += 1
    end
    return t
end

# The stages of the host box code: the basis's (near, dens, values) and the whole application (all); with `passes`
# the passes (up, down); with `per_leaf` (a tree whose leaves are all on its last level) the leaf steps per leaf
function _host_stage_times(bc::BoxCode, mintime::Real; passes::Bool, per_leaf::Bool)
    ws = BoxWorkspace(bc)
    f = bc.fmm
    fv = bc.density
    u = similar(fv)
    U = bc.degree === nothing ? u : ws.U
    v = VolumeS2M(bc, ws)
    none() = nothing
    t = Dict{String,Float64}()
    t["all"] = _best_time(() -> volume_potential!(u, bc, fv, ws), none, mintime)
    t["near"] = _best_time(() -> _near!(U, bc, ws), none, mintime)
    t["dens"] = _best_time(() -> _set_densities!(ws, bc, fv), none, mintime)
    bc.degree === nothing || (t["values"] = _best_time(() -> _by_component!(u, bc.V, ws.U, bc.ncomp), none, mintime))
    if passes
        t["up"] = _best_time(() -> upward_pass!(ws.state, f, v), none, mintime)
        t["down"] = _best_time(() -> downward_pass!(ws.state, f), none, mintime)
    end
    if per_leaf
        L = nlevels(f)
        n = length(f.tree.level_range[L])
        M = zeros(eltype(ws.F), size(bc.S2M[L], 1), n)
        t["s2m"] = _best_time(() -> v(M, ws.state, f, L), none, mintime) / n
        t["l2t"] = _best_time(() -> _far!(U, bc, ws), none, mintime) / n
    end
    return t
end
# The stages of the device box code: io (values in and out, densities, the far field's copy), near and the whole
# application (all); with `passes` the passes. Each stage is run as an application is (`_run_application!`): on CUDA
# a graph's replay, without the host's launches, which timed directly put the stages' sum 14 to 15% above the
# application on trees of 10⁵ values (an RTX A6000; 0 to 4% as replays)
function _device_stage_times(d::DeviceBoxCode, fv, mintime::Real; passes::Bool)
    be = get_backend(d.F)
    sync() = synchronize(be)
    stage(f) = (runs = Dict{Any,Any}(); () -> _run_application!(f, be, runs, ()))
    u = similar(fv)
    U = d.co ? d.C : u
    F = d.co ? d.C : fv
    t = Dict{String,Float64}()
    t["all"] = _best_time(() -> volume_potential!(u, d, fv), sync, mintime)
    t["io"] = (d.co ? _best_time(stage(() -> _to_coefficients!(d.C, d, fv)), sync, mintime) : 0.0) +
              _best_time(stage(() -> _device_volume_densities!(d, F, be)), sync, mintime) +
              _best_time(stage(() -> _device_volume_far!(U, d, be)), sync, mintime) +
              (d.co ? _best_time(stage(() -> (_gemm_reads_output(u) && fill!(u, 0); _to_values!(u, d, d.C))), sync, mintime) : 0.0)
    t["near"] = _best_time(stage(() -> _device_volume_near!(U, d, be)), sync, mintime)
    passes && (t["passes"] = _best_time(stage(() -> _device_volume_passes!(d; sync=false)), sync, mintime))
    return t
end

"""
    calibrate_boxcode(; kernel=Laplace3D(), device=nothing, eltype=Float64, orders, degrees, ps, rounds, mintime=0.1,
                      budget=2^22, verbose=false) -> BoxWisdom

Measures the unit costs of the box code (`CubeKernelIndependent{3}` with `kernel`, `Laplace3D()` or `Stokeslet3D()`)
on this machine and keeps them as this session's wisdom for its kernel, backend, threads, element type and BLAS
(`BoxWisdom`; `export_boxcode_wisdom` writes it to a file, `import_boxcode_wisdom` reads it back). `device`: `nothing` for `BoxCode` on the host, else
the `to` of `DeviceBoxCode` (`MtlArray`, with `eltype=Float32` on Metal).

The bases measured: the tensor basis of each order of `orders` (default 6 to 14, and 16; for the Stokeslet 6 to 12,
the orders of its error model) and the total-degree bases `degrees`, (order, degree) pairs (default the degree q + 2
at the even orders, and 7 at order 6: the fewest rows); those of other bases are interpolated from them. `ps`: the
method's p (default 4 to 14, even, for the Stokeslet to 12; in `Float32` 4 to 8, as far as the error model goes).
Each stage is timed on unit trees of up to `budget` values (leaves × rows, at least three trees), the best of at
least three runs and `mintime` seconds, and the best of `rounds` rounds (after the first in a random order; default
2 on the host, 3 on a device, where long passes have been seen to run at two speeds for seconds at a time), then
fitted (`plan.jl`). `verbose`: a line per case, and per basis the model's time over the measured application on its
trees.
"""
function calibrate_boxcode(; kernel=Laplace3D(), device=nothing, eltype::Type=Float64,
                           orders=kernel isa Laplace3D ? (6:14..., 16) : (6:12...,),
                           degrees=filter(d -> d[1] <= maximum(orders), ((6, 7), (6, 8), (8, 10), (10, 12), (12, 14), (14, 16), (16, 18))),
                           ps=eltype == Float32 ? (4, 6, 8) : kernel isa Laplace3D ? (4, 6, 8, 10, 12, 14) : (4, 6, 8, 10, 12),
                           rounds::Integer=device === nothing ? 2 : 3, mintime::Real=0.1, budget::Integer=1 << 22,
                           verbose::Bool=false)
    host = device === nothing
    host && eltype != Float64 && throw(ArgumentError("the host box code is calibrated in Float64"))
    (isempty(orders) || isempty(ps) || rounds < 1) && throw(ArgumentError("expected an order, a p and a round"))
    _plan_model(kernel)                          # a kernel the planner is not calibrated for is refused
    K = kernel
    C = ncomp(K, Val(3))
    orders = sort!(unique(Int.(collect(orders))))
    ps = sort!(unique(Int.(collect(ps))))
    bases = Tuple{Int,Union{Nothing,Int}}[[(q, nothing) for q in orders]; [(Int(q), Int(n)) for (q, n) in degrees]]
    allunique(bases) || throw(ArgumentError("a basis twice"))
    pm = 8 in ps ? 8 : first(ps)                 # the p of the bases' own cases
    lo, hi = (orders[1], nothing), (orders[end], nothing)
    cal = _calibration_trees()
    trees = cal.trees
    sets = Dict(b => _calibration_set(trees, C * _basis_rows(b...), budget) for b in bases)
    # the cases (basis, p, tree, passes, per_leaf): every basis on its trees at pm; the passes on the lowest order's
    # trees at every p; on the host the leaf steps of the lowest and the highest order on the uniform tree
    cases = Tuple{Tuple{Int,Union{Nothing,Int}},Int,Int,Bool,Bool}[]
    for b in bases, p in ps, i in sets[b]
        pl = host && (b == lo || b == hi) && i == cal.uniform
        (p == pm || b == lo || pl) && push!(cases, (b, p, i, b == lo, pl))
    end
    T = Dict{Tuple{Tuple{Int,Union{Nothing,Int}},Int,Int},Dict{String,Float64}}()
    tables_time = Dict{Int,Float64}()
    build_time = Dict{Tuple{Int,Union{Nothing,Int}},Float64}()
    keepmin!(d, k, v) = (d[k] = min(get(d, k, Inf), v))
    function build(b, p, tree, tables)
        dens = rand(C * b[1]^3, count(tree.leaf))
        bc = _boxcode(CubeKernelIndependent{3}(K; p=p), tree, b[1], dens, 1e-6, 1.0, 0; degree=b[2], tables=tables)
        return (bc=bc, dens=dens, d=host ? nothing : DeviceBoxCode(bc, device; eltype=eltype))
    end
    # a build of each basis kind first, untimed: compilation stays out of the first round's builds
    let tables = near_tables(K, Val(3), lo[1])
        build(lo, pm, trees[1], tables)
        any(b -> b[2] !== nothing, bases) && build((lo[1], lo[1] + 2), pm, trees[1], tables)
    end
    for rd in 1:rounds
        qs = unique(b[1] for (b, _) in cases)
        rd > 1 && (qs = qs[sortperm(rand(length(qs)))])
        for q in qs
            GC.gc()
            tt = @elapsed (tables = near_tables(K, Val(3), q; cache=false))
            keepmin!(tables_time, q, tt)
            mine = filter(c -> c[1][1] == q, cases)
            rd > 1 && (mine = mine[sortperm(rand(length(mine)))])
            for (b, p, i, passes, per_leaf) in mine
                host || GC.gc()                  # the last case's device arrays (its tables: GB at order 16) freed first
                tb = @elapsed (c = build(b, p, trees[i], tables))
                p == pm && i == first(sets[b]) && keepmin!(build_time, b, tb)
                t = host ? _host_stage_times(c.bc, mintime; passes=passes, per_leaf=per_leaf) :
                    _device_stage_times(c.d, device(eltype.(c.dens)), mintime; passes=passes)
                k = (b, p, i)
                T[k] = haskey(T, k) ? mergewith(min, T[k], t) : t
                verbose && @info "calibrate_boxcode: round $rd, order $q, degree $(something(b[2], "-")), p $p, tree $i ($(count(trees[i].leaf)) leaves): " *
                                 join(["$s $(round(v; sigdigits=3))" for (s, v) in sort!(collect(t))], ", ")
                c = nothing
            end
            tables = nothing
        end
    end
    w = _fit_wisdom(K, host, cal, sets, bases, ps, pm, lo, hi, T, tables_time, build_time, device, eltype)
    if verbose
        for b in bases
            x = [(c = host ? _host_counts(trees[i], CubeKernelIndependent{3}(K; p=pm), C * _basis_rows(b...)) :
                      _device_counts(trees[i], CubeKernelIndependent{3}(K; p=pm), C * _basis_rows(b...), device);
                  _predicted_time(w, b..., pm, c) / T[(b, pm, i)]["all"]) for i in sets[b]]
            @info "calibrate_boxcode: order $(b[1]), degree $(something(b[2], "-")): the model over the application, $(round.(sort(x); digits=2))"
        end
    end
    return _register_wisdom!(w)
end

# the wisdom of the calibration's times (`calibrate_boxcode`) for kernel K: the fits of plan.jl's stages, in the leaf
# rows of all its components
function _fit_wisdom(K, host, cal, sets, bases, ps, pm, lo, hi, T, tables_time, build_time, device, eltype)
    trees = cal.trees
    C = ncomp(K, Val(3))
    rows(b) = C * _basis_rows(b...)
    m(p) = CubeKernelIndependent{3}(K; p=p)
    counts(b, p, i) = host ? _host_counts(trees[i], m(p), rows(b)) : _device_counts(trees[i], m(p), rows(b), device)
    col(f, b, p) = [f(counts(b, p, i), T[(b, p, i)]) for i in sets[b] if haskey(T, (b, p, i))]
    mat(xs) = permutedims(reduce(hcat, xs))
    basis = Dict{String,Vector{Float64}}[]
    for b in bases
        r = rows(b)
        c = Dict{String,Vector{Float64}}("tables" => [tables_time[b[1]]], "build" => [build_time[b]])
        if host
            c["near"] = _fit(mat(col((n, t) -> [n.calls, r^2 * n.pairs], b, pm)), col((n, t) -> t["near"], b, pm))
            c["dens"] = _fit(mat(col((n, t) -> [1, n.leaves], b, pm)), col((n, t) -> t["dens"], b, pm))
            b[2] === nothing || (c["values"] = _fit(mat(col((n, t) -> [1, n.leaves], b, pm)), col((n, t) -> t["values"], b, pm)))
        else
            c["io"] = _fit(mat(col((n, t) -> [1, n.leaves], b, pm)), col((n, t) -> t["io"], b, pm))
        end
        push!(basis, c)
    end
    shared = Dict{String,Vector{Float64}}()
    if !host
        # the near field: the launches' cost shared, the products' per basis, in one fit
        xs = Vector{Float64}[]
        y = Float64[]
        for (j, b) in enumerate(bases), i in sets[b]
            n = counts(b, pm, i)
            x = zeros(1 + length(bases))
            x[1] = 3 * n.gemms
            x[1+j] = rows(b)^2 * (27 * n.same + 8 * (n.fine + n.coarse))
            push!(xs, x)
            push!(y, T[(b, pm, i)]["near"])
        end
        a = _fit(mat(xs), y)
        shared["launch"] = [a[1]]
        foreach(j -> basis[j]["near"] = [a[1+j]], eachindex(bases))
    end
    perp = map(ps) do p
        c = Dict{String,Vector{Float64}}()
        if host
            # the leaf steps per leaf, a line in the rows through the lowest and the highest order
            for s in ("s2m", "l2t")
                pts = [(Float64(rows(b)), T[(b, p, cal.uniform)][s]) for b in unique([lo, hi])]
                c[s] = length(pts) == 1 ? [pts[1][2], 0.0] : _fit([1 pts[1][1]; 1 pts[2][1]], [pts[1][2], pts[2][2]])
            end
            s = c["s2m"][1] + c["s2m"][2] * rows(lo)
            # M2M: the upward pass less its leaf step, in absolute error (a difference, small on small trees)
            c["m2m"] = _nnls(mat(col((n, t) -> [1.0, n.nonleaf], lo, p)), col((n, t) -> t["up"] - s * n.leaves, lo, p))
            c["down"] = _fit(mat(col((n, t) -> [1, n.boxes3, n.m2l], lo, p)), col((n, t) -> t["down"], lo, p))
        else
            c["pass"] = _fit(mat(col((n, t) -> [1, n.m2l], lo, p)), col((n, t) -> t["passes"], lo, p))
        end
        c
    end
    meta = Dict("machine" => strip(Sys.cpu_info()[1].model), "julia" => string(VERSION),
                "version" => string(pkgversion(@__MODULE__)), "date" => Libc.strftime("%Y-%m-%d", time()))
    return BoxWisdom(_session_key(device, eltype)..., meta, shared, bases, basis, collect(ps), perp, _kernel_name(K))
end
