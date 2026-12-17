# The planner (src/volume/plan.jl, calibrate.jl). Its error model: the tables, and the prediction of the error off the
# nodes against an exact solution, in Float64 and in Float32. Its cost model: the work counted on the tree alone
# against the built box codes, the shared tables, the fits and the interpolation against exact values, the stages'
# formulas, the wisdom's store under concurrent use and on disk, and the calibration's arguments. The planner: its
# pieces against exact values, its promise against the exact solution (host, and the CPU's device in Float32; the
# Stokeslet's), its choices on wisdom made by hand, and BoxCode's `plan`. One order (6) wherever the order is free: the
# error model's grid, the full planner and the calibration's runs are in test/extended/boxcode_*.jl.
using FlexibleFMM: _predicted_error, _kappa, _far, _rho, _delivered, _PLAN_KAPPA, _PLAN_FAR, _PLAN_RHO32,
    leaf_tensor_nodes, center, width, _host_counts, _device_counts, _leaf_rows, _near_len, _fine_len, _boxcode,
    near_tables, _nnls, _fit, _interpolate, BoxWisdom, _basis_costs, _basis_rows, _family_size, _predicted_stages,
    _predicted_time, _predicted_build, _register_wisdom!, _wisdom, _wisdom_key, _read_wisdom, _WISDOM, _WISDOM_LOCK,
    _blas_name, _GHAT6, _modeled, _rungs, _leaf_budget, _session_key, _plan_wisdom, _DEFAULT_WISDOM, self_colleague_slot,
    _PLAN_KAPPA_STOKES, _PLAN_FAR_STOKES, _PLAN_RHO32_STOKES, _GHAT6_STOKES, _field_max, _sample!, DensityRule, _refine,
    _calibration_trees, _bb_costs, _bb_plan_cut, _BB_PLAN_SHARES, _PLAN_FAR_BB, _PLAN_FAR_BB_STOKES

# The name of KernelAbstractions' CPU backend, which the wisdom of a CPU device is filed under: CPU in KA 0.9,
# POCLBackend in 0.10
const CPU_BACKEND = string(nameof(FlexibleFMM.CPU))

# u = exp(-|x - c|²/σ²) at the center of the unit box, σ² = 1/160, and f = -Δu; u is below 1e-16 on the walls, so u is
# the free-space potential of f
const PLAN_σ2 = 1 / 160
const PLAN_C = P3(0.5, 0.5, 0.5)
gauss_u(x) = exp(-sum(abs2, x - PLAN_C) / PLAN_σ2)
gauss_f(x, y, z) = (r2 = sum(abs2, P3(x, y, z) - PLAN_C); (6 / PLAN_σ2 - 4r2 / PLAN_σ2^2) * exp(-r2 / PLAN_σ2))
# A Stokes flow of the Gaussian ψ = exp(-|x - c|²/σ²): u = ∇ψ × e, the Stokeslet potential of f = ∇(-Δψ) × e + ∇p for
# the pressure p = b·exp(-|x - c|²/σ²) (u and p decay, and are below 1e-16 on the walls of the unit box at σ² = 1/160)
const PLAN_E3 = normalize(P3(1, 2, -1))
flow_u(x, c, σ2) = (d = x - c; -2 / σ2 * exp(-sum(abs2, d) / σ2) * cross(d, PLAN_E3))
function flow_f(x, c, σ2, b)
    d = x - c; r2 = sum(abs2, d); g = exp(-r2 / σ2)
    return -g * (20 / σ2^2 - 8r2 / σ2^3) * cross(d, PLAN_E3) - 2b / σ2 * g * d
end
# a box code's tree on the unit box at refine_tol t in the basis of `degree`, its densities, m and η, as
# `BoxCode(m, f; order=q, degree, refine_tol=t)` refines and samples them (without its tables)
function plan_tree_density(f, K, q, degree, t)
    C = FlexibleFMM.ncomp(K, Val(3))
    rule = DensityRule(f, Float64, zero(P3), 1.0, q, FlexibleFMM.table_scaling(K, Val(3))[1] - 3, t, 3, 20, false, C; degree=degree)
    tree, η = _refine(rule)
    lv = [i for i in 1:FlexibleFMM.nnodes(tree) if tree.leaf[i]]
    dens = Matrix{Float64}(undef, C * q^3, length(lv))
    for (k, i) in enumerate(lv)
        _sample!(view(dens, :, k), f, rule.xhat, center(tree, i), width(tree, tree.level[i]), C)
    end
    return tree, dens, rule.mass, η
end
# off the nodes: per leaf q³ first-kind Chebyshev points and 8 random ones, through the leaf's interpolant
function offnode(bc)
    tree = bc.fmm.tree
    rng = Xoshiro(1)
    ref = vcat(leaf_tensor_nodes(Val(3), bc.order; nodes=:chebyshev), [P3(2rand(rng, 3) .- 1) for _ in 1:8])
    return vec([center(tree, l) + (width(tree, tree.level[l]) / 2) * t for t in ref, l in bc.leaves])
end
# the order-6 tables of the file, built once (`BoxCode` builds its own; `_boxcode` takes them)
PLAN_NT_L6 = near_tables(Laplace3D(), Val(3), 6)
PLAN_NT_S6 = near_tables(Stokeslet3D(), Val(3), 6)
# whether f() throws an ArgumentError
throws_argument_error(f) = try
    f()
    false
catch e
    e isa ArgumentError
end

@testset "the tables" begin
    ps = sort(collect(keys(_PLAN_FAR)))
    @test issorted([_PLAN_FAR[p] for p in ps]; rev=true)
    # the measured far field is below the method's envelope, which takes over beyond the measured p
    @test all(_PLAN_FAR[p] <= _delivered(CubeKernelIndependent{3}, Laplace3D(), p) for p in ps)
    @test _far(14) == _delivered(CubeKernelIndependent{3}, Laplace3D(), 14) && _far(16) < _far(14) < _far(12)
    qs = sort(collect(keys(_PLAN_RHO32)))
    @test issorted([_PLAN_RHO32[q] for q in qs])
    @test all(v[2] <= v[1] for v in values(_PLAN_KAPPA))      # the 90% quantile below the largest
    @test _kappa(10, nothing, true) == _PLAN_KAPPA[(nothing, 10)][2] && _kappa(10, 12, false) == _PLAN_KAPPA[(2, 10)][1]
    @test _rho(Float64, 6, 10) == 0 && _rho(Float32, 6, 8) == _rho(Float32, 6, 4) > 0
    # what is not calibrated is refused
    @test_throws ArgumentError _kappa(15, nothing, false)
    @test_throws ArgumentError _kappa(6, 10, false)             # degree q + 4
    @test_throws ArgumentError _far(5)
    @test_throws ArgumentError _far(2)
    @test_throws ArgumentError _rho(Float32, 6, 10)             # Float32 at p = 10: rounding above p = 8's far field
    @test_throws ArgumentError _rho(Float16, 6, 4)
    # the Stokeslet's: its orders 6 to 12, every basis of each; the far field decreasing, and ending at the measured
    # p = 12 (the method's envelope is below it at some p)
    S = Stokeslet3D()
    @test Set(keys(_PLAN_KAPPA_STOKES)) == Set((n, q) for n in (nothing, 1, 2, 3) for q in 6:12)
    @test all(v[2] <= v[1] for v in values(_PLAN_KAPPA_STOKES))
    ps = sort(collect(keys(_PLAN_FAR_STOKES)))
    @test ps == 4:2:12 && issorted([_PLAN_FAR_STOKES[p] for p in ps]; rev=true)
    @test any(_PLAN_FAR_STOKES[p] > _delivered(CubeKernelIndependent{3}, S, p) for p in ps)
    @test_throws ArgumentError _far(14, S)
    @test _modeled(Float64, 8, 12, S) && !_modeled(Float64, 8, 14, S) && _modeled(Float64, 8, 14, Laplace3D())
    # ρ by order and p, nondecreasing in both
    @test Set(keys(_PLAN_RHO32_STOKES)) == Set((q, p) for q in 6:12 for p in (4, 6, 8))
    @test all(issorted([_PLAN_RHO32_STOKES[(q, p)] for q in 6:12]) for p in (4, 6, 8))
    @test all(issorted([_PLAN_RHO32_STOKES[(q, p)] for p in (4, 6, 8)]) for q in 6:12)
    @test _kappa(8, 10, true, S) == _PLAN_KAPPA_STOKES[(2, 8)][2] && _rho(Float32, 7, 6, S) == _PLAN_RHO32_STOKES[(7, 6)]
    @test _rho(Float32, 7, 4, S) < _rho(Float32, 7, 8, S) && _rho(Float64, 7, 8, S) == 0
    @test_throws ArgumentError _rho(Float32, 7, 10, S)
    @test_throws ArgumentError _kappa(13, nothing, false, S)   # beyond its tables
    @test_throws ArgumentError _rho(Float32, 13, 4, S)
    @test_throws ArgumentError _kappa(8, nothing, false, Stokeslet2D())
    @test_throws ArgumentError _far(8, Laplace3D(Float32))
end

# The error off the nodes against the exact solution within the prediction S·(κ·η + (far(p) + ρ)·max|u|/S): at order
# 6 on the tree of refine_tol 1e-3, the tensor basis at p = 8 (κ·η dominates) and degree 8 at p = 4 (the far field
# dominates); and on the first, the device in Float32: its deviation from Float64 within the model's Float32 term
# ρ·max|u|. The prediction is also not loose by more than the measured factor, so that a table inflated tenfold shows.
# Every order, basis, rung and p, and the Stokeslet's, in test/extended/boxcode_error_model.jl.
@testset "the prediction against an exact solution" begin
    K = Laplace3D()
    q = 6
    ratios = Float64[]
    for (n, p) in ((nothing, 8), (q + 2, 4))
        tree, dens, mass, η = plan_tree_density(gauss_f, K, q, n, 1e-3)
        bc = _boxcode(CubeKernelIndependent{3}(K; p=p), tree, q, dens, 1e-6, mass, 0; degree=n, tables=PLAN_NT_L6)
        U = volume_potential(bc)
        Y = offnode(bc)
        E = maximum(abs, evaluate(bc, U, Y) .- gauss_u.(Y))
        uS = maximum(abs, U) / bc.scale
        bound = bc.scale * _predicted_error(q, n, η, p, uS, Float64)
        push!(ratios, E / bound)
        if p == 8
            d = DeviceBoxCode(bc; eltype=Float32)
            u32 = similar(bc.density, Float32)
            volume_potential!(u32, d, Float32.(bc.density))
            ρterm = bc.scale * (_predicted_error(q, n, η, p, uS, Float32) - _predicted_error(q, n, η, p, uS, Float64))
            push!(ratios, maximum(abs, evaluate(bc, Float64.(u32) - U, Y)) / ρterm)
        end
    end
    @test all(<=(1), ratios)          # measured 0.43, 0.29 (Float32), 0.51
    @test all(>=(0.1), ratios)        # κ, far or ρ ten times too large falls below in the run it dominates
end

# the device's near GEMMs (their number, the padded columns of each part) and its M2L pairs, as built
function built_device_counts(d)
    ch, n = d.near_chunk, d.nleaves
    pc = max(ch, size(d.same_src, 1))
    cols(chs) = sum((sum(_fine_len(pc, c, k) for k in eachindex(c)) for c in chs); init=0)
    return (length(1:ch:n) + sum(length, d.fine_chunks; init=0) + sum(length, d.coarse_chunks; init=0),
            sum(_near_len(ch, n - a + 1) for a in 1:ch:n), cols(d.fine_chunks), cols(d.coarse_chunks),
            built_m2l(d))
end
# the translations built: the plan's pairs, or with translations by parent pairs (`BlockM2L`) the child pairs of the
# blocks of their operators that are not zero, each pair's
function built_m2l(d)
    bm = d.blocks
    bm === nothing && return sum((sum(c.npk for c in cs; init=0) for cs in d.plan.chunks); init=0)
    k = 1 << typeof(d.plan).parameters[1]                 # the children of a box
    blocks(B) = (s = size(B, 1) ÷ k; count(!iszero, (view(B, (i-1)*s+1:i*s, (j-1)*s+1:j*s) for i in 1:k, j in 1:k)))
    nb = map(B -> blocks(Array(B)), bm.B)
    return sum(c -> c.npk * nb[c.class], bm.chunks; init=0)
end

# The counts depend on the tree and the rows, not on the order: order 4 throughout
@testset "the work counted on the tree" begin
    g(x, y, z) = exp(-40 * ((x - 0.4)^2 + (y - 0.55)^2 + (z - 0.5)^2)) + 0.5 * exp(-300 * ((x - 0.7)^2 + (y - 0.3)^2 + (z - 0.6)^2))
    # both bases, p = 4 and 8; the device's levels merged or not, its near lists in chunks of 64 leaves
    ok = true
    for (q, n, tol, p) in ((4, nothing, 1e-3, 4), (4, 4, 1e-3, 8))
        m = CubeKernelIndependent{3}(Laplace3D(); p=p)
        bc = BoxCode(m, g; bbox=(zero(P3), 1.0), tol=tol, order=q, degree=n)
        tree = bc.fmm.tree
        rows = _leaf_rows(bc)
        h = _host_counts(tree, m, rows)
        ws = BoxWorkspace(bc)
        ok &= h.leaves == length(bc.leaves) && h.pairs == sum(nl -> length(nl.tgt), bc.near) &&
              h.calls == sum(nl -> cld(length(nl.tgt), size(ws.G, 2)), bc.near)
        for (mg, ch) in ((true, nothing), (false, nothing), (true, 64))
            d = ch === nothing ? DeviceBoxCode(bc; eltype=Float32, merge_levels=mg) : DeviceBoxCode(bc; eltype=Float32, near_chunk=ch)
            c = ch === nothing ? _device_counts(tree, m, rows) : _device_counts(tree, m, rows; near_chunk=ch)
            ok &= (c.gemms, c.same, c.fine, c.coarse, c.m2l) == built_device_counts(d) && c.leaves == h.leaves && c.m2l == h.m2l
        end
    end
    @test ok
    # class lists longer than the buffers' columns, where the multipoles set the buffers' height (`multipole_length`):
    # the uniform tree of level 5 (its edge class 43200 pairs), p = 10 (488 multipole rows: 34379 columns), one row a
    # leaf (degree 0)
    tree = Tree((l, cells) -> l < 5 ? collect(eachindex(cells)) : Int[], zero(P3), 1.0; max_levels=5, ghosts=false)
    m = CubeKernelIndependent{3}(Laplace3D(); p=10)
    bc = _boxcode(m, tree, 4, randn(Xoshiro(1), 64, count(tree.leaf)), 1e-6, 1.0, 0; degree=0)
    ws = BoxWorkspace(bc)
    h = _host_counts(tree, m, _leaf_rows(bc))
    @test maximum(nl -> length(nl.tgt), bc.near) > size(ws.G, 2)
    @test h.pairs == sum(nl -> length(nl.tgt), bc.near) && h.calls == sum(nl -> cld(length(nl.tgt), size(ws.G, 2)), bc.near)
    # the Stokeslet: the rows of its three components
    gs(x, y, z) = P3(g(x, y, z), g(y, z, x), -g(z, x, y))
    m = CubeKernelIndependent{3}(Stokeslet3D(); p=4)
    bc = BoxCode(m, gs; bbox=(zero(P3), 1.0), tol=1e-3, order=4, degree=5)
    rows = _leaf_rows(bc)
    @test rows == 3 * _basis_rows(4, 5)
    h = _host_counts(bc.fmm.tree, m, rows)
    ws = BoxWorkspace(bc)
    @test h.pairs == sum(nl -> length(nl.tgt), bc.near) && h.calls == sum(nl -> cld(length(nl.tgt), size(ws.G, 2)), bc.near)
    c = _device_counts(bc.fmm.tree, m, rows)
    @test (c.gemms, c.same, c.fine, c.coarse, c.m2l) == built_device_counts(DeviceBoxCode(bc))
    # two dimensions: on the host every table a class of its own
    f2(x, y) = exp(-60 * ((x - 0.3)^2 + (y - 0.6)^2))
    bc = BoxCode(Laplace2D(), f2; bbox=(P2(0, 0), 1.0), tol=1e-5, order=4)
    m = bc.fmm.method
    h = _host_counts(bc.fmm.tree, m, _leaf_rows(bc))
    ws = BoxWorkspace(bc)
    @test h.pairs == sum(nl -> length(nl.tgt), bc.near) && h.calls == sum(nl -> cld(length(nl.tgt), size(ws.G, 2)), bc.near)
    c = _device_counts(bc.fmm.tree, m, _leaf_rows(bc))
    @test c.fine > 0 && (c.gemms, c.same, c.fine, c.coarse, c.m2l) == built_device_counts(DeviceBoxCode(bc))
end

@testset "the near tables shared by the box codes of an order" begin
    g(x, y, z) = exp(-30 * ((x - 0.45)^2 + (y - 0.5)^2 + (z - 0.6)^2))
    K = Laplace3D()
    m = CubeKernelIndependent{3}(K; p=4)
    nt = near_tables(K, Val(3), 4)
    reps = deepcopy(nt.reps)
    same = true
    for n in (nothing, 4)
        tree, dens, _, _ = plan_tree_density(g, K, 4, n, 1e-2)
        a = _boxcode(m, tree, 4, dens, 1e-4, 1.0, 0; degree=n)
        b = _boxcode(m, tree, 4, dens, 1e-4, 1.0, 0; degree=n, tables=nt)
        same &= volume_potential(b) == volume_potential(a)
    end
    @test same
    @test nt.reps == reps                   # the shared tables as they were
    tree, dens, _, _ = plan_tree_density(g, K, 4, nothing, 1e-2)
    @test_throws ArgumentError _boxcode(m, tree, 4, dens, 1e-3, 1.0, 0; tables=near_tables(K, Val(3), 3))
end

@testset "the fits and the interpolation" begin
    rng = Xoshiro(3)
    # exact data: the coefficients, in absolute and in relative error
    A = rand(rng, 20, 3) .+ 0.1
    x = [1.5, 0.25, 2.0]
    @test _nnls(A, A * x) ≈ x rtol = 5e-15                  # measured 2.8e-16
    @test _fit(A, A * x) ≈ x rtol = 5e-15                   # measured 4.2e-16
    # a line whose least squares intercept is negative: through the origin instead, slope Σxy/Σx² = 27/30
    @test _nnls([1.0 1; 1 2; 1 3; 1 4], [0.5, 1.6, 2.7, 3.8]) ≈ [0, 0.9] atol = 1e-14   # measured 0
    # columns 10¹⁰ apart, the second's least squares coefficient negative: the first's alone (the host's near field
    # at order 10 on a Genoa node, its calls and r²·pairs; the coefficients were all dropped, unscaled)
    X = Float64[4 1.0e9; 23 1.3908e10; 8 1.0648e10; 28 3.1374e10; 36 5.5412e10; 47 9.7336e10]
    y = [0.0084, 0.0209, 0.00839, 0.0312, 0.0405, 0.0461]
    z = (X[:, 1] ./ y) \ ones(6)
    @test _fit(X, y) ≈ [z, 0] rtol = 2e-15                   # measured 2.0e-16
    @test _fit(X .* [1 1e-10], y) ≈ [z, 0] rtol = 2e-15      # measured 2.0e-16
    # against every support: the least residual of the nonnegative least squares solutions on each (none: y)
    nonneg = true; e = 0.0
    for _ in 1:20
        A = randn(rng, 12, 4)
        y = randn(rng, 12)
        best = minimum(1:15; init=norm(y)) do s
            S = [j for j in 1:4 if isodd(s >> (j - 1))]
            z = A[:, S] \ y
            all(>=(0), z) ? norm(A[:, S] * z - y) : Inf
        end
        x = _nnls(A, y)
        nonneg &= all(>=(0), x)
        e = max(e, abs(norm(A * x - y) - best) / best)
    end
    @test nonneg
    @test e < 1e-13                                          # measured 0: the same support, solved alike
    # a power law between the points is exact; the points themselves; held beyond them
    pw(x) = 3x^1.7
    xs = [2.0, 5.0, 9.0]
    @test _interpolate(xs, pw.(xs), 4.0) ≈ pw(4.0) rtol = 1e-13   # measured 0
    @test _interpolate(xs, pw.(xs), 5.0) == pw(5.0)
    @test _interpolate(xs, pw.(xs), 1.0) == pw(2.0) && _interpolate(xs, pw.(xs), 20.0) == pw(9.0)
    @test _interpolate([1.0, 100.0], [0.0, 1.0], 10.0) ≈ 0.5            # an end at zero: linear in log x
    @test _interpolate([1.0, 1.0, 4.0], [1.0, 3.0, 8.0], 2.0) ≈ 4.0      # the points at one x averaged
end
coefs(ps...) = Dict{String,Vector{Float64}}(ps...)
# a host's wisdom of two orders and both bases at p = 8, coefficients scaled by s
host_wisdom(threads, s) = BoxWisdom("host", threads, "Float64", "test", Dict("machine" => "test", "date" => "2026-12-08"), coefs(),
    [(6, nothing), (8, nothing), (6, 8), (8, 10)],
    [coefs("near" => [s * 1e-4, 4e-12], "dens" => [1e-6, 2e-8], "tables" => [0.05], "build" => [0.1]),
     coefs("near" => [2e-4, 3e-12], "dens" => [2e-6, 5e-8], "tables" => [0.2], "build" => [0.3]),
     coefs("near" => [5e-5, 6e-12], "dens" => [1e-6, 2e-7], "values" => [3e-6, 1e-7], "tables" => [0.05], "build" => [0.06]),
     coefs("near" => [9e-5, 5e-12], "dens" => [2e-6, 5e-7], "values" => [4e-6, 3e-7], "tables" => [0.2], "build" => [0.4])],
    [8], [coefs("s2m" => [1e-8, 2e-10], "l2t" => [2e-8, 3e-10], "m2m" => [1e-5, 1e-6], "down" => [3e-4, 2e-6, s * 4e-8])])

@testset "the stages' formulas, and a basis from the measured ones" begin
    w = host_wisdom(1, 1.0)
    c = (leaves=500, nonleaf=70, boxes3=560, m2l=50000, widest=512, pairs=12000, calls=20)
    s = _predicted_stages(w, 6, nothing, 8, c)
    @test s.near ≈ 1e-4 * 20 + 4e-12 * 216^2 * 12000
    @test s.dens ≈ 1e-6 + 2e-8 * 500 && s.values == 0
    @test s.up ≈ (1e-8 + 2e-10 * 216) * 500 + 1e-5 + 1e-6 * 70
    @test s.down ≈ 3e-4 + 2e-6 * 560 + 4e-8 * 50000
    @test s.far ≈ (2e-8 + 3e-10 * 216) * 500
    @test _predicted_time(w, 6, nothing, 8, c) ≈ sum(s)
    sd = _predicted_stages(w, 6, 8, 8, c)                       # 135 coefficients of total degree ≤ 8 at order 6
    @test _basis_rows(6, 8) == 135 && sd.values ≈ 3e-6 + 1e-7 * 500 && sd.up ≈ (1e-8 + 2e-10 * 135) * 500 + 1e-5 + 1e-6 * 70
    @test _predicted_build(w, 8, 10) ≈ 0.6
    @test _basis_costs(w, 6, 8) === w.basis[3]
    # order 7 (343 rows): near between the rows 256 (8, 10) and 512 (8, -); dens within the tensor bases, per q³;
    # the tables in the order
    b = _basis_costs(w, 7, nothing)
    @test b["near"][2] ≈ 5e-12 * (3e-12 / 5e-12)^(log(343 / 256) / log(2))
    @test b["dens"][2] ≈ 343 * (2e-8 / 216) * ((5e-8 / 512) / (2e-8 / 216))^(log(343 / 216) / log(512 / 216))
    @test b["tables"][1] ≈ 0.05 * 4^(log(7 / 6) / log(8 / 6))
    # order 7, degree 9 (190 rows): values within the total-degree bases, in rows·q³ (29160, 65170, 131072)
    @test _basis_rows(7, 9) == 190
    @test _basis_costs(w, 7, 9)["values"][1] ≈ 3e-6 * (4 / 3)^(log(65170 / 29160) / log(131072 / 29160))
    @test_throws ArgumentError _predicted_time(w, 6, nothing, 6, c)          # p not measured
    # a device's: io, the near field's launches and products, the passes
    d = BoxWisdom("MetalBackend", 0, "Float32", "", Dict{String,String}(), coefs("launch" => [3e-5]), [(6, nothing)],
                  [coefs("near" => [3e-13], "io" => [3e-4, 5e-8], "tables" => [0.05], "build" => [0.2])], [8],
                  [coefs("pass" => [1e-3, 6e-8])])
    sd = _predicted_stages(d, 6, nothing, 8, (leaves=500, m2l=50000, gemms=7, same=512, fine=300, coarse=280))
    @test sd.io ≈ 3e-4 + 5e-8 * 500 && sd.passes ≈ 1e-3 + 6e-8 * 50000
    @test sd.near ≈ 3 * 3e-5 * 7 + 3e-13 * 216^2 * (27 * 512 + 8 * (300 + 280))
    @test_throws ArgumentError _basis_costs(d, 6, 8)                         # no total-degree basis measured
    # Laplace's wisdom for the Stokeslet (C = 3): the near field at its 648 rows (held beyond the measured), io and the
    # leaf steps 3 times, the translations 9 times
    cd = (leaves=500, m2l=50000, gemms=7, same=512, fine=300, coarse=280)
    s3 = _predicted_stages(d, 6, nothing, 8, cd, 3)
    @test s3.io ≈ 3 * sd.io && s3.passes ≈ 1e-3 + 9 * 6e-8 * 50000
    @test s3.near ≈ 3 * 3e-5 * 7 + 3e-13 * 648^2 * (27 * 512 + 8 * (300 + 280))
    @test _predicted_time(d, 6, nothing, 8, cd, 3) ≈ sum(s3) && _predicted_build(d, 6, nothing, 3) ≈ 9 * 0.25
    s3 = _predicted_stages(w, 6, nothing, 8, c, 3)                          # the host's: near at 648 rows, held at 512's
    @test s3.near ≈ 2e-4 * 20 + 3e-12 * 648^2 * 12000 && s3.dens ≈ 3 * (1e-6 + 2e-8 * 500)
    @test s3.up ≈ 3 * (1e-8 + 2e-10 * 648) * 500 + 9 * (1e-5 + 1e-6 * 70) && s3.down ≈ 9 * (3e-4 + 2e-6 * 560 + 4e-8 * 50000)
    @test s3.far ≈ 3 * (2e-8 + 3e-10 * 648) * 500
    # a Stokeslet's own wisdom: its coefficients as they are, in the rows of its three components
    ds = BoxWisdom(d.backend, d.threads, d.eltype, d.blas, d.meta, d.shared, d.bases, d.basis, d.ps, d.perp, "Stokeslet3D")
    s3 = _predicted_stages(ds, 6, nothing, 8, cd)
    @test s3.io ≈ sd.io && s3.passes ≈ sd.passes && s3.near ≈ 3 * 3e-5 * 7 + 3e-13 * 648^2 * (27 * 512 + 8 * (300 + 280))
    @test _basis_costs(ds, 6, nothing) === ds.basis[1]
    # the black box's: per p and cutoff, piecewise linear in log c and held beyond (below the finest, its own); the
    # basis's costs the cube's; on a device its leaf steps in r·leaves; its operators in the build
    bbc(a) = coefs("pass" => [a * 1e-3, a * 6e-8, a * 1e-12], "build" => [a])
    db = FlexibleFMM._with_bb(d, [(6, 1e-3), (6, 1e-7), (8, 1e-5)], [bbc(1.0), bbc(4.0), bbc(9.0)])
    @test _bb_costs(db, 6, 1e-5)["pass"] ≈ 2 .* bbc(1.0)["pass"] && _bb_costs(db, 6, 1e-5)["build"] ≈ [2.0]
    @test _bb_costs(db, 6, 1e-9) == bbc(4.0) && _bb_costs(db, 6, 1e-2) == bbc(1.0) && _bb_costs(db, 8, 1e-3) == bbc(9.0)
    @test_throws ArgumentError _bb_costs(db, 7, 1e-5)
    sb = _predicted_stages(db, 6, nothing, 6, cd; cut=1e-3)
    @test sb.io == sd.io && sb.near == sd.near && sb.passes ≈ 1e-3 + 6e-8 * 50000 + 1e-12 * 216 * 500
    @test _predicted_stages(db, 6, nothing, 6, cd, 3; cut=1e-3).passes ≈ 1e-3 + 9 * 6e-8 * 50000 + 3 * 1e-12 * 648 * 500
    @test _predicted_build(db, 6, nothing; p=6, cut=1e-7) ≈ 0.25 + 4 && _predicted_build(db, 6, nothing) ≈ 0.25
    @test occursin("black box p 6 8", sprint(show, db))
end


@testset "the wisdom: the store under concurrent use, and on disk" begin
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        lock(() -> empty!(_WISDOM), _WISDOM_LOCK)
        # registrations and reads at once: a read finds nothing or one of the records whole
        ws = [host_wisdom(1, s) for s in (1.0, 1 / 3, Float64(π))]
        key = _wisdom_key(ws[1])
        seen = Vector{Any}(undef, 400)
        @sync for k in 1:400
            Threads.@spawn seen[k] = isodd(k) ? _register_wisdom!(ws[k%3+1]) : _wisdom(key)
        end
        @test all(v -> v === nothing || any(w -> v === w, ws), seen)
        @test any(w -> _wisdom(key) === w, ws)
        # on disk and back, to the bit
        _register_wisdom!(host_wisdom(2, sqrt(2)))
        dir = mktempdir()
        path = joinpath(dir, "wisdom.toml")
        @test export_boxcode_wisdom(path) == path
        recs = lock(() -> sort!(collect(values(_WISDOM)); by=_wisdom_key), _WISDOM_LOCK)
        lock(() -> empty!(_WISDOM), _WISDOM_LOCK)
        back = import_boxcode_wisdom(path)
        @test length(back) == 2
        @test all(getfield(a, f) == getfield(b, f) for (a, b) in zip(sort(back; by=_wisdom_key), recs) for f in fieldnames(BoxWisdom))
        @test all(r -> _wisdom(_wisdom_key(r)) !== nothing, recs)
        # a kernel's wisdom beside another's of the same machine, on disk with its kernel; a file without one is Laplace's
        h = host_wisdom(2, sqrt(2))
        st = BoxWisdom(h.backend, h.threads, h.eltype, h.blas, h.meta, h.shared, h.bases, h.basis, h.ps, h.perp, "Stokeslet3D")
        _register_wisdom!(st)
        @test _wisdom(_wisdom_key(st)) === st && _wisdom(_wisdom_key(h)) !== nothing && _wisdom_key(st)[1] == "Stokeslet3D"
        @test occursin("Stokeslet3D", sprint(show, st)) && !occursin("Laplace3D", sprint(show, h))
        export_boxcode_wisdom(path)
        @test count(w -> w.kernel == "Stokeslet3D", import_boxcode_wisdom(path)) == 1
        write(path, replace(read(path, String), r"kernel = \"\w+\"\n" => ""))
        @test !occursin("kernel", read(path, String)) && all(w -> w.kernel == "Laplace3D", FlexibleFMM._read_wisdom(path))
        @test all(w -> w.kernel == "Laplace3D", _DEFAULT_WISDOM)
        bad = BoxWisdom(h.backend, h.threads, h.eltype, h.blas, h.meta, h.shared, h.bases, h.basis, h.ps, h.perp, "Yukawa3D")
        @test_throws ArgumentError _register_wisdom!(bad)
        # what is not wisdom is refused
        bad = host_wisdom(1, 1.0)
        bad.perp[1]["down"][1] = -1.0
        @test_throws ArgumentError _register_wisdom!(bad)
        bad = host_wisdom(1, 1.0)
        delete!(bad.basis[3], "values")
        @test_throws ArgumentError _register_wisdom!(bad)
        # the black box's costs, on disk and back; refused where not wisdom
        hb = FlexibleFMM._with_bb(host_wisdom(3, 1.0), [(5, 2.5e-9), (5, 1e-3)],
                                  [coefs("s2m" => [1e-8, 2e-10], "l2t" => [2e-8, 3e-10], "m2m" => [1e-5, 1e-6],
                                         "down" => [3e-4, 2e-6, 4e-8], "build" => [b]) for b in (2.0, 1.0)])
        _register_wisdom!(hb)
        export_boxcode_wisdom(path)
        back = only(filter(w -> w.threads == 3, import_boxcode_wisdom(path)))
        @test back.bbs == hb.bbs && back.bbperp == hb.bbperp && back.perp == hb.perp
        @test isempty(only(filter(w -> w.threads == 2 && w.kernel == "Laplace3D", import_boxcode_wisdom(path))).bbs)
        bad = FlexibleFMM._with_bb(host_wisdom(1, 1.0), [(5, 0.0)], hb.bbperp[1:1])
        @test_throws ArgumentError _register_wisdom!(bad)
        bad = FlexibleFMM._with_bb(host_wisdom(1, 1.0), [(5, 1e-3)], [delete!(copy(hb.bbperp[1]), "build")])
        @test_throws ArgumentError _register_wisdom!(bad)
        write(path, "format = 2\n")
        @test_throws ArgumentError import_boxcode_wisdom(path)
        rm(dir; recursive=true)
        # the wisdom shipped: the host's and Metal's, every basis of the error model's tables and their p
        dw = FlexibleFMM._DEFAULT_WISDOM
        @test sort([(w.backend, w.eltype) for w in dw]) == [("MetalBackend", "Float32"), ("host", "Float64")]
        @test all(w -> Set(w.bases) ⊇ Set([(q, nothing) for q in (6:14..., 16)]) &&
                       w.ps == (w.eltype == "Float32" ? [4, 6, 8] : [4, 6, 8, 10, 12, 14]), dw)
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end

# The calibration's runs (their timings, and the wisdom they register) are in test/extended/boxcode_calibration.jl:
# each case is timed after full garbage collections, whose cost grows with what the earlier test files hold.
@testset "the calibration's arguments" begin
    @test_throws ArgumentError calibrate_boxcode(; eltype=Float32)
    @test_throws ArgumentError calibrate_boxcode(; kernel=Stokeslet2D())
    # the black box's: no cube's wisdom of this session to add it to, and a method neither the cube nor the black box
    @test_throws ArgumentError calibrate_boxcode(; kernel=Stokeslet3D(), device=identity, eltype=Float32, method=:bb)
    @test_throws ArgumentError calibrate_boxcode(; method=:fmm)
end

# the shipped wisdom of a backend under this session's key (as if this machine had been calibrated so)
session_copy(backend, device, eltype) =
    (w = only(filter(x -> x.backend == backend, _DEFAULT_WISDOM));
     BoxWisdom(_session_key(device, eltype)..., w.meta, w.shared, w.bases, w.basis, w.ps, w.perp))

@testset "the planner's pieces" begin
    # ĝ₆: the largest row sum of the order-6 self table, as `_boxcode` takes it
    nt = PLAN_NT_L6
    Ts = nt.reps[nt.class[self_colleague_slot(Val(3))]]
    @test maximum(abs, sum(view(Ts, 1:216, 1:216); dims=2)) ≈ _GHAT6 rtol = 2e-14      # measured 0
    # the Stokeslet's: a component's (`_boxcode`'s ĝ), 2/3 of Laplace's
    nt = PLAN_NT_S6
    Ts = nt.reps[nt.class[self_colleague_slot(Val(3))]]
    @test maximum(maximum(abs, sum(view(Ts, a+1:a+216, a+1:a+216); dims=2)) for a in (0, 216, 432)) ≈ _GHAT6_STOKES rtol = 2e-14   # measured 1.4e-15
    @test _GHAT6_STOKES ≈ 2 / 3 * _GHAT6 rtol = 3e-13      # measured 2.2e-14
    # the error model is calibrated exactly where `_modeled` says
    wrong = 0
    for K in (Laplace3D(), Stokeslet3D()), T in (Float64, Float32), q in 5:17, p in 2:16
        known = try
            _far(p, K) + _rho(T, q, p, K)
            true
        catch e
            e isa ArgumentError || rethrow()
            false
        end
        wrong += _modeled(T, q, p, K) != known
    end
    @test wrong == 0
    # the largest of a field: |u|, or the norm of its components
    U = [3.0 -1; 0 2; 4 0; 0 -2]                # two nodes, two components: (3, 4) and (0, 0); (-1, 0) and (2, -2)
    @test _field_max(U, 1) == 4 && _field_max(U, 2) ≈ 5
    # the rungs: per p, η* = (tol - floor)/κ and √10 and 10 times that; a p whose η* is below the largest over √10 left
    # out; of two within 10^(1/8), the tighter
    ts, use = _rungs(1e-6, 0.1, [0.0, 5e-7, 9e-7])
    @test use == [1, 2] && ts ≈ [5e-6, 1e-5, 5e-6 * sqrt(10), 1e-5 * sqrt(10), 5e-5, 1e-4]
    ts, use = _rungs(1e-6, 0.1, [0.0, 1e-8])
    @test use == [1, 2] && ts ≈ 9.9e-6 .* [1, sqrt(10), 10]
    @test _rungs(1e-6, 0.1, [1e-6, 2e-6]) == (Float64[], Int[])
    # the leaf budget: a tree of that many leaves, its counts in proportion, costs the given cost (the model is linear)
    w = host_wisdom(1, 1.0)
    c = (leaves=500, nonleaf=70, boxes3=560, m2l=50000, widest=512, pairs=12000, calls=20)
    @test all(((q, n, p, s),) -> (L = _leaf_budget(w, q, n, p, c, 5.0, s);
                                  L > 0 && _predicted_time(w, q, n, p, map(x -> x * L / c.leaves, c)) + _predicted_build(w, q, n) / s ≈ 5.0),
              ((6, nothing, 8, Inf), (8, 10, 8, 2.0), (7, 9, 8, 1.0)))
    @test _leaf_budget(w, 8, 10, 8, c, 0.5, 1.0) < 0           # the build alone (0.6 s) costs more
    # the session's key, and its wisdom: the session's own, else the shipped one of the backend and element type with a
    # warning, else none
    @test _session_key(nothing, Float64) == ("host", Threads.nthreads(), "Float64", _blas_name())
    @test _session_key(identity, Float32) == (CPU_BACKEND, Threads.nthreads(), "Float32", _blas_name())
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        lock(() -> empty!(_WISDOM), _WISDOM_LOCK)
        key = _session_key(nothing, Float64)
        pw = @test_logs (:warn, r"shipped") _plan_wisdom(key)
        @test pw[1] === only(filter(x -> x.backend == "host", _DEFAULT_WISDOM)) && pw[2]
        @test_throws ArgumentError _plan_wisdom(_session_key(identity, Float32))     # nothing shipped for the CPU
        mine = _register_wisdom!(session_copy("host", nothing, Float64))
        pw = @test_logs _plan_wisdom(key)
        @test pw[1] === mine && !pw[2]
        # the Stokeslet's: its own; else the session's Laplace wisdom; else the shipped Laplace wisdom; scaled, with a warning
        S = Stokeslet3D()
        pw = @test_logs (:warn, r"Laplace3D wisdom is used, scaled") _plan_wisdom(key, S)
        @test pw[1] === mine && !pw[2]
        lock(() -> empty!(_WISDOM), _WISDOM_LOCK)
        pw = @test_logs (:warn, r"shipped .* scaled") _plan_wisdom(key, S)
        @test pw[1] === only(filter(x -> x.backend == "host", _DEFAULT_WISDOM)) && pw[2]
        w = session_copy("host", nothing, Float64)
        own = _register_wisdom!(BoxWisdom(w.backend, w.threads, w.eltype, w.blas, w.meta, w.shared, w.bases, w.basis, w.ps,
                                          w.perp, "Stokeslet3D"))
        pw = @test_logs _plan_wisdom(key, S)
        @test pw[1] === own && !pw[2]
        @test_throws ArgumentError _plan_wisdom(key, Stokeslet2D())
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end

# The planner's promise (the error off the nodes within tol·S, S = ĝ₆·m ≤ scale) on the host at two orders (the
# second's refinement capped by the first's cost) and on the CPU's device in Float32, for Laplace; for the Stokeslet on
# the host, with this session's Laplace wisdom scaled. Its options, planning only, at order 6 with max|u| given (the
# probe's): what max|u| does, the bases, κ's quantile, the errors; the solves, at orders 6 and 8; the black box, planned
# alone within tol and among both methods; and BoxCode's `plan`, on the plan of the first. The plans at all orders at
# 1e-4 and 1e-6 (the black box's at 1e-6), the Stokeslet's on the device and orders 8 and 9 are in
# test/extended/boxcode_planner.jl.
@testset "the planner" begin
    nev = Threads.Atomic{Int}(0)
    f(x, y, z) = (Threads.atomic_add!(nev, 1); gauss_f(x, y, z))
    bb = (P3(0, 0, 0), 1.0)
    K = Laplace3D()
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        _register_wisdom!(session_copy("host", nothing, Float64))
        _register_wisdom!(session_copy("MetalBackend", identity, Float32))
        # the host: the promise, at orders 6 and 7; max|u| the probe's
        tol = 1e-4
        nev[] = 0
        pl = plan_boxcode(K, f; bbox=bb, tol=tol, orders=[6, 7])
        n_plan = nev[]
        @test pl.predicted.error <= tol && pl.candidates[1] == pl.predicted && issorted(pl.candidates; by=x -> x.cost)
        @test !pl.shipped && pl.device === nothing && length(unique((x.order, x.degree) for x in pl.candidates)) == length(pl.candidates)
        bc = BoxCode(pl)
        @test (bc.order, bc.degree, bc.fmm.method.p, length(bc.leaves)) == (pl.order, pl.degree, pl.p, pl.predicted.leaves)
        Y = offnode(bc)
        ubc = volume_potential(bc)
        @test maximum(abs, evaluate(bc, ubc, Y) .- gauss_u.(Y)) <= tol * bc.scale   # measured 0.15·tol·scale
        @test_throws ArgumentError DeviceBoxCode(pl)                                      # a host's plan
        # max|u|: the probe's, unless given; given as the probe's, the plan is the same and the probe's evaluations of
        # f are all it saves
        nev[] = 0
        probe = BoxCode(CubeKernelIndependent{3}(K; p=4), f; bbox=bb, tol=tol, order=6, refine_tol=1e-3)
        n_bc = nev[]
        @test pl.umax == 1.05 * maximum(abs, volume_potential(probe))
        nev[] = 0
        pu = plan_boxcode(K, f; bbox=bb, tol=tol, orders=[6, 7], umax=pl.umax)
        @test n_plan - nev[] == n_bc
        # (all but the build's refinement, timed)
        @test Base.structdiff(pu.predicted, (build=0,)) == Base.structdiff(pl.predicted, (build=0,))
        @test (pu.order, pu.degree, pu.p, pu.refine_tol) == (pl.order, pl.degree, pl.p, pl.refine_tol)
        umax = pl.umax
        # the CPU's device in Float32
        pd = plan_boxcode(K, f; bbox=bb, tol=tol, device=identity, eltype=Float32, orders=[6], umax=umax)
        @test pd.predicted.error <= tol && pd.eltype === Float32 && pd.p <= 8
        bd = BoxCode(pd)
        d = DeviceBoxCode(pd)
        @test d.nleaves == length(bd.leaves) && d.nq == _leaf_rows(bd)
        u32 = similar(bd.density, Float32)
        volume_potential!(u32, d, Float32.(bd.density))
        Y = offnode(bd)
        @test maximum(abs, evaluate(bd, Float64.(u32), Y) .- gauss_u.(Y)) <= tol * bd.scale   # measured 0.26·tol·scale
        # Float32's floor: refused below it, before any tree at that tol
        @test_throws ArgumentError plan_boxcode(K, f; bbox=bb, tol=1e-6, device=identity, eltype=Float32, umax=umax)
        # the Stokeslet, of the flow of that Gaussian, max|u| given in closed form (√2/σ·e^(-1/2), at |x - c| = σ/√2),
        # with this session's wisdom of Laplace scaled: the promise (the norm of the error) and the model's bound, on
        # the plan's tree with the order's tables (as BoxCode(ps) builds it)
        S = Stokeslet3D()
        fs(x, y, z) = flow_f(P3(x, y, z), PLAN_C, PLAN_σ2, 0.7)
        tols = 1e-3
        ps = @test_logs (:warn, r"Laplace3D wisdom is used, scaled") plan_boxcode(S, fs; bbox=bb, tol=tols, orders=[6],
                                                                               umax=1.05 * sqrt(2 / PLAN_σ2) * exp(-1 / 2))
        @test ps.predicted.error <= tols && ps.kernel === S && ps.wisdom.kernel == "Laplace3D" && ps.order == 6
        @test occursin("(scaled)", sprint(show, MIME("text/plain"), ps))
        tree, dens, mass, η = plan_tree_density(fs, S, 6, ps.degree, ps.refine_tol)
        bs = _boxcode(CubeKernelIndependent{3}(S; p=ps.p), tree, 6, dens, tols, mass, 0; degree=ps.degree, tables=PLAN_NT_S6)
        @test bs.ncomp == 3 && length(bs.leaves) == ps.predicted.leaves && η == ps.predicted.η
        U = volume_potential(bs)
        Y = offnode(bs)
        E = maximum(norm, evaluate(bs, U, Y) .- flow_u.(Y, Ref(PLAN_C), PLAN_σ2))
        @test E <= tols * bs.scale                                  # measured 0.12·tol·scale
        @test E <= bs.scale * _predicted_error(6, ps.degree, η, ps.p, _field_max(U, 3) / bs.scale, Float64; kernel=S)   # measured 0.14
        # a larger max|u| raises the far field's floor: p rises, and past p's reach the tol is refused
        p5 = plan_boxcode(K, f; bbox=bb, tol=1e-5, orders=[6], umax=umax)
        @test plan_boxcode(K, f; bbox=bb, tol=1e-5, orders=[6], umax=100 * umax).p > p5.p
        @test_throws ArgumentError plan_boxcode(K, f; bbox=bb, tol=1e-7, orders=[6], umax=1e6 * umax)
        # the family asked for; κ's 90% quantile: a looser tree, within tol at that κ
        pt = plan_boxcode(K, f; bbox=bb, tol=1e-5, orders=[6], basis=:tensor, umax=umax)
        pg = plan_boxcode(K, f; bbox=bb, tol=1e-5, orders=[6], basis=:degree, umax=umax)
        @test (pt.order, pt.degree) == (6, nothing) && pg.order == 6 && pg.degree in 7:9
        @test all(x -> x.degree === nothing, pt.candidates) && all(x -> x.degree !== nothing, pg.candidates)
        pa = plan_boxcode(K, f; bbox=bb, tol=1e-5, orders=[6], basis=:tensor, aggressive=true, umax=umax)
        @test pa.refine_tol > pt.refine_tol && pa.aggressive
        x = pa.predicted
        @test x.error ≈ _predicted_error(6, nothing, x.η, x.p, x.umax_over_S, Float64; aggressive=true) && x.error <= 1e-5
        # solves: a wisdom whose builds cost nothing at order 6 and 1000 s at 16 (interpolated in the order between),
        # an application 1 ms a leaf in any basis; for one solve order 6, for many the fewest leaves
        cheap = BoxWisdom(_session_key(nothing, Float64)..., Dict{String,String}(), coefs(),
                          [(6, nothing), (16, nothing), (6, 8), (16, 18)],
                          [coefs("near" => [0.0, 0.0], "dens" => [0.0, 1e-3], "tables" => [t], "build" => [0.0],
                                 (n === nothing ? () : ("values" => [0.0, 0.0],))...) for (t, n) in ((0.0, nothing), (1e3, nothing), (0.0, 8), (1e3, 18))],
                          [4, 6, 8, 10, 12, 14],
                          [coefs("s2m" => [0.0, 0.0], "l2t" => [0.0, 0.0], "m2m" => [0.0, 0.0], "down" => [0.0, 0.0, 0.0]) for _ in 1:6])
        _register_wisdom!(cheap)
        p1 = plan_boxcode(K, f; bbox=bb, tol=1e-6, solves=1, orders=[6, 8], umax=umax)
        pinf = plan_boxcode(K, f; bbox=bb, tol=1e-6, orders=[6, 8], umax=umax)
        @test p1.order == 6 && pinf.order == 8 && pinf.predicted.leaves < p1.predicted.leaves
        @test pinf.predicted.time <= 1e-3 * pinf.predicted.leaves * (1 + 1e-12) && pinf.predicted.cost == pinf.predicted.time
        _register_wisdom!(session_copy("host", nothing, Float64))
        # the black box: refused without its costs, and for a method neither; with them (here the cube's at the even p
        # above, its build 0.5 s, at the cutoffs 1e-3 and 1e-10), planned alone within tol off the nodes at the
        # planner's cutoff, its compression a share of tol; among both methods by default, the cube's by `methods`. At
        # 1e-6: test/extended/boxcode_planner.jl
        @test_throws ArgumentError plan_boxcode(K, f; bbox=bb, tol=tol, methods=[:bb], umax=umax)
        @test_throws ArgumentError plan_boxcode(K, f; bbox=bb, tol=tol, methods=[:fmm], umax=umax)
        w = session_copy("host", nothing, Float64)
        bbs = [(p, c) for p in 4:12 for c in (1e-3, 1e-10)]
        _register_wisdom!(FlexibleFMM._with_bb(w, bbs, [merge(copy(FlexibleFMM._p_costs(w, 2cld(p, 2))), coefs("build" => [0.5]))
                                                        for (p, _) in bbs]))
        pb = plan_boxcode(K, f; bbox=bb, tol=tol, methods=[:bb], orders=[6, 7], umax=umax)
        x = pb.predicted
        @test pb.method === :bb && x.error <= tol && all(c -> c.method === :bb, pb.candidates)
        @test any(θ -> pb.cut ≈ _bb_plan_cut(tol, x.umax_over_S, K, θ), _BB_PLAN_SHARES) && x.cut == pb.cut
        @test x.error ≈ _predicted_error(pb.order, pb.degree, x.η, pb.p, x.umax_over_S, Float64; kernel=K, method=:bb, cut=pb.cut)
        @test any(θ -> 2.0 * pb.cut * x.umax_over_S ≈ θ * tol, _BB_PLAN_SHARES)
        bcb = BoxCode(pb)
        @test bcb.fmm.method isa BlackBox && bcb.fmm.method.floor == pb.cut && FlexibleFMM.order(bcb.fmm.method) == pb.p
        @test (bcb.order, bcb.degree, length(bcb.leaves)) == (pb.order, pb.degree, x.leaves)
        @test occursin("black box", sprint(show, pb))
        Yb = offnode(bcb)
        @test maximum(abs, evaluate(bcb, volume_potential(bcb), Yb) .- gauss_u.(Yb)) <= tol * bcb.scale   # measured 0.23·tol·scale
        pboth = plan_boxcode(K, f; bbox=bb, tol=1e-6, orders=[6, 7], umax=umax)
        @test Set(c.method for c in pboth.candidates) == Set([:cube, :bb])
        @test pboth.predicted.cost <= minimum(c -> c.cost, pboth.candidates) * (1 + 1e-12)
        @test all(c -> c.method === :cube, plan_boxcode(K, f; bbox=bb, tol=1e-6, methods=[:cube], orders=[6, 7], umax=umax).candidates)
        _register_wisdom!(session_copy("host", nothing, Float64))
        # BoxCode's `plan`: :estimate is BoxCode of plan_boxcode, a plan is built as planned (`pl`'s, as `bc`)
        a = BoxCode(K, f; bbox=bb, tol=tol, plan=:estimate, orders=[6, 7], umax=umax)
        b = BoxCode(K, f; bbox=bb, plan=pl)
        @test a.fmm.tree.cell == b.fmm.tree.cell == bc.fmm.tree.cell && a.density == b.density == bc.density &&
              (a.order, a.degree) == (b.order, b.degree) == (pl.order, pl.degree)
        @test volume_potential(a) ≈ ubc rtol = 1e-13                                     # measured 0
        @test_throws ArgumentError BoxCode(K, f; bbox=bb, tol=1e-6, plan=pl)           # another tol
        @test_throws ArgumentError BoxCode(K, (x, y, z) -> 1.0, bbox=bb, plan=pl)      # another density
        @test_throws ArgumentError BoxCode(K, f; bbox=bb, plan=pl, max_level=10)       # the plan's own
        @test all(kw -> throws_argument_error(() -> BoxCode(K, f; bbox=bb, tol=1e-5, plan=:estimate, kw...)),
                  ((order=8,), (degree=10,), (refine_tol=1e-4,), (nodes=:chebyshev,), (method=CubeKernelIndependent{3},), (device=identity,)))
        @test_throws ArgumentError BoxCode(K, f; bbox=bb, tol=1e-5, plan=:measure)
        # what the planner is not calibrated for, or not asked properly
        @test all(((k, kw),) -> throws_argument_error(() -> plan_boxcode(k, f; bbox=bb, tol=1e-5, kw...)),
                  ((Stokeslet3D(), (;)), (Stokeslet3D(Float32), (;)), (Stokeslet2D(), (;)), (Laplace3D(Float32), (;)),
                   (fastmath(K), (;)), (K, (basis=:chebyshev,)),
                   (K, (solves=0,)), (K, (umax=-1.0,)), (K, (eltype=Float32,)), (K, (orders=[15],)),
                   (K, (device=identity, eltype=Float16)), (K, (orders=Int[],))))
        @test occursin("order 7", sprint(show, pl))
        @test occursin("wisdom", sprint(show, MIME("text/plain"), pl))
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end
