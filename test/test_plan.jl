# The planner (src/volume/plan.jl, calibrate.jl). Its error model: the tables, and the prediction of the error off the
# nodes against an exact solution, in Float64 and in Float32. Its cost model: the work counted on the tree alone
# against the built box codes, the shared tables, the fits and the interpolation against exact solutions, the stages'
# formulas, the wisdom's store under concurrent use and on disk, and the calibration's run on the CPU. The planner: its
# pieces against exact values, its promise against the exact solution (host, and the CPU's device in Float32), its
# choices on wisdom made by hand, and BoxCode's `plan`.
using FlexibleFMM: _predicted_error, _kappa, _far, _rho, _delivered, _ladder, _PLAN_KAPPA, _PLAN_FAR, _PLAN_RHO32,
    leaf_tensor_nodes, center, width, _host_counts, _device_counts, _leaf_rows, _near_len, _fine_len, _boxcode,
    near_tables, _nnls, _fit, _interpolate, BoxWisdom, _basis_costs, _basis_rows, _family_size, _predicted_stages,
    _predicted_time, _predicted_build, _register_wisdom!, _wisdom, _wisdom_key, _read_wisdom, _WISDOM, _WISDOM_LOCK,
    _blas_name, _GHAT6, _modeled, _rungs, _leaf_budget, _session_key, _plan_wisdom, _DEFAULT_WISDOM, self_colleague_slot,
    _PLAN_KAPPA_STOKES, _PLAN_FAR_STOKES, _PLAN_RHO32_STOKES, _GHAT6_STOKES, _field_max, _sample!, DensityRule, _refine,
    _bb_costs, _bb_plan_cut, _BB_PLAN_SHARES, _PLAN_FAR_BB, _PLAN_FAR_BB_STOKES
using Random: Xoshiro

# A Stokes flow of the Gaussian ψ = exp(-|x - c|²/σ²): u = ∇ψ × e, the Stokeslet potential of f = ∇(-Δψ) × e + ∇p for
# the pressure p = b·exp(-|x - c|²/σ²) (u and p decay, and are below 1e-16 on the walls of the unit box at σ² = 1/160)
const E3 = normalize(P3(1, 2, -1))
flow_u(x, c, σ2) = (d = x - c; -2 / σ2 * exp(-sum(abs2, d) / σ2) * cross(d, E3))
function flow_f(x, c, σ2, b)
    d = x - c; r2 = sum(abs2, d); g = exp(-r2 / σ2)
    return -g * (20 / σ2^2 - 8r2 / σ2^3) * cross(d, E3) - 2b / σ2 * g * d
end
# a box code's tree, densities and mass at refine_tol t, without its tables (`BoxCode(m, f; …)`)
function tree_density(f, K, q, degree, t)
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

@testset "the prediction against an exact solution" begin
    # u = exp(-|x - c|²/σ²) at the center of the unit box, σ² = 1/160, and f = -Δu; u is below 1e-16 on the walls,
    # so u is the free-space potential of f
    σ2 = 1 / 160
    c = P3(0.5, 0.5, 0.5)
    u(x) = exp(-sum(abs2, x - c) / σ2)
    f(x, y, z) = (r2 = sum(abs2, P3(x, y, z) - c); (6 / σ2 - 4r2 / σ2^2) * exp(-r2 / σ2))
    bb = (P3(0, 0, 0), 1.0)
    # off the nodes: per leaf q³ first-kind Chebyshev points and 8 random ones, through the leaf's interpolant
    function offnode(bc)
        tree = bc.fmm.tree
        rng = Xoshiro(1)
        ref = vcat(leaf_tensor_nodes(Val(3), bc.order; nodes=:chebyshev), [P3(2rand(rng, 3) .- 1) for _ in 1:8])
        return vec([center(tree, l) + (width(tree, tree.level[l]) / 2) * t for t in ref, l in bc.leaves])
    end
    # each tree of the ladder, the far field with a share (p = 4) and without (p = 8): the error within the prediction
    for q in (6, 8), n in (nothing, q + 2)
        lad = _ladder(f, Float64, bb..., q, -1, (1e-3, 1e-5), (n,))
        for r in lad.rungs, p in (4, 8)
            bc = BoxCode(CubeKernelIndependent{3}(Laplace3D(); p=p), f; bbox=bb, tol=1e-6, order=q, degree=n, refine_tol=r.refine_tol)
            U = volume_potential(bc)
            Y = offnode(bc)
            E = maximum(abs, evaluate(bc, U, Y) .- u.(Y))
            @test E <= bc.scale * _predicted_error(q, n, r.η, p, maximum(abs, U) / bc.scale, Float64)
        end
    end
    # Float32 (the device box code on the host's arrays): its deviation from Float64 off the nodes within ρ·max|u|
    for q in (6, 10)
        bc = BoxCode(CubeKernelIndependent{3}(Laplace3D(); p=8), f; bbox=bb, tol=1e-5, order=q)
        d = DeviceBoxCode(bc; eltype=Float32)
        u32 = similar(bc.density, Float32)
        volume_potential!(u32, d, Float32.(bc.density))
        U = volume_potential(bc)
        Y = offnode(bc)
        @test maximum(abs, evaluate(bc, Float64.(u32) - U, Y)) <= _rho(Float32, q, 8) * maximum(abs, U)
    end
    # the Stokeslet's, of the flow of that Gaussian (the norm of the error), its trees refined on f's three components;
    # the tables of the order shared
    S = Stokeslet3D()
    fs(x, y, z) = flow_f(P3(x, y, z), c, σ2, 0.7)
    us(x) = flow_u(x, c, σ2)
    for q in (6, 8)
        nt = near_tables(S, Val(3), q)
        for n in (nothing, q + 2), t in (1e-3, 1e-5)
            tree, dens, mass, η = tree_density(fs, S, q, n, t)
            for p in (4, 8)
                bc = _boxcode(CubeKernelIndependent{3}(S; p=p), tree, q, dens, 1e-6, mass, 0; degree=n, tables=nt)
                U = volume_potential(bc)
                Y = offnode(bc)
                E = maximum(norm, evaluate(bc, U, Y) .- us.(Y))
                @test E <= bc.scale * _predicted_error(q, n, η, p, _field_max(U, 3) / bc.scale, Float64; kernel=S)
                if p == 8 && t == 1e-3
                    d = DeviceBoxCode(bc; eltype=Float32)
                    u32 = similar(bc.density, Float32)
                    volume_potential!(u32, d, Float32.(bc.density))
                    @test maximum(norm, evaluate(bc, Float64.(u32) - U, Y)) <= _rho(Float32, q, 8, S) * _field_max(U, 3)
                end
            end
        end
    end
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

@testset "the work counted on the tree" begin
    g(x, y, z) = exp(-40 * ((x - 0.4)^2 + (y - 0.55)^2 + (z - 0.5)^2)) + 0.5 * exp(-300 * ((x - 0.7)^2 + (y - 0.3)^2 + (z - 0.6)^2))
    # uniform and adaptive trees, both bases, p from 4 to 14; the device's levels merged or not, its near lists in
    # chunks of 64 leaves
    for (q, n, tol, p) in ((6, nothing, 1e-3, 4), (6, nothing, 1e-6, 8), (8, 10, 1e-6, 6), (6, 7, 1e-5, 14))
        m = CubeKernelIndependent{3}(Laplace3D(); p=p)
        bc = BoxCode(m, g; bbox=(zero(P3), 1.0), tol=tol, order=q, degree=n)
        tree = bc.fmm.tree
        rows = _leaf_rows(bc)
        h = _host_counts(tree, m, rows)
        ws = BoxWorkspace(bc)
        @test h.leaves == length(bc.leaves)
        @test h.pairs == sum(nl -> length(nl.tgt), bc.near)
        @test h.calls == sum(nl -> cld(length(nl.tgt), size(ws.G, 2)), bc.near)
        for (mg, ch) in ((true, nothing), (false, nothing), (true, 64))
            d = ch === nothing ? DeviceBoxCode(bc; eltype=Float32, merge_levels=mg) : DeviceBoxCode(bc; eltype=Float32, near_chunk=ch)
            c = ch === nothing ? _device_counts(tree, m, rows) : _device_counts(tree, m, rows; near_chunk=ch)
            @test (c.gemms, c.same, c.fine, c.coarse, c.m2l) == built_device_counts(d)
            @test c.leaves == h.leaves && c.m2l == h.m2l
        end
    end
    # the Stokeslet: the rows of its three components
    gs(x, y, z) = P3(g(x, y, z), g(y, z, x), -g(z, x, y))
    m = CubeKernelIndependent{3}(Stokeslet3D(); p=4)
    bc = BoxCode(m, gs; bbox=(zero(P3), 1.0), tol=1e-3, order=6, degree=8)
    rows = _leaf_rows(bc)
    @test rows == 3 * _basis_rows(6, 8)
    h = _host_counts(bc.fmm.tree, m, rows)
    ws = BoxWorkspace(bc)
    @test h.pairs == sum(nl -> length(nl.tgt), bc.near) && h.calls == sum(nl -> cld(length(nl.tgt), size(ws.G, 2)), bc.near)
    c = _device_counts(bc.fmm.tree, m, rows)
    @test (c.gemms, c.same, c.fine, c.coarse, c.m2l) == built_device_counts(DeviceBoxCode(bc; eltype=Float32))
    # two dimensions: on the host every table a class of its own
    f2(x, y) = exp(-60 * ((x - 0.3)^2 + (y - 0.6)^2))
    bc = BoxCode(Laplace2D(), f2; bbox=(P2(0, 0), 1.0), tol=1e-8, order=8)
    m = bc.fmm.method
    h = _host_counts(bc.fmm.tree, m, _leaf_rows(bc))
    ws = BoxWorkspace(bc)
    @test h.pairs == sum(nl -> length(nl.tgt), bc.near) && h.calls == sum(nl -> cld(length(nl.tgt), size(ws.G, 2)), bc.near)
    c = _device_counts(bc.fmm.tree, m, _leaf_rows(bc))
    @test c.fine > 0 && (c.gemms, c.same, c.fine, c.coarse, c.m2l) == built_device_counts(DeviceBoxCode(bc))
end

@testset "the near tables shared by the box codes of an order" begin
    g(x, y, z) = exp(-30 * ((x - 0.45)^2 + (y - 0.5)^2 + (z - 0.6)^2))
    m = CubeKernelIndependent{3}(Laplace3D(); p=6)
    for n in (nothing, 8)
        bc = BoxCode(m, g; bbox=(zero(P3), 1.0), tol=1e-4, order=6, degree=n)
        nt = near_tables(Laplace3D(), Val(3), 6)
        reps = deepcopy(nt.reps)
        a = _boxcode(m, bc.fmm.tree, 6, bc.density, 1e-4, 1.0, 0; degree=n)
        b = _boxcode(m, bc.fmm.tree, 6, bc.density, 1e-4, 1.0, 0; degree=n, tables=nt)
        @test volume_potential(b) == volume_potential(a)
        @test nt.reps == reps                   # the shared tables as they were
    end
    bc = BoxCode(m, g; bbox=(zero(P3), 1.0), tol=1e-3, order=8)
    @test_throws ArgumentError _boxcode(m, bc.fmm.tree, 8, bc.density, 1e-3, 1.0, 0; tables=near_tables(Laplace3D(), Val(3), 6))
end

@testset "the fits and the interpolation" begin
    rng = Xoshiro(3)
    # exact data: the coefficients, in absolute and in relative error
    A = rand(rng, 20, 3) .+ 0.1
    x = [1.5, 0.25, 2.0]
    @test _nnls(A, A * x) ≈ x rtol = 1e-12
    @test _fit(A, A * x) ≈ x rtol = 1e-12
    # a line whose least squares intercept is negative: through the origin instead, slope Σxy/Σx² = 27/30
    @test _nnls([1.0 1; 1 2; 1 3; 1 4], [0.5, 1.6, 2.7, 3.8]) ≈ [0, 0.9] atol = 1e-14
    # columns 10¹⁰ apart, the second's least squares coefficient negative: the first's alone (the host's near field
    # at order 10 on a Genoa node, its calls and r²·pairs; the coefficients were all dropped, unscaled)
    X = Float64[4 1.0e9; 23 1.3908e10; 8 1.0648e10; 28 3.1374e10; 36 5.5412e10; 47 9.7336e10]
    y = [0.0084, 0.0209, 0.00839, 0.0312, 0.0405, 0.0461]
    z = (X[:, 1] ./ y) \ ones(6)
    @test _fit(X, y) ≈ [z, 0] rtol = 1e-12
    @test _fit(X .* [1 1e-10], y) ≈ [z, 0] rtol = 1e-12
    # against every support: the least residual of the nonnegative least squares solutions on each (none: y)
    for _ in 1:20
        A = randn(rng, 12, 4)
        y = randn(rng, 12)
        best = minimum(1:15; init=norm(y)) do s
            S = [j for j in 1:4 if isodd(s >> (j - 1))]
            z = A[:, S] \ y
            all(>=(0), z) ? norm(A[:, S] * z - y) : Inf
        end
        x = _nnls(A, y)
        @test all(>=(0), x)
        @test norm(A * x - y) ≈ best rtol = 1e-10
    end
    # a power law between the points is exact; the points themselves; held beyond them
    pw(x) = 3x^1.7
    xs = [2.0, 5.0, 9.0]
    @test _interpolate(xs, pw.(xs), 4.0) ≈ pw(4.0) rtol = 1e-13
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
        for (a, b) in zip(sort(back; by=_wisdom_key), recs), f in fieldnames(BoxWisdom)
            @test getfield(a, f) == getfield(b, f)
        end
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
        for w in dw
            @test Set(w.bases) ⊇ Set([(q, nothing) for q in (6:14..., 16)])
            @test w.ps == (w.eltype == "Float32" ? [4, 6, 8] : [4, 6, 8, 10, 12, 14])
        end
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end

@testset "the calibration on the CPU" begin
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        tree = FlexibleFMM._calibration_trees().trees[2]
        m = CubeKernelIndependent{3}(Laplace3D(); p=4)
        for dev in (nothing, identity)
            w = calibrate_boxcode(; device=dev, orders=(6,), degrees=((6, 8),), ps=(4,), rounds=1, mintime=0, budget=1 << 16)
            @test w.backend == (dev === nothing ? "host" : "CPU") && w.threads == Threads.nthreads() && w.blas == _blas_name()
            @test w.eltype == "Float64" && w.bases == [(6, nothing), (6, 8)] && w.ps == [4]
            @test _wisdom(_wisdom_key(w)) === w            # every coefficient finite and nonnegative (registered)
            for b in w.bases
                rows = _basis_rows(b...)
                c = dev === nothing ? _host_counts(tree, m, rows) : _device_counts(tree, m, rows)
                @test 0 < _predicted_time(w, b..., 4, c) < Inf && 0 < _predicted_build(w, b...) < Inf
            end
        end
        @test_throws ArgumentError calibrate_boxcode(; eltype=Float32)
        # the Stokeslet's: its own wisdom, beside Laplace's
        ms = CubeKernelIndependent{3}(Stokeslet3D(); p=4)
        for dev in (nothing, identity)
            w = calibrate_boxcode(; kernel=Stokeslet3D(), device=dev, orders=(6,), degrees=((6, 8),), ps=(4,), rounds=1,
                                  mintime=0, budget=1 << 16)
            @test w.kernel == "Stokeslet3D" && w.bases == [(6, nothing), (6, 8)] && _wisdom(_wisdom_key(w)) === w
            @test _wisdom(("Laplace3D", _wisdom_key(w)[2:end]...)) !== nothing
            for b in w.bases
                rows = 3 * _basis_rows(b...)
                c = dev === nothing ? _host_counts(tree, ms, rows) : _device_counts(tree, ms, rows)
                @test 0 < _predicted_time(w, b..., 4, c) < Inf && 0 < _predicted_build(w, b...) < Inf
            end
        end
        @test_throws ArgumentError calibrate_boxcode(; kernel=Stokeslet2D())
        # the black box's, added to the session's wisdom (its cube's kept), its own cutoff an entry; the cube's again
        # keeps them
        for dev in (nothing, identity)
            w0 = _wisdom(("Laplace3D", FlexibleFMM._session_key(dev, Float64)...))
            w = calibrate_boxcode(; device=dev, method=:bb, bbps=(4,), cuts=(1e-3, 1e-14), rounds=1, mintime=0, budget=1 << 16)
            @test w.bases == w0.bases && w.perp == w0.perp && _wisdom(_wisdom_key(w)) === w
            @test length(w.bbs) == 2 && w.bbs[1] == (4, 1e-3) && 0 < w.bbs[2][2] < 1e-3 && w.bbs[2][1] == 4
            mb = BlackBox(Laplace3D(); p=4)
            c = dev === nothing ? _host_counts(tree, mb, 216) : _device_counts(tree, mb, 216)
            @test 0 < _predicted_time(w, 6, nothing, 4, c; cut=1e-4) < Inf && _predicted_build(w, 6, nothing; p=4, cut=1e-4) > _predicted_build(w, 6, nothing)
            w2 = calibrate_boxcode(; device=dev, orders=(6,), degrees=((6, 8),), ps=(4,), rounds=1, mintime=0, budget=1 << 16)
            @test w2.bbs == w.bbs && w2.bbperp == w.bbperp
            # another p added, the first p's entries kept; the first p measured again, its entries replaced
            w3 = calibrate_boxcode(; device=dev, method=:bb, bbps=(5,), cuts=(1e-3,), rounds=1, mintime=0, budget=1 << 16)
            @test first.(w3.bbs) == [4, 4, 5, 5] && w3.bbs[1:2] == w.bbs && w3.bbperp[1:2] == w.bbperp
            w4 = calibrate_boxcode(; device=dev, method=:bb, bbps=(4,), cuts=(1e-3,), rounds=1, mintime=0, budget=1 << 16)
            @test first.(w4.bbs) == [4, 4, 5, 5] && w4.bbs[3:4] == w3.bbs[3:4] && w4.bbperp[3:4] == w3.bbperp[3:4]
        end
        @test_throws ArgumentError calibrate_boxcode(; kernel=Stokeslet3D(), device=identity, eltype=Float32, method=:bb)
        @test_throws ArgumentError calibrate_boxcode(; method=:fmm)
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end

# the shipped wisdom of a backend under this session's key (as if this machine had been calibrated so)
session_copy(backend, device, eltype) =
    (w = only(filter(x -> x.backend == backend, _DEFAULT_WISDOM));
     BoxWisdom(_session_key(device, eltype)..., w.meta, w.shared, w.bases, w.basis, w.ps, w.perp))

@testset "the planner's pieces" begin
    # ĝ₆: the largest row sum of the order-6 self table, as `_boxcode` takes it
    nt = near_tables(Laplace3D(), Val(3), 6)
    Ts = nt.reps[nt.class[self_colleague_slot(Val(3))]]
    @test maximum(abs, sum(view(Ts, 1:216, 1:216); dims=2)) ≈ _GHAT6 rtol = 1e-13
    # the Stokeslet's: a component's (`_boxcode`'s ĝ), 2/3 of Laplace's
    nt = near_tables(Stokeslet3D(), Val(3), 6)
    Ts = nt.reps[nt.class[self_colleague_slot(Val(3))]]
    @test maximum(maximum(abs, sum(view(Ts, a+1:a+216, a+1:a+216); dims=2)) for a in (0, 216, 432)) ≈ _GHAT6_STOKES rtol = 1e-13
    @test _GHAT6_STOKES ≈ 2 / 3 * _GHAT6 rtol = 1e-10
    # the error model is calibrated exactly where `_modeled` says
    for K in (Laplace3D(), Stokeslet3D()), T in (Float64, Float32), q in 5:17, p in 2:16
        known = try
            _far(p, K) + _rho(T, q, p, K)
            true
        catch e
            e isa ArgumentError || rethrow()
            false
        end
        @test _modeled(T, q, p, K) == known
    end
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
    for (q, n, p, s) in ((6, nothing, 8, Inf), (8, 10, 8, 2.0), (7, 9, 8, 1.0))
        L = _leaf_budget(w, q, n, p, c, 5.0, s)
        @test L > 0 && _predicted_time(w, q, n, p, map(x -> x * L / c.leaves, c)) + _predicted_build(w, q, n) / s ≈ 5.0
    end
    @test _leaf_budget(w, 8, 10, 8, c, 0.5, 1.0) < 0           # the build alone (0.6 s) costs more
    # the session's key, and its wisdom: the session's own, else the shipped one of the backend and element type with a
    # warning, else none
    @test _session_key(nothing, Float64) == ("host", Threads.nthreads(), "Float64", _blas_name())
    @test _session_key(identity, Float32) == ("CPU", Threads.nthreads(), "Float32", _blas_name())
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

@testset "the planner" begin
    # the Gaussian of the prediction's test: u = exp(-|x - c|²/σ²), f = -Δu
    σ2 = 1 / 160
    c = P3(0.5, 0.5, 0.5)
    u(x) = exp(-sum(abs2, x - c) / σ2)
    nev = Threads.Atomic{Int}(0)
    f(x, y, z) = (Threads.atomic_add!(nev, 1); r2 = sum(abs2, P3(x, y, z) - c); (6 / σ2 - 4r2 / σ2^2) * exp(-r2 / σ2))
    bb = (P3(0, 0, 0), 1.0)
    K = Laplace3D()
    function offnode(bc)
        tree = bc.fmm.tree
        rng = Xoshiro(1)
        ref = vcat(leaf_tensor_nodes(Val(3), bc.order; nodes=:chebyshev), [P3(2rand(rng, 3) .- 1) for _ in 1:8])
        return vec([center(tree, l) + (width(tree, tree.level[l]) / 2) * t for t in ref, l in bc.leaves])
    end
    saved = lock(() -> copy(_WISDOM), _WISDOM_LOCK)
    try
        _register_wisdom!(session_copy("host", nothing, Float64))
        _register_wisdom!(session_copy("MetalBackend", identity, Float32))
        # the promise: the error off the nodes within tol·S, S = ĝ₆·m ≤ scale; on the host every order and basis, on
        # the CPU's device in Float32
        for tol in (1e-4, 1e-6)
            pl = plan_boxcode(K, f; bbox=bb, tol=tol)
            @test pl.predicted.error <= tol && pl.candidates[1] == pl.predicted && issorted(pl.candidates; by=x -> x.cost)
            @test !pl.shipped && pl.device === nothing && length(unique((x.order, x.degree) for x in pl.candidates)) == length(pl.candidates)
            bc = BoxCode(pl)
            @test (bc.order, bc.degree, bc.fmm.method.p, length(bc.leaves)) == (pl.order, pl.degree, pl.p, pl.predicted.leaves)
            Y = offnode(bc)
            @test maximum(abs, evaluate(bc, volume_potential(bc), Y) .- u.(Y)) <= tol * bc.scale
        end
        tol = 1e-4
        pl = plan_boxcode(K, f; bbox=bb, tol=tol, device=identity, eltype=Float32)
        @test pl.predicted.error <= tol && pl.eltype === Float32 && pl.p <= 8
        bc = BoxCode(pl)
        d = DeviceBoxCode(pl)
        @test d.nleaves == length(bc.leaves) && d.nq == FlexibleFMM._leaf_rows(bc)
        u32 = similar(bc.density, Float32)
        volume_potential!(u32, d, Float32.(bc.density))
        Y = offnode(bc)
        @test maximum(abs, evaluate(bc, Float64.(u32), Y) .- u.(Y)) <= tol * bc.scale
        @test_throws ArgumentError DeviceBoxCode(plan_boxcode(K, f; bbox=bb, tol=tol, orders=[8]))   # a host's plan
        # the Stokeslet, of the flow of that Gaussian, with this session's wisdom of Laplace scaled: the promise (the norm
        # of the error) on the host and on the CPU's device in Float32
        S = Stokeslet3D()
        fs(x, y, z) = flow_f(P3(x, y, z), c, σ2, 0.7)
        for (tols, dev, T) in ((1e-5, nothing, Float64), (1e-3, identity, Float32))
            ps = plan_boxcode(S, fs; bbox=bb, tol=tols, device=dev, eltype=T, orders=[6, 8])
            @test ps.predicted.error <= tols && ps.kernel === S && ps.wisdom.kernel == "Laplace3D" && ps.order in (6, 8)
            @test occursin("(scaled)", sprint(show, MIME("text/plain"), ps))
            bs = BoxCode(ps)
            @test bs.ncomp == 3 && (bs.order, bs.degree, bs.fmm.method.p, length(bs.leaves)) == (ps.order, ps.degree, ps.p, ps.predicted.leaves)
            U = if dev === nothing
                volume_potential(bs)
            else
                ds = DeviceBoxCode(ps)
                u32 = similar(bs.density, Float32)
                volume_potential!(u32, ds, Float32.(bs.density))
                Float64.(u32)
            end
            Y = offnode(bs)
            @test maximum(norm, evaluate(bs, U, Y) .- flow_u.(Y, Ref(c), σ2)) <= tols * bs.scale
        end
        # Float32's floor: refused below it, before any tree at that tol
        @test_throws ArgumentError plan_boxcode(K, f; bbox=bb, tol=1e-6, device=identity, eltype=Float32)
        # max|u|: the probe's, unless given; given as the probe's, the plan is the same and the probe's evaluations of
        # f are all it saves
        nev[] = 0
        pl = plan_boxcode(K, f; bbox=bb, tol=tol, orders=[8])
        n_probe = nev[]
        nev[] = 0
        probe = BoxCode(CubeKernelIndependent{3}(K; p=4), f; bbox=bb, tol=tol, order=6, refine_tol=1e-3)
        n_bc = nev[]
        @test pl.umax == 1.05 * maximum(abs, volume_potential(probe))
        nev[] = 0
        pu = plan_boxcode(K, f; bbox=bb, tol=tol, orders=[8], umax=pl.umax)
        @test n_probe - nev[] == n_bc
        # (all but the build's refinement, timed)
        @test Base.structdiff(pu.predicted, (build=0,)) == Base.structdiff(pl.predicted, (build=0,))
        @test (pu.order, pu.degree, pu.p, pu.refine_tol) == (pl.order, pl.degree, pl.p, pl.refine_tol)
        # a larger max|u| raises the far field's floor: p rises, and past p's reach the tol is refused
        @test plan_boxcode(K, f; bbox=bb, tol=1e-6, orders=[8], umax=100 * pl.umax).p > plan_boxcode(K, f; bbox=bb, tol=1e-6, orders=[8], umax=pl.umax).p
        @test_throws ArgumentError plan_boxcode(K, f; bbox=bb, tol=1e-7, umax=1e6 * pl.umax)
        # the family and the orders asked for; κ's 90% quantile: a looser tree, within tol at that κ
        pt = plan_boxcode(K, f; bbox=bb, tol=1e-6, orders=[8], basis=:tensor)
        pd = plan_boxcode(K, f; bbox=bb, tol=1e-6, orders=[8], basis=:degree)
        @test (pt.order, pt.degree) == (8, nothing) && pd.order == 8 && pd.degree in 9:11
        @test all(x -> x.degree === nothing, pt.candidates) && all(x -> x.degree !== nothing, pd.candidates)
        pa = plan_boxcode(K, f; bbox=bb, tol=1e-6, orders=[8], basis=:tensor, aggressive=true)
        @test pa.refine_tol > pt.refine_tol && pa.aggressive
        x = pa.predicted
        @test x.error ≈ _predicted_error(8, nothing, x.η, x.p, x.umax_over_S, Float64; aggressive=true) && x.error <= 1e-6
        # solves: a wisdom whose builds cost nothing at order 6 and 1000 s at 16 (interpolated in the order between),
        # an application 1 ms a leaf in any basis; for one solve order 6, for many the fewest leaves
        cheap = BoxWisdom(_session_key(nothing, Float64)..., Dict{String,String}(), coefs(),
                          [(6, nothing), (16, nothing), (6, 8), (16, 18)],
                          [coefs("near" => [0.0, 0.0], "dens" => [0.0, 1e-3], "tables" => [t], "build" => [0.0],
                                 (n === nothing ? () : ("values" => [0.0, 0.0],))...) for (t, n) in ((0.0, nothing), (1e3, nothing), (0.0, 8), (1e3, 18))],
                          [4, 6, 8, 10, 12, 14],
                          [coefs("s2m" => [0.0, 0.0], "l2t" => [0.0, 0.0], "m2m" => [0.0, 0.0], "down" => [0.0, 0.0, 0.0]) for _ in 1:6])
        _register_wisdom!(cheap)
        p1 = plan_boxcode(K, f; bbox=bb, tol=1e-6, solves=1)
        pinf = plan_boxcode(K, f; bbox=bb, tol=1e-6)
        @test p1.order == 6 && pinf.order > 6 && pinf.predicted.leaves < p1.predicted.leaves
        @test pinf.predicted.time <= 1e-3 * pinf.predicted.leaves * (1 + 1e-12) && pinf.predicted.cost == pinf.predicted.time
        _register_wisdom!(session_copy("host", nothing, Float64))
        # the black box: refused without its costs; with them (here the cube's at the even p above, its build 0.5 s,
        # at the cutoffs 1e-3 and 1e-10), planned alone within tol off the nodes at the planner's cutoff, its
        # compression a share of tol; among both methods by default, the cube's by `methods`
        @test_throws ArgumentError plan_boxcode(K, f; bbox=bb, tol=1e-6, methods=[:bb])
        @test_throws ArgumentError plan_boxcode(K, f; bbox=bb, tol=1e-6, methods=[:fmm])
        w = session_copy("host", nothing, Float64)
        bbs = [(p, c) for p in 4:12 for c in (1e-3, 1e-10)]
        _register_wisdom!(FlexibleFMM._with_bb(w, bbs, [merge(copy(FlexibleFMM._p_costs(w, 2cld(p, 2))), coefs("build" => [0.5]))
                                                        for (p, _) in bbs]))
        for tol in (1e-4, 1e-6)
            pb = plan_boxcode(K, f; bbox=bb, tol=tol, methods=[:bb])
            x = pb.predicted
            @test pb.method === :bb && x.error <= tol && all(c -> c.method === :bb, pb.candidates)
            @test any(θ -> pb.cut ≈ _bb_plan_cut(tol, x.umax_over_S, K, θ), _BB_PLAN_SHARES) && x.cut == pb.cut
            @test x.error ≈ _predicted_error(pb.order, pb.degree, x.η, pb.p, x.umax_over_S, Float64; kernel=K, method=:bb, cut=pb.cut)
            @test any(θ -> 2.0 * pb.cut * x.umax_over_S ≈ θ * tol, _BB_PLAN_SHARES)
            bc = BoxCode(pb)
            @test bc.fmm.method isa BlackBox && bc.fmm.method.floor == pb.cut && FlexibleFMM.order(bc.fmm.method) == pb.p
            @test (bc.order, bc.degree, length(bc.leaves)) == (pb.order, pb.degree, x.leaves)
            @test occursin("black box", sprint(show, pb))
            Y = offnode(bc)
            @test maximum(abs, evaluate(bc, volume_potential(bc), Y) .- u.(Y)) <= tol * bc.scale
        end
        pboth = plan_boxcode(K, f; bbox=bb, tol=1e-6)
        @test Set(c.method for c in pboth.candidates) == Set([:cube, :bb])
        @test pboth.predicted.cost <= minimum(c -> c.cost, pboth.candidates) * (1 + 1e-12)
        @test all(c -> c.method === :cube, plan_boxcode(K, f; bbox=bb, tol=1e-6, methods=[:cube]).candidates)
        _register_wisdom!(session_copy("host", nothing, Float64))
        # BoxCode's `plan`: :estimate is BoxCode of plan_boxcode, a plan is built as planned
        ps = plan_boxcode(K, f; bbox=bb, tol=1e-5, orders=[8, 9])
        a = BoxCode(K, f; bbox=bb, tol=1e-5, plan=:estimate, orders=[8, 9])
        b = BoxCode(ps)
        @test a.fmm.tree.cell == b.fmm.tree.cell && a.density == b.density && (a.order, a.degree) == (b.order, b.degree)
        @test volume_potential(a) ≈ volume_potential(b) rtol = 1e-13
        @test BoxCode(K, f; bbox=bb, plan=ps).fmm.tree.cell == b.fmm.tree.cell
        @test BoxCode(K, f; bbox=bb, tol=1e-5, plan=ps).density == b.density
        @test_throws ArgumentError BoxCode(K, f; bbox=bb, tol=1e-6, plan=ps)           # another tol
        @test_throws ArgumentError BoxCode(K, (x, y, z) -> 1.0, bbox=bb, plan=ps)      # another density
        @test_throws ArgumentError BoxCode(K, f; bbox=bb, plan=ps, max_level=10)       # the plan's own
        for kw in ((order=8,), (degree=10,), (refine_tol=1e-4,), (nodes=:chebyshev,), (method=CubeKernelIndependent{3},),
                   (device=identity,))
            @test_throws ArgumentError BoxCode(K, f; bbox=bb, tol=1e-5, plan=:estimate, kw...)
        end
        @test_throws ArgumentError BoxCode(K, f; bbox=bb, tol=1e-5, plan=:measure)
        # what the planner is not calibrated for, or not asked properly
        for (k, kw) in ((Stokeslet3D(), (;)), (Stokeslet3D(Float32), (;)), (Stokeslet2D(), (;)), (Laplace3D(Float32), (;)),
                        (fastmath(K), (;)), (K, (basis=:chebyshev,)),
                        (K, (solves=0,)), (K, (umax=-1.0,)), (K, (eltype=Float32,)), (K, (orders=[15],)),
                        (K, (device=identity, eltype=Float16)), (K, (orders=Int[],)))
            @test_throws ArgumentError plan_boxcode(k, f; bbox=bb, tol=1e-5, kw...)
        end
        @test occursin("order 8", sprint(show, ps)) || occursin("order 9", sprint(show, ps))
        @test occursin("wisdom", sprint(show, MIME("text/plain"), ps))
    finally
        lock(() -> (empty!(_WISDOM); merge!(_WISDOM, saved)), _WISDOM_LOCK)
    end
end
