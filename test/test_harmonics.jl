# The analytic Laplace method: the Hobson solid harmonics and their identities, the
# Schmidt-normalised real storage, the operators on all 316 offsets, convergence in p,
# rescaling, the symmetry classes, the accumulation one order at a time, and the FMM
# end to end:
#   R7  p = 16, dense: charges, and charges with dipoles; potential and gradient
#   R8  p = 16, low rank (tol > 0), on R7's points against R7's state
#   R9  Float32
# Dual positions and complex densities take the same generic bodies (`_accumulate!`,
# the class GEMMs) as the Stokes harmonics' dual run (test_harmonics_stokes.jl) and the
# cube's complex runs, and are not repeated here.
using FlexibleFMM: SphericalHarmonics, regular_hobson, irregular_hobson, cidx, tidx, scaling_factors,
    harmonic_tables, _fold_regular, complex_coefficients, real_coefficients, real_operator,
    level_operators, order, rescale, multipole_field, nlevels, LowRankM2L, M2LOperator, workspace_rows, apply!,
    harmonic_symmetry_classes, d4h_group, harmonic_canonical_offset, _d4h_factors, check_harmonic_classes,
    PermutedM2L, _harmonic_m2l, permute, permute_t, m2l_level!, AbstractMethod, LevelOperators,
    InteractionList, upward_pass!, downward_pass!, expansion_eltype, _fold_chain, _accumulate_order!,
    _accumulate!, _zero_order!

rng = Xoshiro(21)
const KH = Laplace3D()
charge_dipoles_h(rng, K, n) = [(randn(rng), Dipole(randn(rng, P3))) for _ in 1:n]

@testset "Hobson solid harmonics" begin
    x = P3(0.3, -0.5, 0.4); r = norm(x); p = 7
    Y = regular_hobson(x, p); Θ = irregular_hobson(x, p)
    xy = complex(x[1], x[2])
    @test Y[cidx(0, 0)] == 1 && Y[cidx(1, 0)] ≈ x[3] && Y[cidx(1, 1)] ≈ -xy / 2 && Y[cidx(2, 2)] ≈ xy^2 / 8
    @test Y[cidx(2, 0)] ≈ (3x[3]^2 - r^2) / 4 && Y[cidx(2, 1)] ≈ -x[3] * xy / 2
    @test Θ[cidx(0, 0)] ≈ 1 / r && Θ[cidx(1, 0)] ≈ x[3] / r^3 && Θ[cidx(1, 1)] ≈ -xy / r^3
    nm = [(n, m) for n in 0:p for m in -n:n]
    e = maximum(abs(Θ[cidx(n, m)] - factorial(n - abs(m)) * factorial(n + abs(m)) * Y[cidx(n, m)] / r^(2n + 1)) / abs(Θ[cidx(n, m)])
                for (n, m) in nm)
    @test e < 2.5e-14                                                      # measured 2.5e-15
    @test all(Y[cidx(n, -m)] == (-1)^m * conj(Y[cidx(n, m)]) && Θ[cidx(n, -m)] == (-1)^m * conj(Θ[cidx(n, m)])
              for n in 0:p for m in 1:n)
    # harmonic, by automatic differentiation of the real and imaginary parts
    e = maximum(begin
                    H = ForwardDiff.hessian(t -> part(f(t, p)[cidx(n, m)]), x)
                    abs(tr(H)) / (1 + maximum(abs, H))
                end for n in 0:p for m in 0:n for part in (real, imag) for f in (regular_hobson, irregular_hobson))
    @test e < 5e-15                                                        # measured 4.5e-16
    # the generating identity 1/|x − y| = Σ conj Υ(y) Θ(x), |y| < |x|
    y = P3(0.1, 0.05, -0.08)
    Yy = regular_hobson(y, 30); Θx = irregular_hobson(x, 30)
    e = abs(sum(conj(Yy[k]) * Θx[k] for k in 1:31^2) - 1 / norm(x - y)) * norm(x - y)
    @test e < 1.2e-14                                                      # measured 1.2e-15
    # the regular addition theorem
    a = P3(0.2, 0.1, -0.3); b = P3(-0.1, 0.4, 0.2)
    Ya, Yb, Yab = regular_hobson(a, p), regular_hobson(b, p), regular_hobson(a + b, p)
    e = maximum(abs(sum(Ya[cidx(k, l)] * Yb[cidx(n - k, m - l)] for k in 0:n for l in -k:k if abs(m - l) <= n - k) - Yab[cidx(n, m)])
                for (n, m) in nm)
    @test e < 1.4e-16                                                      # measured 1.4e-17
    # the irregular translation theorem Θ_n^m(a + b) = Σ (−1)^k conj Υ_k^l(b) Θ_{n+k}^{m+l}(a), |b| < |a|
    a = P3(1.5, -0.8, 1.1); b = P3(0.1, 0.2, -0.15); q = 40
    Θa = irregular_hobson(a, q); Yb = regular_hobson(b, q); Θab = irregular_hobson(a + b, 3)
    e = maximum(abs(sum((-1)^k * conj(Yb[cidx(k, l)]) * Θa[cidx(n + k, m + l)] for k in 0:q-n for l in -k:k) - Θab[cidx(n, m)]) /
                abs(Θab[cidx(n, m)]) for n in 0:3 for m in -n:n)
    @test e < 3e-14                                                        # measured 3.0e-15
    # the derivative identities
    at(k, m) = abs(m) <= k ? Y[cidx(k, m)] : 0.0im
    e = maximum(begin
                    g = ForwardDiff.gradient(t -> real(regular_hobson(t, p)[cidx(n, m)]), x) +
                        im * ForwardDiff.gradient(t -> imag(regular_hobson(t, p)[cidx(n, m)]), x)
                    max(abs(g[3] - at(n - 1, m)), abs(g[1] - im * g[2] + at(n - 1, m - 1)), abs(g[1] + im * g[2] - at(n - 1, m + 1)))
                end for n in 1:p for m in -n:n)
    @test e < 6e-16                                                        # measured 5.6e-17
end

@testset "Schmidt recurrences and real storage" begin
    p = 9
    tb = harmonic_tables(p, Float64); s = scaling_factors(p)
    x = P3(0.25, -0.4, 0.35)
    Y = regular_hobson(x, p)
    vals = zeros(ComplexF64, (p + 1)^2)
    _fold_regular(nothing, x, p, tb) do _, n, m, vr, vi
        vals[cidx(n, m)] = complex(vr, vi)
        nothing
    end
    e = maximum(abs(vals[cidx(n, m)] - s[cidx(n, m)] * Y[cidx(n, m)]) / abs(s[cidx(n, m)] * Y[cidx(n, m)]) for n in 0:p for m in 0:n)
    @test e < 2.2e-13                                                      # measured 2.2e-14
    @test all(abs(vals[cidx(n, m)]) <= norm(x)^n * (1 + 1e-12) for n in 0:p for m in 0:n)    # |Υ̃| ≤ r^n
    v = randn(rng, (p + 1)^2)
    @test real_coefficients(complex_coefficients(v, p), p) == v
    c = complex_coefficients(v, p)
    @test all(c[cidx(n, -m)] == (-1)^m * conj(c[cidx(n, m)]) for n in 0:p for m in 1:n)
    # a complex operator commuting with the conjugate symmetry (a phase per m) and its real matrix
    A = Diagonal([cis(0.3m) * (1 + 0.1n) for n in 0:p for m in -n:n])
    @test real_operator(Matrix(A), p) * v ≈ real_coefficients(A * c, p)
end

@testset "operators on all 316 offsets, p = 16" begin
    m = SphericalHarmonics(KH; p=16)
    @test order(m) == 16
    @test_throws ArgumentError SphericalHarmonics(KH; p=0)
    check_m2l_all_offsets(rng, m, 0.5, 1e-5)                               # measured 9.7e-7
    check_m2l_all_offsets(rng, m, 0.5, 3.8e-4; density=charge_dipoles_h)        # measured 3.8e-5
    check_m2m(rng, m, 0.5, 2.5e-7; density=charge_dipoles_h)               # measured 2.5e-8
    check_l2l(rng, m, 0.5, 5.6e-10; density=charge_dipoles_h)              # measured 5.6e-11
    check_allocation_free(rng, m, 0.5; m2l=false)             # the per-offset apply! permutes with buffers
end

@testset "convergence in p" begin
    ps = (6, 10, 14, 18)
    e = [maximum(m2l_errors(rng, SphericalHarmonics(KH; p=p), 0.5)) for p in ps]
    @test e[1] > 5e[2] > 5e[3] > 5e[4]
    @test e[4] < 1e-4
end

@testset "rescale" begin
    m = SphericalHarmonics(KH; p=8)
    ref = level_operators(m, 0.5)
    o2 = level_operators(m, 2.0)
    r2 = rescale(ref, m, 2.0)
    @test r2.M2M === ref.M2M && r2.L2L === ref.L2L
    @test r2.m2l_scale ≈ 0.25 && r2.extra.scale ≈ o2.extra.scale
    @test o2.M2M ≈ ref.M2M && o2.L2L ≈ ref.L2L
    @test o2.M2L[7].op.A ≈ r2.M2L[7].op.A * r2.m2l_scale
    @test o2.M2L[7].idx_t == r2.M2L[7].idx_t && o2.extra.sc.reps == r2.extra.sc.reps
end

# R7: N = 1500 points that force ghosts and level restriction; references at 200 of
# them and at 200 targets
const BOXH = (P3(0, 0, 0), 1.0)
mH16 = SphericalHarmonics(KH; p=16)
NH = 1500
ptsH = mixed_points3(rng, NH)
idxH = 1:(NH ÷ 200):NH
tgH = uniform_points3(rng, 200)
τH = randn(rng, NH)
fH = stH = nothing                                                                 # R7's, for R8

@testset "FMM end to end (R7)" begin
    global fH = FMM(mH16, ptsH; ppl=40, bbox=BOXH)
    global stH = build_expansions(fH, ptsH, τH)
    f, st = fH, stH
    @test nlevels(f) >= 5 && any(f.tree.ghost)
    es = mrd(evaluate_at_sources(f, st)[idxH], direct_self_at(KH, ptsH, τH, idxH))
    et = mrd(evaluate(f, st, tgH), direct(KH, ptsH, τH, tgH))
    eg = mrd(evaluate(f, st, tgH; output=Gradient()), direct(KH, ptsH, τH, tgH; output=Gradient()))
    τd = charge_dipoles_h(rng, KH, NH)
    std = build_expansions(f, ptsH, τd)
    esd = mrd(evaluate_at_sources(f, std)[idxH], direct_self_at(KH, ptsH, τd, idxH))
    etd = mrd(evaluate(f, std, tgH), direct(KH, ptsH, τd, tgH))
    egd = mrd(evaluate(f, std, tgH; output=Gradient()), direct(KH, ptsH, τd, tgH; output=Gradient()))
    @test es < 8e-8 && et < 3e-7 && eg < 1.5e-6                            # measured 7.8e-9, 2.9e-8, 1.5e-7
    @test esd < 7.4e-7 && etd < 8.4e-7 && egd < 1.3e-6                     # measured 7.4e-8, 8.4e-8, 1.3e-7
    @test_throws ArgumentError build_expansions(f, ptsH, [randn(rng, P3) for _ in 1:NH])
    @test_throws ArgumentError evaluate(f, st, tgH; output=Pressure())
end

@testset "low-rank translations (R8)" begin
    A = randn(rng, 30, 30)
    F = svd(A); r = 12
    op = LowRankM2L{Float64}(F.U[:, 1:r] .* transpose(F.S[1:r]), F.Vt[1:r, :])
    Ar = F.U[:, 1:r] * Diagonal(F.S[1:r]) * F.Vt[1:r, :]
    x = randn(rng, 30); X = randn(rng, 30, 7)
    @test apply!(zeros(30), op, x) ≈ Ar * x
    @test apply!(zeros(30, 7), op, X, 2.0) ≈ 2Ar * X
    work = zeros(20, 9); out = zeros(30, 7)
    @test apply!(out, op, X, 1.5, work) ≈ 1.5Ar * X
    @test @allocated(apply!(out, op, X, 1.5, work)) == 0
    @test apply!(zeros(30), op, x, 1.0, zeros(15)) ≈ Ar * x
    @test workspace_rows(op) == r && workspace_rows(M2LOperator(A)) == 0 && size(op) == (30, 30)
    @test apply!(zeros(30, 7), M2LOperator(A), X, 1.0, work) ≈ A * X
    @test_throws ArgumentError SphericalHarmonics(KH; p=16, tol=1.5)
    # the method with tol: the FMM's compressed operators (their one build, about 3 s, at
    # the root width 1), their ranks, each class representative against the dense one,
    # rescaling, and the driver against R7's dense state
    m = SphericalHarmonics(KH; p=16, tol=1e-7)
    @test m isa SphericalHarmonics{<:Laplace3D,Float64,LowRankM2L{Float64}}
    @test mH16 isa SphericalHarmonics{<:Laplace3D,Float64,M2LOperator{Float64}}
    f = FMM(m, ptsH; ppl=40, bbox=BOXH)
    ops = f.ops[1]
    ranks = [workspace_rows(o) for o in ops.M2L]
    @test maximum(ranks) < 289 && minimum(ranks) < 60
    # the truncation drops the singular values below tol·σ₁, so each representative's
    # 2-norm error is below tol relative to the dense one's norm
    dense = ops_at(mH16, 1.0)
    e = maximum(opnorm(ops.extra.reps[c].U * ops.extra.reps[c].Vt - dense.extra.reps[c].A) / opnorm(dense.extra.reps[c].A)
                for c in 1:34)
    @test e < 1e-7                                                         # measured 9.8e-8
    r2 = rescale(ops, m, 2.0)
    @test r2.M2L[5] === ops.M2L[5] && r2.m2l_scale ≈ 0.5
    st = build_expansions(f, ptsH, τH)
    @test any(k -> k isa Tuple && k[1] == :task_workspaces && k[4] > 0, keys(st.scratch))   # the low-rank work of the tasks
    u = evaluate(f, st, tgH)
    e1 = mrd(u, evaluate(fH, stH, tgH))
    build_expansions!(st, f, ptsH, τH)                       # the workspace is reused
    e2 = mrd(evaluate(f, st, tgH), u)
    @test e1 < 3.3e-10 && e2 < 1e-15                                       # measured 3.3e-11, 0
    mf = SphericalHarmonics(Laplace3D(Float32); p=6, tol=1f-5)
    @test level_operators(mf, 0.5f0).M2L[1] isa PermutedM2L{LowRankM2L{Float32}}
end

@testset "Float32 (R9)" begin
    Kf = Laplace3D(Float32)
    N = 1000
    pts = uniform_points3(rng, N); τ = randn(rng, N)
    ptsf = [SVector{3,Float32}(x) for x in pts]; τf = Float32.(τ)
    f = FMM(SphericalHarmonics(Kf; p=12), ptsf; ppl=20, bbox=(SVector{3,Float32}(0, 0, 0), 1f0))
    @test nlevels(f) >= 4
    st = build_expansions(f, ptsf, τf)
    @test eltype(st.multipoles) == Float32
    u = evaluate_at_sources(f, st)
    @test eltype(u) == Float32
    idx = 1:5:N
    e = mrd(u[idx], direct_self_at(KH, P3.(ptsf), Float64.(τf), idx))
    @test e < 1.6e-5                                                       # measured 1.6e-6
end

@testset "symmetry classes of the harmonic basis" begin
    G = d4h_group()
    @test length(G) == 16 && allunique([(R.perm, R.sign) for R in G])
    @test harmonic_canonical_offset(SVector(-1, 3, -2)) == SVector(3, 1, 2)
    # the factorisation R = Rot_z(kπ/2) ∘ Refl_y ∘ Refl_z reproduces the element
    rot(k) = ([1 0; 0 1], [0 -1; 1 0], [-1 0; 0 -1], [0 1; -1 0])[k+1]
    @test all(G) do R
        k, εy, εz = _d4h_factors(R)
        M = [rot(k) * [1 0; 0 (εy ? -1 : 1)] zeros(Int, 2); 0 0 (εz ? -1 : 1)]
        x = SVector(2, 5, 7)
        R(x) == SVector{3}(M * Vector(x))
    end
    sc = harmonic_symmetry_classes(6)
    @test length(sc.reps) == 34 && length(sc.class) == 316
    @test sort([count(==(c), sc.class) for c in 1:34]) == sort(vcat(fill(16, 9), fill(8, 19), fill(4, 4), fill(2, 2)))
    # the permutations within (n, m): Pᵀ undoes P on each side, and the two sides agree up to transposition
    @test all((1, 50, 200, 316)) do f
        Ps = zeros(49, 49); Pt = zeros(49, 49)
        for i in 1:49
            Ps[sc.idx[f][i], i] = sc.sgn[f][i]; Pt[sc.idx_t[f][i], i] = sc.sgn_t[f][i]
        end
        sort(sc.idx[f]) == 1:49 && sort(sc.idx_t[f]) == 1:49 && Ps' * Ps ≈ I && Pt' * Pt ≈ I
    end
    # every dense operator from its class representative
    e = max(check_harmonic_classes(6), check_harmonic_classes(16))
    @test e < 1e-13                                                        # measured 0
    # the permuted operator applies like the dense one
    p = 10
    s = scaling_factors(2p); A = zeros(ComplexF64, 121, 121)
    ops = level_operators(SphericalHarmonics(KH; p=p), 1.0)
    e = 0.0
    for f in (7, 123, 316)
        o = ops.extra.offs[f]
        D = _harmonic_m2l(o, p, KH.c, s, A)
        x = randn(rng, 121); X = randn(rng, 121, 3)
        e = max(e, norm(apply!(zeros(121), ops.M2L[f], x) - D * x) / norm(D * x),
                norm(apply!(zeros(121, 3), ops.M2L[f], X, 2.0) - 2D * X) / norm(2D * X))
    end
    @test e < 1e-14                                                        # measured 0
    @test length(ops.extra.reps) == 34 && ops.M2L[1].op === ops.extra.reps[ops.extra.sc.class[1]]
    # the class-wise level translation equals the generic per-offset one, dense and low rank
    N = 1000
    pts = mixed_points3(rng, N); τ = randn(rng, N)
    e = 0.0
    for m in (SphericalHarmonics(KH; p=8), SphericalHarmonics(KH; p=8, tol=1e-9))
        f = FMM(m, pts; ppl=20, bbox=BOXH)
        @test nlevels(f) >= 5
        st = build_expansions(f, pts, τ)
        st2 = FMMState(f, Float64, Float64, Float64)
        st2.sources[1] .= st.sources[1]; st2.τ[1] .= st.τ[1]
        upward_pass!(st2, f)
        @test st2.multipoles ≈ st.multipoles
        for l in 3:nlevels(f)
            lr = f.tree.level_range[l]
            pL1 = zeros(81, length(lr)); pL2 = zeros(81, length(lr))
            m2l_level!(pL1, m, f.ops[l], st.multipoles, f.tree.ilists[l], first(lr) - 1, st)
            invoke(m2l_level!, Tuple{AbstractMatrix,AbstractMethod,LevelOperators,AbstractMatrix,InteractionList,Int,FMMState},
                   pL2, m, f.ops[l], st.multipoles, f.tree.ilists[l], first(lr) - 1, st2)
            e = max(e, maximum(abs, pL1 .- pL2) / maximum(abs, pL2))
        end
    end
    @test e < 1e-14                                          # the GEMM shapes differ: roundoff only (measured 8.0e-16)
end

@testset "one order at a time" begin
    p = 9
    tb = harmonic_tables(p, Float64)
    x = P3(0.3, -0.4, 0.25)
    full = zeros(ComplexF64, (p + 1)^2)
    _fold_regular(nothing, x, p, tb) do _, n, m, vr, vi
        full[cidx(n, m)] = complex(vr, vi); nothing
    end
    e = 0.0
    seen = Tuple{Int,Int}[]
    for m in 0:p
        _fold_chain(nothing, x, m, p, tb) do _, n, mm, vr, vi
            push!(seen, (n, mm))
            e = max(e, abs(complex(vr, vi) - full[cidx(n, mm)]) / max(abs(full[cidx(n, mm)]), floatmin()))
            nothing
        end
    end
    @test seen == [(n, m) for m in 0:p for n in m:p]                       # each entry of order m >= 0 once, up the chain
    # the per-order accumulation equals the full one for charges, dipoles and tuples
    for τ in (1.7, Dipole(P3(0.5, -1.2, 0.8)), (0.6, Dipole(P3(-0.3, 0.9, 1.1))))
        a = zeros((p + 1)^2); _accumulate!(a, x, p, tb, τ)
        b = fill(NaN, (p + 1)^2)
        for m in 0:p
            _zero_order!(b, p, m)
            _accumulate_order!(b, x, p, tb, τ, m)
        end
        e = max(e, maximum(abs, b .- a) / maximum(abs, a))
    end
    @test e < 1e-14                                                        # measured 0
end
