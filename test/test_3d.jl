# Three dimensions: the 3D kernels (Laplace, Helmholtz, Yukawa, and Stokes in
# JellySim's conventions), a 3D tree and its interaction lists, the operators of the
# cube method and of the black box over all 316 far offsets, the FMM end to end
# against direct sums at a few hundred points, analytic sphere solutions and the
# Stokes front end. One end-to-end run per method and kernel, each carrying the
# densities and outputs that select code:
#   R1  cube, Laplace (the tight run): charges (potential at sources and targets,
#       gradient), charges with dipoles; tiny trees; the charged sphere
#   R2  cube, Helmholtz: complex operators, built per level
#   R3  cube, Stokes: (stokeslet, stresslet, doublet); velocity, pressure, gradient;
#       the Stokes spheres; the front end
#   R4  black box, Laplace, p = 5, exact translations by class: charges with dipoles
#   R5  black box, Stokes, p = 4, compressed: (stokeslet, rotlet, doublet)
#   R6  black box, Stokes, p = 4, extended (stresslets in, the pressure out):
#       (stokeslet, stresslet, rotlet, doublet); velocity, gradient, pressure; the front end
# Covered elsewhere: the other 3D tree geometries (test_device_tree.jl), the cube with
# Yukawa on the device (extended/device_passes.jl; the cube's operators per level run here
# in R2), dual positions and Float32 through
# the cube (extended/3d_cube_dual_float32.jl), the accuracy table
# (extended/3d_accuracy_table.jl), the black box's stresslets alone and pressure alone
# (extended/3d_bb_stokes_extensions.jl).
using FlexibleFMM: nlevels, nnodes, level_operators, far_offsets, apply!, partial_local_length,
    multipole_length, local_length, nsurface, nlarge, ncomp, Tree, kernel_eltype, s2m!, l2t

rng = Xoshiro(33)
const K3 = Laplace3D()
const KS3 = Stokeslet3D()
rand3(rng) = randn(rng, P3)
unit3(rng) = normalize(randn(rng, P3))

@testset "3D kernels" begin
    s = P3(0.1, 0.2, -0.1); t = P3(0.7, -0.3, 0.4); r = norm(t - s)
    @test K3(s, t) ≈ 1 / (4π * r)
    @test K3(s, t) == K3(t, s)
    H = Helmholtz3D(2.5); Y = Yukawa3D(2.5)
    @test H(s, t) ≈ cis(2.5r) / (4π * r)
    @test Y(s, t) ≈ exp(-2.5r) / (4π * r)
    @test kernel_eltype(K3, P3, P3) == Float64 && kernel_eltype(H, P3, P3) == ComplexF64
    @test Helmholtz3D(2) isa Helmholtz3D{Float64} && Yukawa3D(1f0) isa Yukawa3D{Float32}
    @test homogeneity(K3) == -1 && homogeneity(KS3) == -1 && homogeneity(Y) === nothing
    # the PDEs by automatic differentiation, and the hand-written derivatives against it
    for (K, c) in ((K3, 0.0), (H, 2.5^2), (Y, -2.5^2))
        Hr = ForwardDiff.hessian(tt -> real(K(s, tt)), t); Hi = ForwardDiff.hessian(tt -> imag(K(s, tt)), t)
        @test abs(tr(Hr) + im * tr(Hi) + c * K(s, t)) < 1e-12 * abs(K(s, t))
        g = ForwardDiff.gradient(tt -> real(K(s, tt)), t) + im * ForwardDiff.gradient(tt -> imag(K(s, tt)), t)
        @test gradient_t(K, s, t) ≈ g
        @test hessian_t(K, s, t) ≈ Hr + im * Hi
    end
    # Stokes: the kernel, its singularities and their pressures satisfy the Stokes equations
    f = P3(0.4, -1.1, 0.3); ν = unit3(rng); g = P3(-0.6, 0.2, 0.9); ω = P3(0.2, -0.5, 0.7)
    @test ncomp(KS3, Val(3)) == 3
    @test KS3(s, t) isa SMatrix{3,3,Float64}
    @test KS3(s, t) ≈ transpose(KS3(s, t)) && KS3(s, t) ≈ KS3(t, s)
    @test KS3(s, t) ≈ (one(SMatrix{3,3}) + (t - s) * transpose(t - s) / r^2) / (8π * r)
    function stokes_residual3(K, s, τ, t)
        u(tt) = source_field(K, s, tt, τ)
        p(tt) = target_field(K, s, tt, τ, Pressure())
        J = ForwardDiff.jacobian(u, t)
        lap = SVector((tr(ForwardDiff.hessian(tt -> u(tt)[a], t)) for a in 1:3)...)
        return tr(J), lap - ForwardDiff.gradient(p, t)
    end
    for τ in (f, Stresslet(f, ν), Doublet(g), Rotlet(ω), (f, Stresslet(f, ν), Doublet(g), Rotlet(ω)))
        div, res = stokes_residual3(KS3, s, τ, t)
        @test abs(div) < 1e-12 && norm(res) < 1e-12
        @test target_field(KS3, s, t, τ, Gradient()) ≈ ForwardDiff.jacobian(tt -> source_field(KS3, s, tt, τ), t)
    end
    @test target_field(KS3, s, t, f, Pressure()) ≈ sum((t - s) .* f) / (4π * r^3)
    # the doublet is half the Laplacian of the Stokeslet, the rotlet its antisymmetric derivative
    Gfun(ss) = KS3(ss, t) * g
    lapG = SVector((tr(ForwardDiff.hessian(ss -> Gfun(ss)[a], s)) for a in 1:3)...)
    @test source_field(KS3, s, t, Doublet(g)) ≈ lapG / 2
    dG = ForwardDiff.jacobian(ss -> vec(KS3(ss, t)), s)          # d(G_il)/d(s_k), rows (i,l) column-major
    Gk(i, l, k) = dG[i + 3(l - 1), k]
    ε(i, j, k) = (i, j, k) in ((1, 2, 3), (2, 3, 1), (3, 1, 2)) ? 1 : (i, j, k) in ((3, 2, 1), (2, 1, 3), (1, 3, 2)) ? -1 : 0
    rot = SVector((sum(ε(j, k, l) * ω[j] * Gk(i, l, k) / 2 for j in 1:3, k in 1:3, l in 1:3) for i in 1:3)...)
    @test source_field(KS3, s, t, Rotlet(ω)) ≈ rot
    # JellySim's kernels, transcribed from src/hydro/kernels/stokes/single_point.jl
    ir = 1 / r; dn = (t - s) * ir
    @test source_field(KS3, s, t, f) ≈ (dot(dn, f) * dn + f) * (ir / (8π))
    @test source_field(KS3, s, t, Stresslet(f, ν)) ≈ dn * (dot(dn, f) * dot(dn, ν) * ir * ir * (-3 / (4π)))
    @test source_field(KS3, s, t, Doublet(g)) ≈ (-3 * dot(dn, g) * dn + g) * (ir^3 / (8π))
    # precision and allocations
    Kf = Stokeslet3D(Float32); sf = SVector{3,Float32}(s); tf = SVector{3,Float32}(t)
    @test Kf(sf, tf) isa SMatrix{3,3,Float32}
    @test Laplace3D(Float32)(sf, tf) isa Float32
    for τ in (f, Stresslet(f, ν), Doublet(g), Rotlet(ω))
        source_field(KS3, s, t, τ)
        @test @allocated(source_field(KS3, s, t, τ)) == 0
        @test @allocated(target_field(KS3, s, t, τ, Pressure())) == 0
    end
    @test @allocated(target_field(KS3, s, t, f, Gradient())) == 0
    @test @allocated(gradient_t(K3, s, t)) == 0 && @allocated(hessian_t(Y, s, t)) == 0
    # block matrices and direct sums
    xs = uniform_points3(rng, 7); ts = uniform_points3(rng, 5)
    A = kernel_matrix(KS3, xs, ts)
    @test size(A) == (15, 21)
    τv = [rand3(rng) for _ in 1:7]
    u = direct(KS3, xs, τv, ts)
    @test [u[j][a] for a in 1:3 for j in 1:5] ≈ A * [τv[i][a] for a in 1:3 for i in 1:7]
end

# One tree on the point set that forces level restriction and ghosts; the other
# geometries' trees are checked in test_device_tree.jl
@testset "3D tree and interaction lists" begin
    pts = mixed_points3(rng, 1000)
    tree = Tree(pts; ppl=4)
    @test nlevels(tree) >= 6 && any(tree.ghost)
    check_tree_invariants(tree, pts)
    check_coverage(tree)
end

@testset "3D tree edge cases" begin
    pts = uniform_points3(rng, 10)
    tree = Tree(pts; ppl=10)
    @test nlevels(tree) == 1 && nnodes(tree) == 1
    # eight octant clusters: exactly two levels, nine nodes, no ghosts
    ppl = 6
    pts = vec([P3(0.25 + 0.5a, 0.25 + 0.5b, 0.25 + 0.5c) + 0.01 * rand3(rng)
               for a in 0:1, b in 0:1, c in 0:1, _ in 1:ppl])
    tree = Tree(pts; ppl=ppl, bbox=(P3(0, 0, 0), 1.0))
    @test nlevels(tree) == 2 && nnodes(tree) == 9 && count(tree.ghost) == 0
    check_tree_invariants(tree, pts)
    @test Tree(reduce(hcat, pts); ppl=ppl, bbox=(P3(0, 0, 0), 1.0)).perm == tree.perm
    @test_throws ArgumentError FMM(KernelIndependent(Laplace2D(); nequiv=20), pts; ppl=10)
end

stokes3(rng, n) = [(rand3(rng), Stresslet(rand3(rng), unit3(rng)), Doublet(rand3(rng))) for _ in 1:n]
charge_dipoles3(rng, n) = [(randn(rng), Dipole(rand3(rng))) for _ in 1:n]

# The methods of the end-to-end runs, their operator caches (one box, (0, 1), for every
# FMM of a method), and the shared problem: N = 1500 points that force ghosts and level
# restriction, references at 200 of them and at 200 targets
const BOX3 = (P3(0, 0, 0), 1.0)
mL3 = CubeKernelIndependent{3}(K3; p=8, d=0.1);   cacheL3 = OperatorCache(mL3)
mS3 = CubeKernelIndependent{3}(KS3; p=8, d=0.1);  cacheS3 = OperatorCache(mS3)
mB4 = BlackBox{3}(K3; p=5, tol=0);                cacheB4 = OperatorCache(mB4)
mB5 = BlackBox{3}(KS3; p=4);                      cacheB5 = OperatorCache(mB5)
mB6 = BlackBox{3}(KS3; p=4, stresslets=true, pressure=true);  cacheB6 = OperatorCache(mB6)
N3 = 1500
pts3 = mixed_points3(rng, N3)
idx3 = 1:(N3 ÷ 200):N3
tg3 = uniform_points3(rng, 200)

@testset "cube operators over all 316 offsets: Laplace" begin
    m = mL3
    @test nsurface(m) == 296 && nlarge(m) == 16^3 - 14^3
    @test local_length(m) == nlarge(m) && multipole_length(m) == 296
    check_m2l_all_offsets(rng, m, 0.5, 1.2e-5)                             # measured 1.1e-6
    check_m2m(rng, m, 0.5, 2e-7)                                           # measured 2.0e-8
    check_l2l(rng, m, 0.5, 3e-7)                                           # measured 3.1e-8
    check_allocation_free(rng, m, 0.5; m2l=false)
    # the accuracy contract: a unit source at the near corner of the source box at
    # offset (2, 0, 0), targets on the facing face of the target box
    w = 0.5; off = SVector(2, 0, 0); cs = w * P3(off)
    xs = [cs + w * P3(-0.5, 0.5, 0.5)]
    ts = w * [P3(0.5, 0.5, 0.5), P3(0.5, 0, 0), P3(0.5, -0.5, -0.5), P3(0.5, 0.5, 0), P3(0.25, 0.5, 0.5)]
    ops = ops_at(m, w)
    fi = findfirst(==(off), far_offsets(Val(3)))
    M = multipole_of(m, ops, xs, [1.0], cs)
    pL = zeros(partial_local_length(m)); apply!(pL, ops.M2L[fi], M)
    L = local_of(m, ops, pL)
    ec = mrd([l2t(m, ops, L, t) for t in ts], direct(K3, xs, [1.0], ts))
    @test ec < 5e-6                                                        # measured 1.1e-6
end

@testset "cube operators over all 316 offsets: Stokes, (stokeslet, stresslet, doublet)" begin
    m = CubeKernelIndependent{3}(KS3; p=6, d=0.1)
    ns = nsurface(m)
    @test multipole_length(m) == 3ns + 1 && partial_local_length(m) == 3ns + 1     # the flux source, the pinned pressure
    @test local_length(m) == 3 * nlarge(m)
    # the doublets set the error at p = 6 (the worst-case corner source of
    # extended/3d_accuracy_table.jl: stokeslet 1.4e-4, stresslet 4.8e-3, doublet 2.0e-2)
    dens = (rng, K, n) -> stokes3(rng, n)
    check_m2l_all_offsets(rng, m, 0.5, 0.13; density=dens)                  # measured 1.3e-2
    check_m2m(rng, m, 0.5, 2.5e-2; density=dens)                           # measured 2.3e-3
    check_l2l(rng, m, 0.5, 6e-3; density=dens)                             # measured 6.0e-4
    check_allocation_free(rng, m, 0.5; m2l=false)
end

# The black box in 3D: its translations on all offsets (compressed, the default, and
# exact by class), its passes, and the child factors of the tensor-product passes on the device
@testset "black-box operators over all 316 offsets: Laplace, p = 5" begin
    check_m2l_all_offsets(rng, BlackBox{3}(K3; p=5), 0.5, 2.5e-2)          # measured 2.4e-3 (compressed)
    check_m2l_all_offsets(rng, mB4, 0.5, 1e-2)                             # measured 9.4e-4 (exact)
    check_m2m(rng, mB4, 0.5, 1e-4)                                         # measured 9.7e-6
    check_l2l(rng, mB4, 0.5, 2e-4)                                         # measured 1.7e-5
    # the exact translations at p = 8: the class path's operators below the ~1e-4 of the
    # p ≤ 5 runs (the 3D bodies are checked to rounding below)
    check_m2l_all_offsets(rng, BlackBox{3}(K3; p=8, tol=0), 0.5, 3e-4)        # measured 3.1e-5
    check_allocation_free(rng, mB4, 0.5; m2l=false)
    # the L2L block of a child is B_{δ_D} ⊗ ⋯ ⊗ B_{δ_1} (the M2M block its transpose)
    B = FlexibleFMM.bb_child_factors(5)
    for D in (2, 3)
        ops = level_operators(BlackBox{D}(D == 3 ? K3 : Laplace2D(); p=5, tol=0), 0.25)
        N = 5^D
        for (a, δ) in enumerate(FlexibleFMM.child_offsets(Val(D)))
            Kd = reduce(kron, [B[:, :, δ[d]+1] for d in D:-1:1])
            @test ops.L2L[(a-1)*N+1:a*N, :] ≈ Kd
            @test ops.M2M[:, (a-1)*N+1:a*N] ≈ transpose(Kd)
        end
    end
end

@testset "cube, Laplace, end to end (R1)" begin
    f = FMM(mL3, pts3; ppl=40, bbox=BOX3, cache=cacheL3)
    @test nlevels(f) >= 5 && any(f.tree.ghost)
    τ = randn(rng, N3)
    st = build_expansions(f, pts3, τ)
    es = mrd(evaluate_at_sources(f, st)[idx3], direct_self_at(K3, pts3, τ, idx3))
    et = mrd(evaluate(f, st, tg3), direct(K3, pts3, τ, tg3))
    eg = mrd(evaluate(f, st, tg3; output=Gradient()), direct(K3, pts3, τ, tg3; output=Gradient()))
    @test es < 7e-8 && et < 1.1e-7 && eg < 2.2e-7                          # measured 7.0e-9, 1.1e-8, 2.2e-8
    τd = charge_dipoles3(rng, N3)
    std = build_expansions(f, pts3, τd)
    esd = mrd(evaluate_at_sources(f, std)[idx3], direct_self_at(K3, pts3, τd, idx3))
    etd = mrd(evaluate(f, std, tg3), direct(K3, pts3, τd, tg3))
    @test esd < 8e-7 && etd < 3.5e-7                                       # measured 7.7e-8, 3.5e-8
    # tiny trees: one level is all near field (exact); three levels with 30 points
    xs = uniform_points3(rng, 30); τs = randn(rng, 30); ts = uniform_points3(rng, 20)
    for (ppl, tol) in ((30, 1e-13), (3, 1e-7))                                # measured 1.4e-16, 9.4e-9
        f1 = FMM(mL3, xs; ppl=ppl, bbox=BOX3, cache=cacheL3)
        st1 = build_expansions(f1, xs, τs)
        e1 = max(mrd(evaluate_at_sources(f1, st1), direct_self(K3, xs, τs)), mrd(evaluate(f1, st1, ts), direct(K3, xs, τs, ts)))
        @test (ppl == 30 ? nlevels(f1) == 1 : nlevels(f1) >= 3) && e1 < tol
    end
end

function gausslegendre(n)
    β = [k / sqrt(4k^2 - 1) for k in 1:n-1]
    E = eigen(SymTridiagonal(zeros(n), β))
    return E.values, 2 .* E.vectors[1, :] .^ 2
end
# Gauss–Legendre in cos θ times the trapezoid rule in φ: exact for spherical harmonics
# up to degree about 2nθ, so the layer potentials of smooth densities converge
# geometrically in nθ at points away from the surface.
function sphere_quadrature(c, a, nθ, nφ)
    x, wg = gausslegendre(nθ)
    pts = P3[]; wts = Float64[]; nrm = P3[]
    for i in 1:nθ, j in 0:nφ-1
        cθ = x[i]; sθ = sqrt(1 - cθ^2); φ = 2π * j / nφ
        n = P3(sθ * cos(φ), sθ * sin(φ), cθ)
        push!(pts, c + a * n); push!(wts, a^2 * wg[i] * 2π / nφ); push!(nrm, n)
    end
    return pts, wts, nrm
end
# a sphere of radius 0.3 at the box's center, and points outside and inside it
const SPHERE_C = P3(0.5, 0.5, 0.5); const SPHERE_A = 0.3
sph_pts, sph_w, sph_n = sphere_quadrature(SPHERE_C, SPHERE_A, 30, 60)
sph_ext = filter(x -> norm(x - SPHERE_C) > 0.45, uniform_points3(rng, 1500))[1:200]
sph_int = filter(x -> norm(x - SPHERE_C) < 0.2, [SPHERE_C + 0.4 * (rand(rng, P3) .- 0.5) for _ in 1:1500])[1:200]

@testset "analytic: the charged sphere (R1)" begin
    c, a = SPHERE_C, SPHERE_A
    @test sum(sph_w) ≈ 4π * a^2
    # Laplace, unit surface charge: a²/r outside, a inside
    f = FMM(mL3, sph_pts; ppl=40, bbox=BOX3, cache=cacheL3)
    @test nlevels(f) >= 4
    st = build_expansions(f, sph_pts, sph_w)
    eo = mrd(evaluate(f, st, sph_ext), [a^2 / norm(x - c) for x in sph_ext])
    ei = mrd(evaluate(f, st, sph_int), fill(a, length(sph_int)))
    @test eo < 8e-8 && ei < 9e-8                                           # measured 7.8e-9, 9.0e-9
end

@testset "cube, Helmholtz, end to end (R2)" begin
    K = Helmholtz3D(3.0)
    m = CubeKernelIndependent{3}(K; p=6, d=0.1)
    N = 1000
    pts = uniform_points3(rng, N); τ = randn(rng, N)
    f = FMM(m, pts; ppl=10, bbox=BOX3)
    @test nlevels(f) >= 4 && length(f.cache) == nlevels(f)            # one operator set per width
    st = build_expansions(f, pts, τ)
    @test eltype(st.multipoles) == ComplexF64
    idx = 1:(N ÷ 200):N
    es = mrd(evaluate_at_sources(f, st)[idx], direct_self_at(K, pts, τ, idx))
    et = mrd(evaluate(f, st, tg3), direct(K, pts, τ, tg3))
    @test es < 2.6e-5 && et < 2.4e-5                                       # measured 2.6e-6, 2.4e-6
end

@testset "cube, Stokes, end to end (R3)" begin
    f = FMM(mS3, pts3; ppl=40, bbox=BOX3, cache=cacheS3)
    @test nlevels(f) >= 5 && any(f.tree.ghost)
    τ = stokes3(rng, N3)
    st = build_expansions(f, pts3, τ)
    # measured (sources, targets): velocity 2.7e-7, 2.2e-5; pressure 5.6e-4, 1.6e-4; gradient 6.2e-8,
    # 3.0e-7. The tight cluster makes this adversarial for the doublets: a single far box can dominate
    # a target's doublet velocity, and the density representing them has a spurious pressure (a
    # doublet has none)
    for (out, tol) in ((Potential(), (2.7e-6, 2.2e-4)), (Pressure(), (5.6e-3, 1.6e-3)), (Gradient(), (6e-7, 3e-6)))
        es = mrd(evaluate_at_sources(f, st; output=out)[idx3], direct_self_at(KS3, pts3, τ, idx3; output=out))
        et = mrd(evaluate(f, st, tg3; output=out), direct(KS3, pts3, τ, tg3; output=out))
        @test es < tol[1] && et < tol[2]
    end
end

@testset "analytic: Stokes spheres (R3)" begin
    c, a = SPHERE_C, SPHERE_A
    z = zero(P3)
    fS = FMM(mS3, sph_pts; ppl=40, bbox=BOX3, cache=cacheS3)
    # the uniform traction F/(4πa²) is the single layer of a sphere translating with
    # U = F/(6πa): outside (1 + a²/6 ∇²)G·F = G·F + (a²/3) D·F, inside U; the pressure is
    # that of a stokeslet outside and zero inside. The stresslets and doublets are zero:
    # the densities are of the type of R3's.
    F = P3(0.3, -0.7, 1.1)
    stS = build_expansions(fS, sph_pts, [(wj * F / (4π * a^2), Stresslet(z, nj), Doublet(z)) for (wj, nj) in zip(sph_w, sph_n)])
    uan = [source_field(KS3, c, x, F) + (a^2 / 3) * source_field(KS3, c, x, Doublet(F)) for x in sph_ext]
    e1 = mrd(evaluate(fS, stS, sph_ext), uan)
    e2 = mrd(evaluate(fS, stS, sph_int), fill(F / (6π * a), length(sph_int)))
    e3 = mrd(evaluate(fS, stS, sph_ext; output=Pressure()), [target_field(KS3, c, x, F, Pressure()) for x in sph_ext])
    e4 = maximum(abs.(evaluate(fS, stS, sph_int; output=Pressure()))) / (norm(F) / a^2)
    # the double layer of a constant vector with the outward normal: F₀ inside, 0 outside
    F0 = P3(1.0, -2.0, 0.5)
    stD = build_expansions(fS, sph_pts, [(z, Stresslet(wj * F0, nj), Doublet(z)) for (wj, nj) in zip(sph_w, sph_n)])
    e5 = mrd(evaluate(fS, stD, sph_int), fill(F0, length(sph_int)))
    e6 = maximum(norm.(evaluate(fS, stD, sph_ext))) / norm(F0)
    @test e1 < 7e-7 && e2 < 6e-7                                           # measured 7.0e-8, 5.9e-8
    @test e3 < 2.3e-5 && e4 < 7.6e-7                                       # measured 2.3e-6, 7.6e-8
    @test e5 < 7e-6 && e6 < 2.6e-6                                         # measured 6.8e-7, 2.6e-7
end

@testset "black box, Laplace, end to end (R4)" begin
    f = FMM(mB4, pts3; ppl=40, bbox=BOX3, cache=cacheB4)
    @test nlevels(f) >= 5 && any(f.tree.ghost)
    τ = charge_dipoles3(rng, N3)
    st = build_expansions(f, pts3, τ)
    es = mrd(evaluate_at_sources(f, st)[idx3], direct_self_at(K3, pts3, τ, idx3))
    et = mrd(evaluate(f, st, tg3), direct(K3, pts3, τ, tg3))
    eg = mrd(evaluate(f, st, tg3; output=Gradient()), direct(K3, pts3, τ, tg3; output=Gradient()))
    @test es < 1.3e-3 && et < 3.8e-4 && eg < 1.2e-4                        # measured 1.3e-4, 3.8e-5, 1.2e-5
end

@testset "black box, Stokes, end to end (R5)" begin
    f = FMM(mB5, pts3; ppl=40, bbox=BOX3, cache=cacheB5)
    @test nlevels(f) >= 5 && any(f.tree.ghost)
    τ = [(rand3(rng), Rotlet(rand3(rng)), Doublet(rand3(rng))) for _ in 1:N3]
    st = build_expansions(f, pts3, τ)
    es = mrd(evaluate_at_sources(f, st)[idx3], direct_self_at(KS3, pts3, τ, idx3))
    et = mrd(evaluate(f, st, tg3), direct(KS3, pts3, τ, tg3))
    eg = mrd(evaluate(f, st, tg3; output=Gradient()), direct(KS3, pts3, τ, tg3; output=Gradient()))
    @test es < 1.1e-2 && et < 4e-3 && eg < 7e-4                            # measured 1.1e-3, 4.1e-4, 6.8e-5
    # no stresslets, no pressure without the extensions (`stresslets`, `pressure`: R6), and those of the Stokeslet only
    @test_throws ArgumentError BlackBox(Laplace3D(); stresslets=true)
    @test_throws ArgumentError build_expansions(f, pts3, [Stresslet(rand3(rng), unit3(rng)) for _ in 1:N3])
    @test_throws ArgumentError evaluate_at_sources(f, st; output=Pressure())
end

# The extended Stokeslet `[G w·k; w·kᵀ 0]` (`_BBStokes`, both extensions: square translations
# of 4 components); stresslets alone and the pressure alone, non-square, are in
# extended/3d_bb_stokes_extensions.jl
@testset "black box, Stokes, extended, end to end (R6)" begin
    f = FMM(mB6, pts3; ppl=40, bbox=BOX3, cache=cacheB6)
    @test nlevels(f) >= 5 && FlexibleFMM.supports_density(mB6, Stresslet{3,Float64}) && FlexibleFMM.supports_output(mB6, Pressure())
    τ = [(rand3(rng), Stresslet(rand3(rng), unit3(rng)), Rotlet(rand3(rng)), Doublet(rand3(rng))) for _ in 1:N3]
    st = build_expansions(f, pts3, τ)
    es = mrd(evaluate_at_sources(f, st)[idx3], direct_self_at(KS3, pts3, τ, idx3))
    et = mrd(evaluate(f, st, tg3), direct(KS3, pts3, τ, tg3))
    eg = mrd(evaluate(f, st, tg3; output=Gradient()), direct(KS3, pts3, τ, tg3; output=Gradient()))
    esp = mrd(evaluate_at_sources(f, st; output=Pressure())[idx3], direct_self_at(KS3, pts3, τ, idx3; output=Pressure()))
    ept = mrd(evaluate(f, st, tg3; output=Pressure()), direct(KS3, pts3, τ, tg3; output=Pressure()))
    @test es < 8e-4 && et < 7e-4 && eg < 9e-5 && esp < 5e-3 && ept < 8e-4      # measured 7.6e-5, 6.5e-5, 8.1e-6, 4.9e-4, 7.8e-5
    # the doublets' pressure, exactly 0: through the extended column, over their velocity gradient (the same units;
    # by ½∇² of the interpolated kernel, without the column, 6.3e-6 at p = 6). The other densities 0, R6's type
    z = zero(P3)
    τd = [(z, Stresslet(z, unit3(rng)), Rotlet(z), Doublet(rand3(rng))) for _ in 1:N3]
    sd = build_expansions(f, pts3, τd)
    gref = maximum(opnorm, direct(KS3, pts3, τd, tg3; output=Gradient()))
    @test maximum(abs, evaluate(f, sd, tg3; output=Pressure())) < 1.5e-7 * gref   # measured 1.4e-8
end

# The black box's 3D bodies against the Chebyshev series written out: the moments of each
# density (`_row_add`: a charge, a dipole, a stokeslet, a rotlet, a doublet) and the local
# series' value and gradient (`_bb_sum3`, `_bb_grad3`), to rounding. At p ≤ 5 the 3D black
# box is only about 1e-4 accurate end to end, which hides any error below that in these bodies.
cheb3(P, x) = [cos((j - 1) * acos(x[1])) * cos((k - 1) * acos(x[2])) * cos((l - 1) * acos(x[3])) for j in 1:P, k in 1:P, l in 1:P]
@testset "black-box 3D bodies against the Chebyshev series" begin
    worst = 0.0
    for (m, cache, τs) in ((mB4, cacheB4, [0.7, Dipole(P3(0.3, -1.2, 0.5)), (-0.4, Dipole(P3(1.1, 0.2, -0.6)))]),
                           (mB5, cacheB5, [P3(0.3, -1.2, 0.5), Rotlet(P3(-0.8, 0.4, 1.3)), Doublet(P3(0.6, 0.9, -0.2)),
                                           (P3(-0.5, 0.1, 0.7), Rotlet(P3(0.2, -0.3, 0.4)), Doublet(P3(-1.0, 0.5, 0.3)))]))
        P = FlexibleFMM.order(m)
        ops = FlexibleFMM.get_operators!(cache, 0)                         # R4's and R5's, of the root box
        s = ops.extra.scale                                                # 2/w
        c = P3(0.1, -0.2, 0.3)
        x = c + P3(0.31, -0.17, 0.42) / s                                  # x̂ = (0.31, -0.17, 0.42)
        x̂ = (x - c) * s
        T(y) = cheb3(P, y)
        dT(a) = reshape(ForwardDiff.jacobian(y -> vec(T(y)), x̂)[:, a], P, P, P)
        lapT = reshape(sum(ForwardDiff.jacobian(z -> ForwardDiff.jacobian(y -> vec(T(y)), z)[:, a], x̂)[:, a] for a in 1:3), P, P, P)
        mom(q::Real) = (q * T(x̂),)
        mom(d::Dipole) = (s * sum(d.d[a] * dT(a) for a in 1:3),)
        mom(f::SVector{3}) = ntuple(b -> f[b] * T(x̂), 3)
        function mom(r::Rotlet)                                            # ½ s (ω × ∇T)
            g = ntuple(dT, 3); ω = r.ω * (s / 2)
            return (ω[2] * g[3] - ω[3] * g[2], ω[3] * g[1] - ω[1] * g[3], ω[1] * g[2] - ω[2] * g[1])
        end
        mom(d::Doublet) = ntuple(b -> (s^2 / 2) * d.g[b] * lapT, 3)          # ½ s² (∇²T) g
        mom(t::Tuple) = reduce((a, b) -> a .+ b, map(mom, t))
        for τ in τs
            col = zeros(multipole_length(m))
            s2m!(col, m, ops, [x], [τ], c)
            ref = vcat(map(vec, mom(τ))...)
            worst = max(worst, maximum(abs, col .- ref) / maximum(abs, ref))
        end
        # the local series and its gradient at a point
        nc = ncomp(m.kernel, Val(3))
        L = randn(rng, nc * P^3)
        u(y) = SVector(ntuple(b -> sum(reshape(L[(b-1)*P^3+1:b*P^3], P, P, P) .* cheb3(P, y)), nc))
        xr = P3(0.21, 0.37, -0.29) / s
        v = l2t(m, ops, L, xr)
        G = l2t(m, ops, L, xr, Gradient())
        Gref = ForwardDiff.jacobian(y -> u(y * s), xr)
        worst = max(worst, norm(v .- u(xr * s)) / norm(u(xr * s)), norm(G .- (nc == 1 ? Gref[1, :] : Gref)) / norm(Gref))
    end
    @test worst < 1e-14                                                    # measured 6.4e-16
end

@testset "Stokes front end in 3D (R3, R5, R6)" begin
    N = 600
    srcs = helix_points(rng, N); tg = uniform_points3(rng, 200)
    w = rand(rng, N)
    stk = [rand3(rng) for _ in 1:N]; strs = [rand3(rng) for _ in 1:N]; nu = [unit3(rng) for _ in 1:N]
    dub = [rand3(rng) for _ in 1:N]
    dens = (; stokeslets=stk, stresslets=strs, stressvecs=nu, doublets=dub)   # the tuples of R3's type
    plan = StokesFMMPlan(srcs; targets=tg, ppl=10, cache=cacheS3)          # defaults in 3D: :cube, p = 8
    @test plan isa StokesFMMPlan{3}
    @test plan.fmm.method isa CubeKernelIndependent{3,<:Stokeslet3D{Float64}}
    @test plan.fmm.method.p == 8 && plan.fmm.method.pc == 16
    @test nlevels(plan.fmm) >= 4
    τ = stokes_densities(N; weights=w, dens...)
    @test τ isa Vector{Tuple{P3,Stresslet{3,Float64},Doublet{3,Float64}}}
    u = Vector{P3}(undef, 200)
    stokes_fmm_eval!(u, plan; weights=w, dens...)
    e1 = mrd(u, direct(KS3, srcs, τ, tg))
    us = Vector{P3}(undef, N)
    stokes_fmm_eval_src_trg!(us, u, plan; dens...)
    τ2 = stokes_densities(N; dens...)
    e2 = max(mrd(us, direct_self(KS3, srcs, τ2)), mrd(u, direct(KS3, srcs, τ2, tg)))
    # one shot, self, matrix input
    u1 = StokesFMMKernel(reduce(hcat, srcs); ppl=10, cache=cacheS3, dens...)
    e3 = mrd(u1, direct_self(KS3, srcs, τ2))
    @test e1 < 1.1e-5 && e2 < 3e-6 && e3 < 2e-8                            # measured 1.1e-6, 2.8e-7, 1.7e-9
    @test_throws ArgumentError StokesFMMPlan(srcs; method=:ki)
    # the black box (R6's): its extensions by default, every singularity and the pressure; without them (R5's),
    # refused; one shot, the extensions the densities and the output need (here both)
    pb = StokesFMMPlan(srcs; targets=tg, ppl=10, method=:bb, p=4, cache=cacheB6)
    @test pb.fmm.method isa BlackBox{3} && FlexibleFMM._bb_x(pb.fmm.method) == 3
    stokes_fmm_eval!(u, pb; weights=w, dens...)
    pp = Vector{Float64}(undef, 200)
    stokes_fmm_eval!(pp, pb; weights=w, dens..., output=Pressure())
    eb = max(mrd(u, direct(KS3, srcs, τ, tg)), mrd(pp, direct(KS3, srcs, τ, tg; output=Pressure())))
    pb0 = StokesFMMPlan(srcs; targets=tg, ppl=10, method=:bb, p=4, stresslets=false, pressure=false, cache=cacheB5)
    @test FlexibleFMM._bb_x(pb0.fmm.method) == 0
    @test_throws ArgumentError stokes_fmm_eval!(u, pb0; stokeslets=stk, stresslets=strs, stressvecs=nu)
    @test_throws ArgumentError stokes_fmm_eval!(pp, pb0; stokeslets=stk, output=Pressure())
    p1 = StokesFMMKernel(reduce(hcat, srcs); targets=tg, stokeslets=stk, stresslets=strs, stressvecs=nu, doublets=dub,
                         ppl=10, method=:bb, p=4, cache=cacheB6, output=Pressure())
    eb = max(eb, mrd(p1, direct(KS3, srcs, τ2, tg; output=Pressure())))
    @test eb < 2.5e-2       # measured 2.5e-3 (the velocity), 8.3e-4 and 5.0e-4 (the pressure, by the plan and one shot)
end
