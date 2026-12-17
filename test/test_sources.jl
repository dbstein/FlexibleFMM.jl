# General sources (charges, dipoles, tuples) and targets (potential, gradient): kernel
# derivatives, the field functions and their generic ForwardDiff fallbacks, and the
# Chebyshev derivative machinery. Dipoles, tuples and gradients end to end, and their
# allocation-free bodies, are runs A–C (test_fmm_laplace.jl, test_fmm_complex.jl); dual
# positions through the FMM are run E (test_forwarddiff.jl).
using FlexibleFMM: density_scalar, chebyshev_values, chebyshev_values_derivatives,
    clenshaw2d, clenshaw2d_gradient, AbstractKernel

rng = Xoshiro(14)
Tcheb(j, x) = cos(j * acos(x))

# kernels without hand-written derivatives, to exercise the generic ForwardDiff path
struct GenericLaplace <: AbstractKernel end
(::GenericLaplace)(s, t) = Laplace2D()(s, t)
struct GenericHelmholtz <: AbstractKernel
    k::Float64
end
(K::GenericHelmholtz)(s, t) = Helmholtz2D(K.k)(s, t)

@testset "kernel derivatives" begin
    s = P2(0.1, 0.2); t = P2(0.7, -0.3)
    e1 = P2(1, 0); e2 = P2(0, 1); h = 1e-6
    fdgrad(K) = SVector((K(s, t + h * e1) - K(s, t - h * e1)) / 2h, (K(s, t + h * e2) - K(s, t - h * e2)) / 2h)
    efd = ehs = esym = 0.0
    nbad = 0
    for K in (Laplace2D(), Helmholtz2D(3.0), Yukawa2D(2.0), LaplaceDipoleTest(0.6))
        g = gradient_t(K, s, t)
        efd = max(efd, norm(g - fdgrad(K)) / (1 + norm(g)))
        nbad += gradient_s(K, s, t) != -g
        # Hessian against ForwardDiff of the gradient, and symmetry
        Hr = ForwardDiff.jacobian(tt -> real.(gradient_t(K, s, tt)), t)
        Hi = ForwardDiff.jacobian(tt -> imag.(gradient_t(K, s, tt)), t)
        H = hessian_t(K, s, t)
        ehs = max(ehs, norm(H - (Hr + im * Hi)) / (1 + norm(H)))
        esym = max(esym, norm(H - transpose(H)) / norm(H))
    end
    @test nbad == 0
    @test efd < 1e-9                                  # measured 4.5e-11: central differences, h = 1e-6
    @test ehs < 1e-14                                 # measured 1.0e-16
    @test esym < 1e-14                                # measured 1.8e-16
    # hand-written and generic paths agree
    @test gradient_t(Laplace2D(), s, t) ≈ gradient_t(GenericLaplace(), s, t)
    @test hessian_t(Laplace2D(), s, t) ≈ hessian_t(GenericLaplace(), s, t)
    @test gradient_t(Helmholtz2D(3.0), s, t) ≈ gradient_t(GenericHelmholtz(3.0), s, t)
    @test hessian_t(Helmholtz2D(3.0), s, t) ≈ hessian_t(GenericHelmholtz(3.0), s, t)
    # precision is preserved
    sf = SVector{2,Float32}(0.1, 0.2); tf = SVector{2,Float32}(0.7, -0.3)
    @test gradient_t(Laplace2D(Float32), sf, tf) isa SVector{2,Float32}
    @test gradient_t(Helmholtz2D(3f0), sf, tf) isa SVector{2,ComplexF32}
    @test gradient_t(Yukawa2D(2f0), sf, tf) isa SVector{2,Float32}
    @test hessian_t(Laplace2D(Float32), sf, tf) isa SMatrix{2,2,Float32}
    @test hessian_t(Yukawa2D(2f0), sf, tf) isa SMatrix{2,2,Float32}
    for K in (Laplace2D(), Helmholtz2D(3.0), Yukawa2D(2.0))
        gradient_t(K, s, t); hessian_t(K, s, t)
        @test @allocated(gradient_t(K, s, t)) == 0
        @test @allocated(hessian_t(K, s, t)) == 0
    end
end

@testset "source and target fields" begin
    s = P2(0.1, 0.2); t = P2(0.7, -0.3); d = P2(0.3, -0.5)
    @test Dipole(2.0, P2(0.5, 0.5)).d == P2(1.0, 1.0)
    @test density_scalar(Float64) == Float64
    @test density_scalar(Dipole{2,Float32}) == Float32
    @test density_scalar(Tuple{Float64,Dipole{2,ComplexF64}}) == ComplexF64
    for K in (Laplace2D(), Yukawa2D(2.0), LaplaceDipoleTest(0.4))
        # dipole field = directional derivative of the kernel in the source
        @test source_field(K, s, t, Dipole(d)) ≈ ForwardDiff.derivative(ε -> K(s + ε * d, t), 0.0)
        @test source_field(K, s, t, (1.5, Dipole(d))) ≈ 1.5 * K(s, t) + source_field(K, s, t, Dipole(d))
        # gradient outputs = gradient of the field in the target
        @test target_field(K, s, t, 2.0, Gradient()) ≈ ForwardDiff.gradient(tt -> source_field(K, s, tt, 2.0), t)
        @test target_field(K, s, t, Dipole(d), Gradient()) ≈ ForwardDiff.gradient(tt -> source_field(K, s, tt, Dipole(d)), t)
        @test target_field(K, s, t, (2.0, Dipole(d)), Gradient()) ≈
              target_field(K, s, t, 2.0, Gradient()) + target_field(K, s, t, Dipole(d), Gradient())
        @test target_field(K, s, t, 2.0, Potential()) == source_field(K, s, t, 2.0)
    end
    H = Helmholtz2D(2.0)
    @test source_field(H, s, t, Dipole(d)) ≈ ForwardDiff.derivative(ε -> real(H(s + ε * d, t)), 0.0) +
                                              im * ForwardDiff.derivative(ε -> imag(H(s + ε * d, t)), 0.0)
    gH = target_field(H, s, t, Dipole(d), Gradient())
    @test gH ≈ ForwardDiff.gradient(tt -> real(source_field(H, s, tt, Dipole(d))), t) +
               im * ForwardDiff.gradient(tt -> imag(source_field(H, s, tt, Dipole(d))), t)
    K = Laplace2D()
    for τ in (1.0, Dipole(d), (1.0, Dipole(d)))
        target_field(K, s, t, τ, Gradient())
        @test @allocated(target_field(K, s, t, τ, Gradient())) == 0
        @test @allocated(source_field(K, s, t, τ)) == 0
    end
    # reference sums with dipoles and gradient outputs
    pts = uniform_points(rng, 6); dips = [Dipole(P2(randn(rng), randn(rng))) for _ in 1:6]
    tg = uniform_points(rng, 4)
    @test direct(K, pts, dips, tg) ≈ [sum(source_field(K, p, x, dd) for (p, dd) in zip(pts, dips)) for x in tg]
    @test direct(K, pts, dips, tg; output=Gradient()) ≈ [sum(target_field(K, p, x, dd, Gradient()) for (p, dd) in zip(pts, dips)) for x in tg]
    @test direct_self(K, pts, dips; output=Gradient())[2] ≈ sum(target_field(K, pts[i], pts[2], dips[i], Gradient()) for i in 1:6 if i != 2)
end

@testset "nested duals through the generic derivative fallback" begin
    s = P2(0.1, 0.2); t = P2(0.7, -0.3); d = P2(0.3, -0.5); V = P2(0.2, 0.9)
    g(K) = ε -> source_field(K, s + ε * V, t, Dipole(d))
    @test ForwardDiff.derivative(g(GenericLaplace()), 0.0) ≈ ForwardDiff.derivative(g(Laplace2D()), 0.0)
    h(K) = ε -> target_field(K, s + ε * V, t, 1.3, Gradient())
    @test ForwardDiff.derivative(h(GenericLaplace()), 0.0) ≈ ForwardDiff.derivative(h(Laplace2D()), 0.0)
    q(K) = ε -> real(target_field(K, s + ε * V, t, Dipole(d), Gradient()))
    @test ForwardDiff.derivative(q(GenericHelmholtz(2.0)), 0.0) ≈ ForwardDiff.derivative(q(Helmholtz2D(2.0)), 0.0)
end

@testset "chebyshev derivatives and 2D gradient" begin
    ev = ed = eg = 0.0
    for p in (1, 2, 3, 8)
        for x in (2rand(rng, 3) .- 1)
            tv, dv = chebyshev_values_derivatives(Val(p), x)
            ev = max(ev, maximum(abs, tv .- chebyshev_values(Val(p), x)))
            ed = max(ed, maximum(abs, dv .- [ForwardDiff.derivative(y -> Tcheb(j, y), x) for j in 0:p-1]))
        end
        c = randn(rng, p^2)
        for q in (2rand(rng, 2) .- 1, 2rand(rng, 2) .- 1)
            x, y = q[1], q[2]
            gx, gy = clenshaw2d_gradient(c, p, x, y)
            eg = max(eg, abs(gx - ForwardDiff.derivative(xx -> clenshaw2d(c, p, xx, y), x)),
                     abs(gy - ForwardDiff.derivative(yy -> clenshaw2d(c, p, x, yy), y)))
        end
    end
    @test ev < 1e-14 && ed < 4e-14 && eg < 1e-14   # measured 0, 3.4e-15, 0
    c = randn(rng, 64)
    clenshaw2d_gradient(c, 8, 0.1, 0.2)
    @test @allocated(clenshaw2d_gradient(c, 8, 0.1, 0.2)) == 0
    chebyshev_values_derivatives(Val(8), 0.3)
    @test @allocated(chebyshev_values_derivatives(Val(8), 0.3)) == 0
end

@testset "closed-form stresslet and doublet gradients equal ForwardDiff's" begin
    K = Stokeslet3D()
    worst = 0.0
    for _ in 1:300
        s, t = rand(rng, P3), rand(rng, P3)
        for τ in (Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3)), Rotlet(randn(rng, P3)))
            a = target_field(K, s, t, τ, Gradient())
            b = ForwardDiff.jacobian(tt -> source_field(K, s, tt, τ), t)
            worst = max(worst, norm(a - b) / norm(b))
        end
    end
    @test worst < 1e-14                               # measured 1.1e-15
    τ = Stresslet(randn(rng, P3), normalize(randn(rng, P3)))
    alloc(K, s, t, τ) = @allocated target_field(K, s, t, τ, Gradient())
    s, t = rand(rng, P3), rand(rng, P3)
    alloc(K, s, t, τ)
    @test alloc(K, s, t, τ) == 0
end
