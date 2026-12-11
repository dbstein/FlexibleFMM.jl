# Verify the identities behind the Stokes splits, single threaded, no GPU.
#   julia --project=. -t 1 bench/volume/stokes_split/identities.jl
using FlexibleFMM, LinearAlgebra, StaticArrays, Random, Printf
const F = FlexibleFMM
rng = MersenneTwister(1)
K = Stokeslet3D(); KL = Laplace3D()
c8 = 1 / (8π); c4 = 1 / (4π)

# --- 1. Tornberg–Greengard (harmonics_stokes.jl form): u = ½[Φ − (x−c)_k ∇Φ_k + ∇Ψ_c]
# --- 2. biharmonic: G_ab = c8 (2δ_ab/r − ∂_a∂_b r),  ∂_a∂_b r = δ_ab/r − d_a d_b / r³
e1 = 0.0; e2 = 0.0
for _ in 1:1000
    s = @SVector randn(rng, 3); t = @SVector randn(rng, 3); f = @SVector randn(rng, 3); c = @SVector randn(rng, 3)
    u = K(s, t) * f
    d = t - s; r = norm(d)
    Φ = c4 / r * f                                  # Φ_k = f_k/(4πr)
    gradlap = -c4 * d / r^3                         # ∇_t (1/(4πr))
    ∇Φ = gradlap * transpose(f)                     # (∇Φ)[i, k] = ∂_i Φ_k
    ∇Ψ = gradlap * dot(s - c, f)
    uTG = 0.5 * (Φ - ∇Φ * (t - c) + ∇Ψ)
    global e1 = max(e1, norm(uTG - u) / norm(u))
    H = I / r - d * d' / r^3                        # Hessian of r
    G2 = c8 * (2I / r - H)
    global e2 = max(e2, opnorm(G2 - K(s, t)) / opnorm(K(s, t)))
end
@printf "TG identity, max rel err over 1000 random pairs: %.2e\n" e1
@printf "biharmonic identity:                              %.2e\n" e2

# --- 3. block symmetry of the operators: near tables (order 4, tensor basis) and the cube M2L
function blocksym(A, k)          # max |A^{ab} − A^{ba}| / max|A| over the 3×3 blocks of the leading 3k × 3k part
    err = 0.0
    for a in 1:3, b in a+1:3
        Aab = view(A, (a-1)*k+1:a*k, (b-1)*k+1:b*k); Aba = view(A, (b-1)*k+1:b*k, (a-1)*k+1:a*k)
        err = max(err, maximum(abs, Aab - Aba))
    end
    return err / maximum(abs, view(A, 1:3k, 1:3k))
end
t0 = time()
nt = F.near_tables(K, Val(3), 4)
@printf "near tables, order 4 (%d classes, %.1f s): max block asymmetry %.2e\n" length(nt.reps) time() - t0 maximum(blocksym(T, 64) for T in nt.reps)
for p in (4, 6)
    m = CubeKernelIndependent{3}(K; p=p)
    ops = F.level_operators(m, 0.25)
    N = length(ops.extra.small)
    A = F._cube_m2l_matrix(K, ops.extra, 0.25, SVector(2, 1, 0))
    Ad = F._cube_m2l_matrix(K, ops.extra, 0.25, SVector(3, -2, 2))
    @printf "cube M2L p=%d: N=%d, size %s, block asymmetry %.2e and %.2e (the 3N×3N part)\n" p N string(size(A)) blocksym(A, N) blocksym(Ad, N)
    # the folded L2L / M2M / pinv: not symmetric
    @printf "   P_down (pinv) folded is block symmetric? asym %.2e\n" blocksym(Matrix(ops.extra.P_down)[1:3N, 1:3N], N)
end

# --- 4. the symmetric-block product: y_a = Σ_b M_ab x_b with M_ab = M_ba in 6 products instead of 9
#   P_ab = M_ab (x_a + x_b) (a < b),  Q_a = (M_aa − Σ_{b≠a} M_ab) x_a,  y_a = Q_a + Σ_{b≠a} P_ab
function sym6(M::AbstractMatrix{T}, k) where {T}
    B(a, b) = M[(a-1)*k+1:a*k, (b-1)*k+1:b*k]
    off = Dict((a, b) => B(a, b) for a in 1:3 for b in a+1:3)
    Q = [B(a, a) - sum(B(a, b) for b in 1:3 if b != a) for a in 1:3]
    return off, Q
end
function apply6(off, Q, X::AbstractMatrix{T}, k) where {T}
    x(a) = view(X, (a-1)*k+1:a*k, :)
    Y = similar(X)
    P = Dict((a, b) => off[(a, b)] * (x(a) + x(b)) for (a, b) in keys(off))
    for a in 1:3
        y = Q[a] * x(a)
        for b in 1:3
            b == a && continue
            y += P[minmax(a, b)]
        end
        Y[(a-1)*k+1:a*k, :] = y
    end
    return Y
end
relerr(A, B) = maximum(abs, A - B) / maximum(abs, B)
function compare(name, M64, k, X64)
    Y64 = M64 * X64
    off, Q = sym6(M64, k)
    e64 = relerr(apply6(off, Q, X64, k), Y64)
    M32 = Float32.(M64); X32 = Float32.(X64)
    off32, Q32 = sym6(M32, k)                           # the six operators formed in Float32 (as a device would hold them)
    off32b = Dict(kk => Float32.(v) for (kk, v) in sym6(M64, k)[1]); Q32b = [Float32.(v) for v in sym6(M64, k)[2]]
    e9 = relerr(Float64.(M32 * X32), Y64)
    e6 = relerr(Float64.(apply6(off32b, Q32b, X32, k)), Y64)
    # componentwise: the error of each output relative to its own column max
    @printf "%-44s Float64 6-vs-9 %.1e | Float32 err/max|y|: 9 products %.2e, 6 products %.2e (ratio %.2f)\n" name e64 e9 e6 e6 / e9
end
# near: the self table and a corner colleague, smooth-ish densities (a Chebyshev-decaying column) and random ones
k = 64
for (i, T) in enumerate(nt.reps[1:4])
    compare("near class $i, random density", T[1:3k, 1:3k], k, randn(rng, 3k, 200))
    compare("near class $i, positive density", T[1:3k, 1:3k], k, rand(rng, 3k, 200))
end
# M2L at p = 4 and 6 (multipoles: random, and those of random sources through the pinv)
for p in (4, 6)
    m = CubeKernelIndependent{3}(K; p=p)
    ops = F.level_operators(m, 0.25)
    N = length(ops.extra.small)
    A = F._cube_m2l_matrix(K, ops.extra, 0.25, SVector(2, 1, 0))[1:3N, 1:3N]
    compare("M2L p=$p (2,1,0), random multipoles", A, N, randn(rng, 3N, 200))
    # multipoles of random point forces in the unit box (width 0.25), through the upward check and pinv
    src = [(@SVector(rand(rng, 3)) .- 0.5) * 0.25 for _ in 1:50]
    Xs = zeros(3N, 200)
    for c in 1:200
        f = [@SVector randn(rng, 3) for _ in 1:50]
        chk = zeros(3 * length(ops.extra.large))
        for (j, y) in enumerate(ops.extra.large)
            v = sum(K(src[i], y) * f[i] for i in 1:50)
            for a in 1:3
                chk[(a-1)*length(ops.extra.large)+j] = v[a]
            end
        end
        mp = Matrix(ops.extra.P_up) * chk
        Xs[:, c] = mp[1:3N]
    end
    compare("M2L p=$p (2,1,0), multipoles of point forces", A, N, Xs)
end
