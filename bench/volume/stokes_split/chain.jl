# One far translation of the cube method, Stokes (3N+1 multipole, as the box code) against
# Tornberg–Greengard (four Laplace multipoles, Ψ relative to the box centre, shifted at the M2L,
# the velocity from Φ, ∇Φ, ∇Ψ at the targets): upward check → pinv → M2L → pinv → targets.
# Float64, and Float32 the way the device holds it (operators formed in Float64 and rounded,
# the data in Float32: multipole, M2L product, folded L2T product).
#   julia --project=. -t 1 bench/volume/stokes_split/chain.jl
using FlexibleFMM, LinearAlgebra, StaticArrays, Random, Printf
BLAS.set_num_threads(1)
const F = FlexibleFMM
const K = Stokeslet3D(); const KL = Laplace3D()
const c4 = 1 / (4π)
w = 1.0
rng = MersenneTwister(7)
cm(v::Vector{<:SVector{3}}) = vcat([getindex.(v, a) for a in 1:3]...)       # component major
function gradmat(src, tgt, i)                                              # ∂_{x_i} of 1/(4π|x − s|)
    A = zeros(length(tgt), length(src))
    for (s, y) in enumerate(src), (j, x) in enumerate(tgt)
        d = x - y
        A[j, s] = -c4 * d[i] / norm(d)^3
    end
    A
end
rel(u, ue) = maximum(norm.(u .- ue)) / maximum(norm.(ue))
tov(x, nt) = [SVector(x[j], x[nt+j], x[2nt+j]) for j in 1:nt]

for p in (4, 6, 8)
    m = CubeKernelIndependent{3}(K; p=p); ops = F.level_operators(m, w); e = ops.extra
    mL = CubeKernelIndependent{3}(KL; p=p); opsL = F.level_operators(mL, w); eL = opsL.extra
    N = length(e.small)
    Pup, Pdn = Matrix(e.P_up), Matrix(e.P_down)
    PupL, PdnL = Matrix(eL.P_up), Matrix(eL.P_down)
    for o in (SVector(2, 0, 0), SVector(2, 2, 2), SVector(3, 1, 0))
        cs = SVector{3,Float64}(o) * w                       # the source box at o·w, the target box at 0 (_cube_m2l_matrix)
        A = F._cube_m2l_matrix(K, e, w, o)
        AL = F._cube_m2l_matrix(KL, eL, w, o)
        worst = zeros(4)
        for trial in 1:4
            ns, nt = 300, 400
            y = [(@SVector(rand(rng, 3)) .- 0.5) * w for _ in 1:ns]         # relative to the source centre
            f = [@SVector randn(rng, 3) for _ in 1:ns]
            x = [(@SVector(rand(rng, 3)) .- 0.5) * w for _ in 1:nt]         # relative to the target centre (0)
            ue = [sum(K(cs + y[s], x[j]) * f[s] for s in 1:ns) for j in 1:nt]
            # Stokes chain
            Mst = Pup * (F._rep_velocity_matrix(K, y, zero(cs), w, e.large)[:, 1:3ns] * cm(f))     # (3N+1): check of the forces only
            Tst = kernel_matrix(K, e.large, x) * Pdn                                             # folded L2T
            u64 = tov(Tst * (A * Mst), nt)
            u32 = tov(Float64.(Float32.(Tst) * (Float32.(A) * Float32.(Mst))), nt)
            # TG chain: Φ_k from f_k, Ψ from (y − c_s)·f, relative to the source centre
            CL = kernel_matrix(KL, y, eL.large)
            q = hcat([getindex.(f, k) for k in 1:3]..., [dot(y[s], f[s]) for s in 1:ns])
            M = PupL * (CL * q)                                  # N × 4
            V = kernel_matrix(KL, eL.large, x); G = [gradmat(eL.large, x, i) for i in 1:3]
            X = [getindex.(x, k) for k in 1:3]
            # folded L2T: u_i = ½[Φ_i − Σ_k x_k ∂_iΦ_k + ∂_iΨ], each block times P_down
            Ttg = zeros(3nt, 4N)
            for i in 1:3
                rows = (i-1)*nt+1:i*nt
                for k in 1:3
                    Ttg[rows, (k-1)*N+1:k*N] = 0.5 * ((i == k ? V : zero(V)) - Diagonal(X[k]) * G[i]) * PdnL
                end
                Ttg[rows, 3N+1:4N] = 0.5 * G[i] * PdnL
            end
            function tg(M, A, T, ::Type{R}) where {R}
                Mr = R.(M)
                Mr[:, 4] .+= R(cs[1]) .* Mr[:, 1] .+ R(cs[2]) .* Mr[:, 2] .+ R(cs[3]) .* Mr[:, 3]   # Ψ_{c_t} = Ψ_{c_s} + (c_s − c_t)·Φ
                PL = R.(A) * Mr
                tov(Float64.(R.(T) * vec(PL)), nt)
            end
            v64 = tg(M, AL, Ttg, Float64); v32 = tg(M, AL, Ttg, Float32)
            worst .= max.(worst, [rel(u64, ue), rel(v64, ue), rel(u32, u64), rel(v32, v64)])
        end
        @printf "p=%d o=%s: truncation (F64 vs exact) Stokes %.2e  TG %.2e (×%.2f) | Float32 rounding Stokes %.2e  TG %.2e\n" p string(Tuple(o)) worst[1] worst[2] worst[2] / worst[1] worst[3] worst[4]
    end
end
