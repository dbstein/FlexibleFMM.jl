# The four-field (Tornberg–Greengard) far field of the Stokeslet box code, prototyped out of tree on the host in Float64:
# Laplace's far field (the box code's own S2M, passes and locals, `CubeKernelIndependent{3}(Laplace3D(); p)`) of the
# four densities f₁, f₂, f₃ and y·f (global coordinates, the density's node values), its value and gradient at the
# nodes from the local equivalent densities, combined as u_a = ½[φ_a − Σ_b x_b ∂_a φ_b + ∂_a φ₄]. Against the
# Stokeslet's own far field at the same p, both against the Stokeslet's at p = pref, at the nodes, over max|u|.
#     julia --project=. -t 8 bench/volume/stokes_split/tg_far.jl [problems=flow,aniso,multi] [ps=4,6,8,10] [pref=14]
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf
import Logging
const FM = FlexibleFMM
include(joinpath(@__DIR__, "..", "error_model", "problems.jl"))
args = Dict(split(a, "="; limit=2) for a in ARGS)
problems = split(get(args, "problems", "flow,aniso,multi"), ",")
ps = parse.(Int, split(get(args, "ps", "4,6,8,10"), ","))
pref = parse(Int, get(args, "pref", "14"))
quiet(g) = Logging.with_logger(g, Logging.NullLogger())
S, L = Stokeslet3D(), Laplace3D()

# the identity, pointwise
let maxe = 0.0
    for _ in 1:1000
        y, x, f = SVector{3}(randn(3)), SVector{3}(randn(3)), SVector{3}(randn(3))
        u = S(y, x) * f
        φ = [L(y, x) * f[b] for b in 1:3]; ∇φ = [FM.gradient_t(L, y, x) * f[b] for b in 1:3]
        ∇φ4 = FM.gradient_t(L, y, x) * dot(y, f)
        tg = SVector{3}(ntuple(a -> 0.5 * (φ[a] - sum(x[b] * ∇φ[b][a] for b in 1:3) + ∇φ4[a]), 3))
        maxe = max(maxe, norm(tg - u) / norm(u))
    end
    @printf("identity, 1000 random pairs: largest relative difference %.1e\n", maxe)
end

# the far field alone at the nodes, and the workspace (its locals)
function far_only(bc, fv)
    ws = FM.BoxWorkspace(bc, eltype(fv))
    FM._set_densities!(ws, bc, fv)
    FM.upward_pass!(ws.state, bc.fmm, FM.VolumeS2M(bc, ws))
    FM.downward_pass!(ws.state, bc.fmm)
    u = similar(fv)
    FM._far!(u, bc, ws)
    return u, ws
end
# Laplace's far value and gradient at the nodes from the locals: 4 × (q³ × leaves) (value, ∂₁, ∂₂, ∂₃)
function far_grad(bc, ws)
    f = bc.fmm
    n = length(bc.xhat)
    out = [zeros(n, length(bc.leaves)) for _ in 1:4]
    chk = true
    for l in 3:FM.nlevels(f)
        cols = bc.level_columns[l]
        isempty(cols) && continue
        w = FM.width(f.tree, l)
        ys = f.ops[l].extra.ysoa
        N = size(ys, 1)
        G = [zeros(n, N) for _ in 1:4]
        for k in 1:N, i in 1:n
            s = SVector{3}(ys[k, 1], ys[k, 2], ys[k, 3]); t = bc.xhat[i] * (w / 2)
            G[1][i, k] = L(s, t)
            g = FM.gradient_t(L, s, t)
            G[2][i, k] = g[1]; G[3][i, k] = g[2]; G[4][i, k] = g[3]
        end
        chk && (@printf("  L2T check at level %d: %.1e\n", l, norm(G[1] - bc.L2T[l]) / norm(bc.L2T[l])); chk = false)
        Lc = ws.state.locals[:, f.leaf_nodes[l]]
        for j in 1:4
            out[j][:, cols] = G[j] * Lc
        end
    end
    return out
end
nodemax(U, C=3) = (n = size(U, 1) ÷ C; maximum(sqrt(sum(U[a*n+k, j]^2 for a in 0:C-1)) for j in axes(U, 2) for k in 1:n))

for pname in problems, (q, t) in ((6, 1e-3), (8, 1e-5))
    F = FLOWS[pname]
    bc0 = quiet(() -> BoxCode(CubeKernelIndependent{3}(S; p=4), F; bbox=BOX, tol=t, order=q, threaded=true))
    tree, dens = bc0.fmm.tree, bc0.density
    nt = FM.near_tables(S, Val(3), q)
    mk(K, p, d) = FM._boxcode(CubeKernelIndependent{3}(K; p=p), tree, q, d, 1e-6, 1.0, 0; tables=K === S ? nt : FM.near_tables(L, Val(3), q))
    tref = @elapsed begin
        bref = mk(S, pref, dens)
        umax = nodemax(volume_potential(bref))
        uref, _ = far_only(bref, dens)
    end
    n = q^3
    Y = FM.box_nodes(bc0)                                            # q³ × leaves of SVector, the global nodes
    fl = [dens[(a-1)*n+1:a*n, :] for a in 1:3]
    g = [dot(Y[i, c], SVector(fl[1][i, c], fl[2][i, c], fl[3][i, c])) for i in 1:n, c in axes(dens, 2)]
    @printf("%-6s q %d tol %.0e | leaves %5d | max|u| %.4e | reference p %d in %.0f s\n", pname, q, t, size(dens, 2), umax, pref, tref)
    for p in ps
        bS = mk(S, p, dens)
        uS, _ = far_only(bS, dens)
        bL = mk(L, p, fl[1])
        fg = map(d -> (ws = far_only(bL, d)[2]; far_grad(bL, ws)), [fl; [g]])   # per density: value, ∂₁, ∂₂, ∂₃
        uT = similar(uS)
        for c in axes(dens, 2), i in 1:n
            x = Y[i, c]
            for a in 1:3
                uT[(a-1)*n+i, c] = 0.5 * (fg[a][1][i, c] - sum(x[b] * fg[b][1+a][i, c] for b in 1:3) + fg[4][1+a][i, c])
            end
        end
        eS = nodemax(uS - uref) / umax
        eT = nodemax(uT - uref) / umax
        @printf("  p %2d | far error over max|u|: Stokeslet %.3e, four fields %.3e (%.2fx)\n", p, eS, eT, eT / eS)
        flush(stdout)
    end
end
