using KernelAbstractions: CPU

# ---- the planner's error model ----
#
# For `CubeKernelIndependent{3}` with `Laplace3D` or `Stokeslet3D`, the error of a box code off the nodes (through the
# leaves' interpolants; for the Stokeslet the Euclidean norm of the error), over S, is predicted as
#
#     E/S ≈ κ(basis, q)·η + (far(p) + ρ(T, q))·max|u|/S
#
# with η the refinement's measure of its tree (`_refine`), max|u| the potential's largest value at the nodes (its
# largest norm), and S = ĝ₆·m BoxCode's scale at order 6 (ĝ₆ the kernel's). At another order the scale is ĝ_q·m with
# ĝ_q/ĝ₆ in [1, 1.039] for q ≥ 6 (the potential of the unit box at the node nearest its center, in closed form; the
# Stokeslet's up to 1.028 at order 12), so in units of that order's scale the prediction is high by at most that much. The tables are measured (2026-12-07) and rounded up at the third digit:
#
# - κ: the error of the tree alone off the nodes (the exact u at the nodes, projected onto the basis, through the
#   leaves' interpolants at q³ first-kind Chebyshev and 64 random points per leaf) over S·η, over the trees of four
#   problems (Gaussians of widths 0.09 and 0.008; a Gaussian wave packet, k = (25, 10, 5); a Gaussian of width 0.03
#   off center; an anisotropic Gaussian, widths 0.09, 0.035, 0.015; tol from 1e-2 down by half-decades, each distinct
#   tree once): the largest, and the 90% quantile. Per order, for the tensor basis and for total degree q + 1 … q + 3.
# - far: the far field's error over max|u| (p against 14 on the same tree, the largest over the same problems; it
#   does not depend on the order, the basis or the depth). Beyond p = 12 the method's envelope (`method_tolerance`),
#   above the measured values by 1.3 to 2.7 where both exist.
# - ρ: the device's rounding in Float32 off the nodes over max|u| (Metal), the largest over the same problems and
#   three others, made nondecreasing in q; at orders 11 and 12 CUDA's (an RTX A6000, 2026-12-14, 4.58e-6 against
#   Metal's 3.6e-6 and 4.01e-6; at 6 to 10 CUDA's is below Metal's: bench/volume/error_model/logs/rho32_laplace_cuda.log).
#   It does not depend on p up to 8; at p = 10 it is 2 to 10 times larger, more than p = 8's far field leaves to
#   gain, so Float32 stops at p = 8. In Float64 it is 0.

# (n - q, or nothing for the tensor basis; q) => (largest, 90%)
const _PLAN_KAPPA = Dict{Tuple{Union{Nothing,Int},Int},NTuple{2,Float64}}(
    (nothing, 6) => (0.145, 0.093), (nothing, 7) => (0.144, 0.0764), (nothing, 8) => (0.14, 0.0763),
    (nothing, 9) => (0.112, 0.0759), (nothing, 10) => (0.096, 0.0501), (nothing, 11) => (0.0848, 0.0449),
    (nothing, 12) => (0.073, 0.0478), (nothing, 13) => (0.0782, 0.0336), (nothing, 14) => (0.059, 0.0373),
    (nothing, 16) => (0.0336, 0.02),
    (1, 6) => (0.172, 0.113), (1, 7) => (0.205, 0.132), (1, 8) => (0.262, 0.125), (1, 9) => (0.229, 0.12),
    (1, 10) => (0.24, 0.0819), (1, 11) => (0.248, 0.098), (1, 12) => (0.247, 0.105), (1, 13) => (0.11, 0.0787),
    (1, 14) => (0.111, 0.0889), (1, 16) => (0.102, 0.0609),
    (2, 6) => (0.148, 0.0997), (2, 7) => (0.147, 0.0822), (2, 8) => (0.156, 0.0702), (2, 9) => (0.117, 0.0705),
    (2, 10) => (0.145, 0.0737), (2, 11) => (0.193, 0.0807), (2, 12) => (0.108, 0.0815), (2, 13) => (0.103, 0.0702),
    (2, 14) => (0.0876, 0.0688), (2, 16) => (0.0675, 0.0383),
    (3, 6) => (0.145, 0.093), (3, 7) => (0.145, 0.0777), (3, 8) => (0.138, 0.0754), (3, 9) => (0.124, 0.071),
    (3, 10) => (0.0762, 0.0519), (3, 11) => (0.0611, 0.0492), (3, 12) => (0.0878, 0.0582), (3, 13) => (0.0698, 0.0538),
    (3, 14) => (0.0696, 0.0597), (3, 16) => (0.0503, 0.035))
# p => far(p)
const _PLAN_FAR = Dict(4 => 3.72e-4, 6 => 4.34e-6, 8 => 8.25e-8, 10 => 1.49e-9, 12 => 3.14e-11)
# q => ρ(Float32, q), p ≤ 8
const _PLAN_RHO32 = Dict(6 => 3.34e-6, 7 => 3.34e-6, 8 => 3.34e-6, 9 => 3.34e-6, 10 => 3.6e-6, 11 => 4.58e-6,
                         12 => 4.58e-6, 13 => 4.71e-6, 14 => 6.3e-6, 16 => 8.57e-6)

# The Stokeslet's (`Stokeslet3D`), measured 2026-12-10 by bench/volume/error_model (its README; the logs there) as
# above, with the calibration problems as Stokes flows (u = ∇ψ × e for the Laplace problem's u = ψ, a Gaussian
# pressure), at the orders 6 to 12 (its tables of order 12 take 4.4 GB, 46 s; 14 would take 12 GB): κ on the host,
# far(p) against p = 14 at order 6 (it ends at p = 12: `_far`), and ρ on an RTX A6000 (CUDA, Float32) over the
# problems, flow and many. ρ grows with p, unlike Laplace's: 2e-6 to 7.5e-6 at p = 4 and 6, 3.65e-5 at p = 8 (the
# block translations off, above their cap), the far field's rounding (in Float64 alike, the Stokeslet's operators
# amplifying it), so it is per (q, p). At p = 8 it falls with the order at tol = 1e-3 (1.8e-5 at 12), the trees
# shallower; it is made nondecreasing in q as well, for the deeper trees of smaller tolerances.
const _PLAN_KAPPA_STOKES = Dict{Tuple{Union{Nothing,Int},Int},NTuple{2,Float64}}(
    (nothing, 6) => (0.202, 0.158), (nothing, 7) => (0.183, 0.154), (nothing, 8) => (0.175, 0.121),
    (nothing, 9) => (0.182, 0.104), (nothing, 10) => (0.124, 0.0962), (nothing, 11) => (0.0887, 0.0636),
    (nothing, 12) => (0.125, 0.0666),
    (1, 6) => (0.277, 0.203), (1, 7) => (0.832, 0.21), (1, 8) => (0.512, 0.235), (1, 9) => (0.286, 0.188),
    (1, 10) => (0.333, 0.181), (1, 11) => (0.279, 0.174), (1, 12) => (0.218, 0.155),
    (2, 6) => (0.205, 0.164), (2, 7) => (0.198, 0.143), (2, 8) => (0.188, 0.124), (2, 9) => (0.129, 0.109),
    (2, 10) => (0.148, 0.121), (2, 11) => (0.167, 0.122), (2, 12) => (0.175, 0.128),
    (3, 6) => (0.202, 0.158), (3, 7) => (0.184, 0.156), (3, 8) => (0.172, 0.119), (3, 9) => (0.171, 0.104),
    (3, 10) => (0.162, 0.109), (3, 11) => (0.109, 0.0878), (3, 12) => (0.151, 0.107))
const _PLAN_FAR_STOKES = Dict(4 => 2.16e-3, 6 => 5.37e-5, 8 => 8.61e-7, 10 => 3.16e-8, 12 => 1.23e-9)
# (q, p) => ρ(Float32, q, p): the largest over the trees (of tol = 1e-3) of the orders ≤ q and p ≤ p
const _PLAN_RHO32_STOKES = Dict{Tuple{Int,Int},Float64}(
    (6, 4) => 2.02e-6, (7, 4) => 2.47e-6, (8, 4) => 3.42e-6, (9, 4) => 3.88e-6, (10, 4) => 4.83e-6, (11, 4) => 7.53e-6,
    (12, 4) => 7.53e-6,
    (6, 6) => 6.24e-6, (7, 6) => 6.68e-6, (8, 6) => 6.68e-6, (9, 6) => 6.68e-6, (10, 6) => 6.68e-6, (11, 6) => 7.53e-6,
    (12, 6) => 7.53e-6,
    (6, 8) => 3.65e-5, (7, 8) => 3.65e-5, (8, 8) => 3.65e-5, (9, 8) => 3.65e-5, (10, 8) => 3.65e-5, (11, 8) => 3.65e-5,
    (12, 8) => 3.65e-5)
# the Stokeslet's ĝ₆: a component's largest row sum of the order-6 self table, 2/3 of Laplace's (∫ r₁²/r³ = ∫ 1/(3r)
# over a cube about its center)
const _GHAT6_STOKES = 0.12158790133865761

# The black box (`BlackBox`, its compressed translations) in the box code: κ is the tree's, the same; its far field
# has two parts, the interpolation's at p (`far`) and the compression's at the cutoff c of its translations (their
# singular values above c times the largest, `_bb_with_floor`: c no finer than its own, a hundredth of its interpolation
# error), at most `comp`·c of max|u|; and ρ in Float32 per (q, p). The planner gives the compression a share of tol,
# each of `_BB_PLAN_SHARES` an option of its own (its cutoff `_bb_plan_cut`): the translations' cost grows as the
# cutoff falls (on an RTX A6000, Laplace at p = 8, their cost per pair 10 times as large at its own cutoff, 8.7e-8,
# as at 1e-3), and a larger share leaves less of tol to the tree. Measured 2026-12-14 by bench/volume/error_model (far_bb.jl, rho32.jl
# with method=bb; the logs there), the Stokeslet's at p = 11 and 12 on 2026-12-15: far(p) against the cube at p = 14
# on the same trees, order 6, at its own cutoff, the largest over the four problems at tol = 1e-3 and 1e-5, rounded
# up at the third digit; comp at p = 10 (Laplace; the Stokeslet's 8 and 12) and the cutoffs 3e-4 to 3e-8, the
# largest error over the cutoff where the compression's error is above the interpolation's (Laplace 1.35 to 1.7, and
# 2.0 at 3e-8 with its interpolation's 2.1e-8; the Stokeslet's 1.23 and 1.33 at 3e-4 and 3e-5 at p = 8, its
# interpolation's 7.4e-6 above the finer ones, and 1.66, 1.95 and 2.26 at 3e-6, 3e-7 and 3e-8 at p = 12, its
# interpolation's 1.5e-8 below, all on the anisotropic problem, the others' at most 1.0); ρ on an RTX A6000.
# The black box needs about two more p than the cube for its far field (Laplace's 1.8e-5 at p = 6 against the cube's
# 4.3e-6), the Stokeslet's eight to twelve times the cube's at p = 8, 10 and 12 (its even p no better than the odd
# below at 8 and 10; at 12, 3.7 times better than at 11).
const _PLAN_FAR_BB = Dict(3 => 4.49e-3, 4 => 8.08e-4, 5 => 1.37e-4, 6 => 1.83e-5, 7 => 4.41e-6, 8 => 5.0e-7,
                          9 => 1.43e-7, 10 => 2.12e-8, 11 => 7.15e-9, 12 => 7.98e-10)
const _PLAN_FAR_BB_STOKES = Dict(3 => 1.31e-2, 4 => 2.31e-3, 5 => 5.41e-4, 6 => 9.31e-5, 7 => 1.57e-5, 8 => 7.39e-6,
                                 9 => 7.46e-7, 10 => 3.82e-7, 11 => 5.74e-8, 12 => 1.54e-8)
const _PLAN_COMP_BB = 2.0
const _PLAN_COMP_BB_STOKES = 2.3
# (q, p) => ρ(Float32, q, p) as the Stokeslet's (odd p measured as the even p above: its neighbours' larger)
const _PLAN_RHO32_BB = Dict{Tuple{Int,Int},Float64}(
    (6, 4) => 2.34e-06, (7, 4) => 2.34e-06, (8, 4) => 3.02e-06, (9, 4) => 3.02e-06, (10, 4) => 3.09e-06, (11, 4) => 4.52e-06, (12, 4) => 4.52e-06,
    (6, 5) => 2.34e-06, (7, 5) => 2.34e-06, (8, 5) => 3.02e-06, (9, 5) => 3.02e-06, (10, 5) => 3.09e-06, (11, 5) => 4.59e-06, (12, 5) => 4.59e-06,
    (6, 6) => 2.34e-06, (7, 6) => 2.34e-06, (8, 6) => 3.02e-06, (9, 6) => 3.02e-06, (10, 6) => 3.09e-06, (11, 6) => 4.59e-06, (12, 6) => 4.59e-06,
    (6, 7) => 2.34e-06, (7, 7) => 2.34e-06, (8, 7) => 3.02e-06, (9, 7) => 3.02e-06, (10, 7) => 3.1e-06, (11, 7) => 4.59e-06, (12, 7) => 4.59e-06,
    (6, 8) => 2.34e-06, (7, 8) => 2.34e-06, (8, 8) => 3.02e-06, (9, 8) => 3.02e-06, (10, 8) => 3.1e-06, (11, 8) => 4.59e-06, (12, 8) => 4.59e-06)
# the Stokeslet's, measured at the even orders and p (the odd ones as the even above, the table nondecreasing);
# below the cube's at p = 8 (3.65e-5), whose parent pairs are off there
const _PLAN_RHO32_BB_STOKES = Dict{Tuple{Int,Int},Float64}(
    (6, 4) => 3.4e-06, (7, 4) => 3.71e-06, (8, 4) => 3.71e-06, (9, 4) => 4.86e-06, (10, 4) => 4.86e-06, (11, 4) => 6.8e-06, (12, 4) => 6.8e-06,
    (6, 5) => 3.93e-06, (7, 5) => 3.93e-06, (8, 5) => 3.93e-06, (9, 5) => 5.22e-06, (10, 5) => 5.22e-06, (11, 5) => 6.8e-06, (12, 5) => 6.8e-06,
    (6, 6) => 3.93e-06, (7, 6) => 3.93e-06, (8, 6) => 3.93e-06, (9, 6) => 5.22e-06, (10, 6) => 5.22e-06, (11, 6) => 6.8e-06, (12, 6) => 6.8e-06,
    (6, 7) => 3.93e-06, (7, 7) => 3.93e-06, (8, 7) => 3.93e-06, (9, 7) => 5.25e-06, (10, 7) => 5.25e-06, (11, 7) => 6.8e-06, (12, 7) => 6.8e-06,
    (6, 8) => 3.93e-06, (7, 8) => 3.93e-06, (8, 8) => 3.93e-06, (9, 8) => 5.25e-06, (10, 8) => 5.25e-06, (11, 8) => 6.8e-06, (12, 8) => 6.8e-06)
# the shares of tol the planner may give the black box's compression
const _BB_PLAN_SHARES = (0.1, 0.3, 0.6)

# the error model of a kernel: (κ, far, ρ in Float32, ĝ₆; the black box's far, comp and ρ in Float32)
_plan_model(::Laplace3D{Float64,PreciseMath}) = (kappa=_PLAN_KAPPA, far=_PLAN_FAR, rho32=_PLAN_RHO32, ghat6=_GHAT6,
                                                 bb=(far=_PLAN_FAR_BB, comp=_PLAN_COMP_BB, rho32=_PLAN_RHO32_BB))
_plan_model(::Stokeslet3D{Float64,PreciseMath}) =
    (kappa=_PLAN_KAPPA_STOKES, far=_PLAN_FAR_STOKES, rho32=_PLAN_RHO32_STOKES, ghat6=_GHAT6_STOKES,
     bb=(far=_PLAN_FAR_BB_STOKES, comp=_PLAN_COMP_BB_STOKES, rho32=_PLAN_RHO32_BB_STOKES))
_plan_model(K) = throw(ArgumentError("plan_boxcode is calibrated for Laplace3D() and Stokeslet3D() with CubeKernelIndependent{3} alone"))
# the kernels the planner is calibrated for, by name (the wisdom's `kernel`)
const _PLAN_KERNELS = Dict("Laplace3D" => Laplace3D(), "Stokeslet3D" => Stokeslet3D())
_kernel_name(K) = string(nameof(typeof(K)))

function _kappa(q::Int, degree::Union{Nothing,Int}, aggressive::Bool, K=Laplace3D())
    v = get(_plan_model(K).kappa, (degree === nothing ? nothing : degree - q, q), nothing)
    v === nothing && throw(ArgumentError("no planner calibration of $(_kernel_name(K)) at order $q" *
                                         (degree === nothing ? "" : " with degree $degree")))
    return aggressive ? v[2] : v[1]
end
# beyond the measured p, the method's envelope (`method_tolerance`) at the even p above them, where it bounds the
# measured values: Laplace's, by 1.3 to 2.7; the Stokeslet's is below its measured far field at p = 4, 6, 10 and 12
# (by up to 2.3 times, at 12), and its far field ends at the measured p = 12
function _far(p::Int, K=Laplace3D(), method::Symbol=:cube)
    if method === :bb
        v = get(_plan_model(K).bb.far, p, nothing)
        v === nothing && throw(ArgumentError("no planner calibration of the black box's far field of $(_kernel_name(K)) at p = $p"))
        return v
    end
    far = _plan_model(K).far
    haskey(far, p) && return far[p]
    _far_beyond(far, K, p) && return _delivered(CubeKernelIndependent{3}, K, p)
    throw(ArgumentError("no planner calibration of the far field of $(_kernel_name(K)) at p = $p"))
end
_far_beyond(far, K, p::Int) = p > maximum(keys(far)) && iseven(p) &&
                              all(v <= _delivered(CubeKernelIndependent{3}, K, q) for (q, v) in far)
_rho(::Type{Float64}, q::Int, p::Int, K=Laplace3D(), method::Symbol=:cube) = (_plan_model(K); 0.0)
function _rho(::Type{Float32}, q::Int, p::Int, K=Laplace3D(), method::Symbol=:cube)
    m = _plan_model(K)
    v = _rho32(method === :bb ? m.bb.rho32 : m.rho32, q, p)
    v === nothing && throw(ArgumentError("no planner calibration of $(method === :bb ? "the black box with " : "")" *
                                         "$(_kernel_name(K)) in Float32 at order $q and p = $p"))
    return v
end
# ρ in Float32 from a table by order (p ≤ 8 alike), or by order and p; `nothing` where it has none
_rho32(t::Dict{Int,Float64}, q::Int, p::Int) = p <= 8 ? get(t, q, nothing) : nothing
_rho32(t::Dict{Tuple{Int,Int},Float64}, q::Int, p::Int) = get(t, (q, p), nothing)
_rho(::Type{T}, q::Int, p::Int, K=Laplace3D(), method::Symbol=:cube) where {T} = throw(ArgumentError("no planner calibration of $T"))
# whether `_far(p, K, method)` and `_rho(T, q, p, K, method)` are calibrated
function _modeled(::Type{T}, q::Int, p::Int, K=Laplace3D(), method::Symbol=:cube) where {T}
    m = _plan_model(K)
    method === :bb && return haskey(m.bb.far, p) && (T === Float64 || (T === Float32 && _rho32(m.bb.rho32, q, p) !== nothing))
    return (haskey(m.far, p) || _far_beyond(m.far, K, p)) &&
           (T === Float64 || (T === Float32 && _rho32(m.rho32, q, p) !== nothing))
end
# the black box's cutoff for tol at max|u|/S = uS: its compression's error the share θ of tol·S (at most 1e-2)
_bb_plan_cut(tol::Real, uS::Real, K, θ::Real) = min(1e-2, θ * tol / (_plan_model(K).bb.comp * uS))

# the predicted error off the nodes over S (above) of the box code of order q in the basis of `degree` on a tree of
# measure η, with the method's p (the cube's, or with `method = :bb` the black box's at the cutoff `cut`), in
# arithmetic T, for max|u|/S = `umax_over_S`; `aggressive` takes κ's 90% quantile
function _predicted_error(q::Int, degree::Union{Nothing,Int}, η::Real, p::Int, umax_over_S::Real, ::Type{T};
                          aggressive::Bool=false, kernel=Laplace3D(), method::Symbol=:cube, cut::Real=0.0) where {T}
    c = method === :bb ? _plan_model(kernel).bb.comp * cut : 0.0
    return _kappa(q, degree, aggressive, kernel) * η + (_far(p, kernel, method) + _rho(T, q, p, kernel, method) + c) * umax_over_S
end

# ---- the planner's cost model: the work of an application, counted on the tree alone ----
#
# A box code's time is a sum over its stages, each linear in units of work that the tree alone gives, with the leaf
# rows of the basis (`_leaf_rows`: q^D values, or with a degree that many coefficients, per component, C·that for C
# components); the coefficients are the wisdom's (below). The units are those the box code lists and cuts, by the
# same functions.

# leaves; boxes with children (M2M); boxes of the levels ≥ 3 (M2L, L2L); the M2L pairs (for a box of level ≥ 3, the
# children of its parent's refined colleagues, the parent included, that are not its own colleagues); the widest level
function _tree_counts(tree::Tree{D}) where {D}
    nc = 1 << D
    L = nlevels(tree)
    m2l = 0
    for l in 3:L, B in tree.level_range[l]
        p = tree.parent[B]
        m2l += nc * count(k -> (C = tree.colleagues[k, p]; C != 0 && has_children(tree, C)), axes(tree.colleagues, 1)) -
               count(!=(0), view(tree.colleagues, :, B))
    end
    return (leaves=count(tree.leaf), nonleaf=count(i -> has_children(tree, i), 1:nnodes(tree)),
            boxes3=sum(l -> length(tree.level_range[l]), 3:L; init=0), m2l=m2l, widest=maximum(length, tree.level_range))
end

# The host box code with `rows` rows per leaf and method m: the tree's counts, the near field's pairs (as `_boxcode`
# lists them, by class of tables) and its products (`calls`: one per class and piece of the workspace, as
# `BoxWorkspace` cuts them)
function _host_counts(tree::Tree{D}, m::AbstractMethod, rows::Int) where {D}
    t = _tree_counts(tree)
    _, class, _ = _table_classes(near_kernel(m), Val(D))
    if D == 2                                    # every table a class of its own (`_boxcode`, `expand_tables`)
        ts = findall(!=(0), class)
        class[ts] = 1:length(ts)
    end
    ncol = 3^D
    nc = 1 << D
    self = self_colleague_slot(Val(D))
    npairs = zeros(Int, maximum(class))
    for B in 1:nnodes(tree)
        tree.leaf[B] || continue
        for k in 1:ncol
            C = tree.colleagues[k, B]
            C == 0 && continue
            if tree.leaf[C]
                npairs[class[k]] += 1
            else
                for j in 1:nc
                    npairs[class[ncol+(j-1)*ncol+k]] += 1
                end
            end
        end
        p = tree.parent[B]
        p == 0 && continue
        j = B - tree.child_first[p] + 1
        for k in 1:ncol
            C = tree.colleagues[k, p]
            (k == self || C == 0 || !tree.leaf[C]) && continue
            npairs[class[ncol*(1+nc)+(j-1)*ncol+k]] += 1
        end
    end
    ch = _box_chunk(rows, max(rows << D, multipole_length(m)), max(t.widest, maximum(npairs)))
    return (; t..., pairs=sum(npairs), calls=sum(n -> cld(n, ch), npairs))
end

# The device box code (`DeviceBoxCode`) with `rows` rows per leaf and method m: the tree's counts, the near field's
# GEMMs (of the colleagues' chunks, the pairs with a refined colleague and the pairs reversed) and their columns,
# padded as its buffers are, by part (`same`, of 3^D slices; `fine`, of 2^D; `coarse`, of a stack of 2^D tables)
function _device_counts(tree::Tree{D}, m::AbstractMethod, rows::Int, to=identity; near_chunk::Int=_near_chunk(Val(D), rows, to)) where {D}
    t = _tree_counts(tree)
    leaves = [i for l in 1:nlevels(tree) for i in tree.level_range[l] if tree.leaf[i]]    # by column, as `_boxcode`
    lists = _device_near_lists(tree, leaves, _slot_classes(near_kernel(m), Val(D)))
    n = length(leaves)
    pc = max(near_chunk, 3^D)
    fine = [_cut(f, pc) for f in lists.ff if length(f) > 1]
    coarse = [_cut(_runs(v), pc) for v in lists.cr if !isempty(v)]
    cols(chs) = sum(c -> sum(k -> _fine_len(pc, c, k), eachindex(c)), chs; init=0)
    return (; t..., gemms=length(1:near_chunk:n) + sum(length, fine; init=0) + sum(length, coarse; init=0),
            same=sum(a -> _near_len(near_chunk, n - a + 1), 1:near_chunk:n; init=0), fine=cols(fine), coarse=cols(coarse))
end

# ---- the wisdom: the unit costs of one machine ----
#
# The stages and their coefficients, by name (a basis's, a p's, or `shared`), in seconds, with r the leaf rows (of
# every component) and the counts above, for the wisdom's kernel:
#
#   host     near    near[1]·calls + near[2]·r²·pairs
#            dens    dens[1] + dens[2]·leaves                  the densities in (with a degree their coefficients, a product)
#            values  values[1] + values[2]·leaves              with a degree: the values out, a product
#            up      (s2m[1] + s2m[2]·r)·leaves + m2m[1] + m2m[2]·nonleaf
#            down    down[1] + down[2]·boxes3 + down[3]·m2l
#            far     (l2t[1] + l2t[2]·r)·leaves
#   device   io      io[1] + io[2]·leaves                      values in and out, densities, the far field's copy
#            near    3·launch[1]·gemms + near[1]·r²·(3^D·same + 2^D·(fine + coarse))
#            passes  pass[1] + pass[2]·m2l                     S2M, M2M, M2L, L2L, L2T
#   build    tables[1] + build[1]                              the near tables of the order; the rest of a build
#
# The black box (`bb`, per p and cutoff c: the wisdom's `bbs`) has the cube's basis costs (near, dens, values, io:
# the method does not enter them) and its own per (p, c), by the same names: on the host s2m, l2t, m2m and down as
# above; on a device passes = pass[1] + pass[2]·m2l + pass[3]·r·leaves (its S2M and L2T are r × p^D per leaf, measured
# at two orders); and build[1], its translations' operators (their SVDs). At a cutoff between those measured, piecewise
# linear in log c (`_interpolate`), held beyond: below the finest, its own cutoff (a hundredth of its interpolation
# error), the cost of the finest.
#
# A basis that was not measured takes its coefficients from those that were: `near` in r over every measured basis
# (the near field's products are r × r, whatever the basis), `tables` in the order over every measured basis, the
# others within its family in its size x (the tensor basis q^D, total degree r·q^D: the products A and V), the
# per-leaf entries (dens[2], values[2], io[2]) as rates per x. Piecewise linear in log x, of log y where both ends
# are positive, and held beyond the measured x: interpolated so, each of the 15 bases measured on 2026-12-07 (M3 Max)
# left out in turn predicted its unit trees within 0.95 to 1.04 (median) of its own coefficients, on the host and on
# Metal, but for the last order (16, 0.87 on the host, where its near field is held); extrapolated along the last
# segment, the host's noisy constants (dens[1]) went wild at the ends. So the calibration measures the ends.
#
# A kernel without wisdom of its own takes Laplace's (`_plan_wisdom`), scaled by s = C, its components: the near
# field's coefficient at its r (C times the basis's rows: its products are r × r whatever the kernel), the per-leaf
# products and the densities' moves (io, dens, values; S2M and L2T, against multipoles C times as long) times s, the
# translations (M2M, M2L, L2L: the passes) times s². On an RTX A6000 (CUDA, Float32, 2026-12-10), over 36 applications
# of the Stokeslet (the planner's three best per problem and tolerance; six flows, 1e-3 and 1e-4), the time predicted
# over the measured was 0.65 to 1.36 (median 1.12) with Laplace's wisdom so scaled, high on the large trees and low at
# p = 8, and 0.86 to 1.09 (median 1.00) with the Stokeslet's own (`calibrate_boxcode(kernel=Stokeslet3D())`, 41
# minutes).

"""
    BoxWisdom

The unit costs of the box code (`CubeKernelIndependent{3}` with `kernel`, `"Laplace3D"` or `"Stokeslet3D"`) on one
machine, as `calibrate_boxcode` measures them, for one backend (`"host"` for `BoxCode`, else the `DeviceBoxCode`'s
KernelAbstractions backend, as `"MetalBackend"`), thread count and BLAS (those of the host's products; `0` and
`""` on a device, whose products are its own) and element type. `meta` holds the machine's name, Julia's and the
package's versions and the date; the coefficients of the cost model's stages are by name, per measured basis
(`bases`: the order, and the degree or `nothing`), per `p` (`ps`) and `shared` by all.
"""
struct BoxWisdom
    backend::String
    threads::Int
    eltype::String
    blas::String
    meta::Dict{String,String}
    shared::Dict{String,Vector{Float64}}
    bases::Vector{Tuple{Int,Union{Nothing,Int}}}
    basis::Vector{Dict{String,Vector{Float64}}}
    ps::Vector{Int}
    perp::Vector{Dict{String,Vector{Float64}}}
    kernel::String
    bbs::Vector{Tuple{Int,Float64}}
    bbperp::Vector{Dict{String,Vector{Float64}}}
end
BoxWisdom(backend, threads, eltype, blas, meta, shared, bases, basis, ps, perp, kernel="Laplace3D") =
    BoxWisdom(backend, threads, eltype, blas, meta, shared, bases, basis, ps, perp, kernel, Tuple{Int,Float64}[],
              Dict{String,Vector{Float64}}[])
# the wisdom w with the black box's costs (bbs, bbperp)
_with_bb(w::BoxWisdom, bbs, bbperp) =
    BoxWisdom(w.backend, w.threads, w.eltype, w.blas, w.meta, w.shared, w.bases, w.basis, w.ps, w.perp, w.kernel,
              collect(Tuple{Int,Float64}, bbs), collect(Dict{String,Vector{Float64}}, bbperp))
function Base.show(io::IO, w::BoxWisdom)
    print(io, "BoxWisdom(", w.kernel == "Laplace3D" ? "" : "$(w.kernel), ", w.backend,
          w.threads > 0 ? ", $(w.threads) threads" : "", ", ", w.eltype, ", ",
          get(w.meta, "machine", "?"), ", ", get(w.meta, "date", "?"), ": ", length(w.bases), " bases, p ", join(w.ps, " "),
          isempty(w.bbs) ? "" : "; black box p $(join(sort!(unique(first.(w.bbs))), " "))", ")")
end
_is_host(w::BoxWisdom) = w.backend == "host"
# the coefficients each stage needs, and their lengths: of a basis (a total-degree one also `values`), of a p, shared
function _wisdom_names(w::BoxWisdom)
    _is_host(w) && return (basis=("near" => 2, "dens" => 2, "tables" => 1, "build" => 1), degree=("values" => 2,),
                           p=("s2m" => 2, "l2t" => 2, "m2m" => 2, "down" => 3), shared=(),
                           bb=("s2m" => 2, "l2t" => 2, "m2m" => 2, "down" => 3, "build" => 1))
    return (basis=("near" => 1, "io" => 2, "tables" => 1, "build" => 1), degree=(), p=("pass" => 2,), shared=("launch" => 1,),
            bb=("pass" => 3, "build" => 1))
end
function _check_wisdom(w::BoxWisdom)
    bad(s) = throw(ArgumentError("box code wisdom ($(w.kernel), $(w.backend), $(w.eltype)): $s"))
    haskey(_PLAN_KERNELS, w.kernel) || bad("no planner for this kernel")
    names = _wisdom_names(w)
    ok(c, req) = all(((n, k),) -> haskey(c, n) && length(c[n]) == k && all(x -> isfinite(x) && x >= 0, c[n]), req)
    (isempty(w.bases) || isempty(w.ps)) && bad("no basis or no p")
    (allunique(w.bases) && allunique(w.ps) && length(w.basis) == length(w.bases) && length(w.perp) == length(w.ps)) ||
        bad("a basis or p twice")
    for (b, c) in zip(w.bases, w.basis)
        ok(c, names.basis) && (b[2] === nothing || ok(c, names.degree)) || bad("the coefficients of basis $b")
    end
    all(c -> ok(c, names.p), w.perp) || bad("the coefficients of a p")
    ok(w.shared, names.shared) || bad("the shared coefficients")
    (allunique(w.bbs) && length(w.bbperp) == length(w.bbs) && all(((p, c),) -> p >= 2 && isfinite(c) && c > 0, w.bbs)) ||
        bad("the black box's p and cutoffs")
    all(c -> ok(c, names.bb), w.bbperp) || bad("the coefficients of the black box")
    return w
end

# the rows of a leaf of order q in the basis of `degree` (3D, one component), and the basis's size in its family
_basis_rows(q::Int, degree::Union{Nothing,Int}) = degree === nothing ? q^3 : length(coefficient_set(Val(3), q, degree))
# the components of the wisdom's kernel
_ncomp(w::BoxWisdom) = ncomp(_PLAN_KERNELS[w.kernel], Val(3))
_family_size(q::Int, degree::Union{Nothing,Int}) = degree === nothing ? Float64(q^3) : Float64(_basis_rows(q, degree) * q^3)

# y at x from the points (xs, ys): piecewise linear in log x, of log y where both ends are positive (else of y),
# held beyond the points; points at one x are averaged
function _interpolate(xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real}, x::Real)
    ux = sort(unique(Float64.(xs)))
    uy = [(s = [Float64(y) for (x0, y) in zip(xs, ys) if x0 == u]; sum(s) / length(s)) for u in ux]
    x <= ux[1] && return uy[1]
    x >= ux[end] && return uy[end]
    i = searchsortedlast(ux, x)
    t = log(x / ux[i]) / log(ux[i+1] / ux[i])
    a, b = uy[i], uy[i+1]
    return a > 0 && b > 0 ? a * (b / a)^t : a + t * (b - a)
end
# the coefficients of the basis of order q and `degree` for a kernel of C components: its own if measured (and C the
# wisdom's), else from the measured ones (above; the near field's at the rows of C components)
function _basis_costs(w::BoxWisdom, q::Int, degree::Union{Nothing,Int}, C::Int=_ncomp(w))
    Cw = _ncomp(w)
    i = findfirst(==((q, degree)), w.bases)
    i === nothing || C == Cw && return w.basis[i]
    fam = [j for j in eachindex(w.bases) if (w.bases[j][2] === nothing) == (degree === nothing)]
    isempty(fam) && throw(ArgumentError("no calibration of the $(degree === nothing ? "tensor" : "total-degree") basis"))
    r = C * _basis_rows(q, degree)
    xf = _family_size(q, degree)
    out = Dict{String,Vector{Float64}}()
    for (name, v) in w.basis[first(fam)]
        out[name] = map(eachindex(v)) do k
            if name == "near"
                _interpolate([Cw * _basis_rows(b...) for b in w.bases], [c[name][k] for c in w.basis], r)
            elseif i !== nothing
                w.basis[i][name][k]
            elseif name == "tables"
                _interpolate([b[1] for b in w.bases], [c[name][k] for c in w.basis], q)
            else
                rate = k == 2 && name in ("dens", "values", "io")
                xs = [_family_size(w.bases[j]...) for j in fam]
                y = _interpolate(xs, [w.basis[j][name][k] / (rate ? xs[a] : 1.0) for (a, j) in enumerate(fam)], xf)
                rate ? y * xf : y
            end
        end
    end
    return out
end
function _p_costs(w::BoxWisdom, p::Int)
    i = findfirst(==(p), w.ps)
    i === nothing && throw(ArgumentError("no calibration of the box code's cost at p = $p"))
    return w.perp[i]
end
# the black box's at p and the cutoff `cut` (above)
function _bb_costs(w::BoxWisdom, p::Int, cut::Real)
    is = [i for i in eachindex(w.bbs) if w.bbs[i][1] == p]
    isempty(is) && throw(ArgumentError("no calibration of the black box's cost at p = $p"))
    cs = [w.bbs[i][2] for i in is]
    return Dict{String,Vector{Float64}}(name => [_interpolate(cs, [w.bbperp[i][name][k] for i in is], cut) for k in eachindex(v)]
                                        for (name, v) in w.bbperp[is[1]])
end
# the black box's p of the wisdom
_bb_ps(w::BoxWisdom) = sort!(unique(first.(w.bbs)))

# The predicted time of one application of the box code of order q in the basis of `degree`, with p (the cube's, or
# with a cutoff `cut` the black box's), for a kernel of C components (the wisdom's, or scaled from it: above), on a
# tree of counts c (`_host_counts` or `_device_counts`, as the wisdom's backend, with the leaf rows), by stage
function _predicted_stages(w::BoxWisdom, q::Int, degree::Union{Nothing,Int}, p::Int, c, C::Int=_ncomp(w);
                           cut::Union{Nothing,Real}=nothing)
    b = _basis_costs(w, q, degree, C)
    P = cut === nothing ? _p_costs(w, p) : _bb_costs(w, p, cut)
    r = C * _basis_rows(q, degree)
    s = C / _ncomp(w)
    if _is_host(w)
        return (near=b["near"][1] * c.calls + b["near"][2] * r^2 * c.pairs,
                dens=s * (b["dens"][1] + b["dens"][2] * c.leaves),
                values=degree === nothing ? 0.0 : s * (b["values"][1] + b["values"][2] * c.leaves),
                up=s * (P["s2m"][1] + P["s2m"][2] * r) * c.leaves + s^2 * (P["m2m"][1] + P["m2m"][2] * c.nonleaf),
                down=s^2 * (P["down"][1] + P["down"][2] * c.boxes3 + P["down"][3] * c.m2l),
                far=s * (P["l2t"][1] + P["l2t"][2] * r) * c.leaves)
    end
    return (io=s * (b["io"][1] + b["io"][2] * c.leaves),
            near=3 * w.shared["launch"][1] * c.gemms + b["near"][1] * r^2 * (27 * c.same + 8 * (c.fine + c.coarse)),
            passes=P["pass"][1] + s^2 * P["pass"][2] * c.m2l + (cut === nothing ? 0.0 : s * P["pass"][3] * r * c.leaves))
end
_predicted_time(w::BoxWisdom, q::Int, degree::Union{Nothing,Int}, p::Int, c, C::Int=_ncomp(w); cut=nothing) =
    sum(_predicted_stages(w, q, degree, p, c, C; cut=cut))
# the predicted time of a build from the tree (the refinement apart): the tables of C components take about C² times;
# the black box's (with `cut`) adds its operators', also
function _predicted_build(w::BoxWisdom, q::Int, degree::Union{Nothing,Int}, C::Int=_ncomp(w); p::Int=0,
                          cut::Union{Nothing,Real}=nothing)
    b = _basis_costs(w, q, degree, C)
    t = b["tables"][1] + b["build"][1] + (cut === nothing ? 0.0 : _bb_costs(w, p, cut)["build"][1])
    return (C / _ncomp(w))^2 * t
end

# x ≥ 0 minimizing |A·x − y| (Lawson and Hanson's active set)
function _nnls(A::AbstractMatrix{Float64}, y::AbstractVector{Float64})
    # in columns of unit norm (the solution is the same): `tol` below is in units of A, and drops the coefficients of
    # the step that fall below it. Unscaled, the host's near field (its calls ~10³ against r²·pairs ~10¹³ relative to
    # the time) had tol ≈ 1 and its coefficients (~10⁻³ and 10⁻¹³) all dropped, the fit zero from order 10 up
    s = [(c = norm(view(A, :, j)); c > 0 ? c : 1.0) for j in axes(A, 2)]
    A = A ./ permutedims(s)
    n = size(A, 2)
    x = zeros(n)
    P = falses(n)
    tol = 10 * eps() * opnorm(A, 1) * maximum(size(A))
    g = A' * (y - A * x)
    for _ in 1:3n
        (all(P) || all(j -> P[j] || g[j] <= tol, 1:n)) && break
        P[argmax(j -> P[j] ? -Inf : g[j], 1:n)] = true
        while true
            z = zeros(n)
            z[P] = A[:, P] \ y
            if all(z[P] .> 0)
                x = z
                break
            end
            α = minimum(x[j] / (x[j] - z[j]) for j in 1:n if P[j] && z[j] <= 0)
            x .+= α .* (z .- x)
            P .&= x .> tol
            x[.!P] .= 0
        end
        g = A' * (y - A * x)
    end
    return x ./ s
end
# the nonnegative least squares fit of the times y by the columns of X, in relative error
_fit(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}) = _nnls(Float64.(X) ./ Float64.(y), ones(length(y)))

# ---- the store, and the wisdom on disk ----

const _WISDOM_LOCK = ReentrantLock()
const _WISDOM = Dict{Tuple{String,String,Int,String,String},BoxWisdom}()
_wisdom_key(w::BoxWisdom) = (w.kernel, w.backend, w.threads, w.eltype, w.blas)
function _register_wisdom!(w::BoxWisdom)
    _check_wisdom(w)
    lock(() -> (_WISDOM[_wisdom_key(w)] = w), _WISDOM_LOCK)
    return w
end
_wisdom(key::Tuple{String,String,Int,String,String}) = lock(() -> get(_WISDOM, key, nothing), _WISDOM_LOCK)
_registered_wisdom() = sort!(lock(() -> collect(values(_WISDOM)), _WISDOM_LOCK); by=_wisdom_key)
# the BLAS of the host's products: the libraries forwarded to
_blas_name() = join(sort!(unique([basename(l.libname) for l in BLAS.get_config().loaded_libs])), "+")
# the key of this session's wisdom: of the host box code (`device === nothing`, in Float64) or of the device box code
# on `device`'s backend in `eltype` (a CPU backend's products are the host's BLAS, on its threads)
function _session_key(device, eltype::Type)
    device === nothing && return ("host", Threads.nthreads(), "Float64", _blas_name())
    be = get_backend(device(zeros(eltype, 1)))
    cpu = be isa CPU
    return (string(nameof(typeof(be))), cpu ? Threads.nthreads() : 0, string(eltype), cpu ? _blas_name() : "")
end

function _wisdom_dict(w::BoxWisdom)
    d = Dict{String,Any}("kernel" => w.kernel, "backend" => w.backend, "threads" => w.threads, "eltype" => w.eltype,
                         "blas" => w.blas, "meta" => w.meta)
    isempty(w.shared) || (d["shared"] = w.shared)
    d["basis"] = [merge(Dict{String,Any}("order" => q), n === nothing ? Dict{String,Any}() : Dict{String,Any}("degree" => n), c)
                  for ((q, n), c) in zip(w.bases, w.basis)]
    d["p"] = [merge(Dict{String,Any}("p" => p), c) for (p, c) in zip(w.ps, w.perp)]
    isempty(w.bbs) || (d["bb"] = [merge(Dict{String,Any}("p" => p, "cut" => cut), c) for ((p, cut), c) in zip(w.bbs, w.bbperp)])
    return d
end
function _wisdom_from_dict(d::AbstractDict)
    coefs(e, skip) = Dict{String,Vector{Float64}}(k => Float64.(v) for (k, v) in e if !(k in skip))
    bs = d["basis"]
    ps = d["p"]
    w = BoxWisdom(String(d["backend"]), Int(d["threads"]), String(d["eltype"]), String(d["blas"]),
                  Dict{String,String}(k => string(v) for (k, v) in get(d, "meta", Dict())),
                  coefs(get(d, "shared", Dict()), ()),
                  Tuple{Int,Union{Nothing,Int}}[(Int(e["order"]), haskey(e, "degree") ? Int(e["degree"]) : nothing) for e in bs],
                  [coefs(e, ("order", "degree")) for e in bs], Int[Int(e["p"]) for e in ps], [coefs(e, ("p",)) for e in ps],
                  String(get(d, "kernel", "Laplace3D")))       # a file of before the Stokeslet's: Laplace's
    bb = get(d, "bb", [])                                       # of before the black box's: none
    w = _with_bb(w, [(Int(e["p"]), Float64(e["cut"])) for e in bb], [coefs(e, ("p", "cut")) for e in bb])
    return _check_wisdom(w)
end
function _read_wisdom(path::AbstractString)
    d = TOML.parsefile(path)
    get(d, "format", nothing) == 1 || throw(ArgumentError("$path: not box code wisdom of format 1"))
    return BoxWisdom[_wisdom_from_dict(e) for e in get(d, "wisdom", [])]
end
function _write_wisdom(path::AbstractString, ws::AbstractVector{BoxWisdom})
    open(path, "w") do io
        TOML.print(io, Dict("format" => 1, "wisdom" => [_wisdom_dict(w) for w in ws]); sorted=true)
    end
    return path
end

# The wisdom shipped with the package: `calibrate_boxcode` on an M3 Max on 2026-12-08, the host (12 threads,
# Accelerate) and Metal (Float32); elsewhere a stand-in until the machine is calibrated, to be redone once full
# calibrations of more machines are at hand. Its fits predicted the measured runs of 12-05 and 12-07 on the
# problems' own trees as the models fitted by hand then did (median 0.89 to 1.01 on the host, 0.92 to 1.09 on Metal,
# by problem and basis), and the planner's choice from them alike (among the runs measured within each tolerance, the fastest
# in 29 of 32 cases on the host and 14 of 17 on Metal; else at most 11% and 15% slower).
const _DEFAULT_WISDOM_FILE = joinpath(@__DIR__, "boxcode_wisdom.toml")
include_dependency(_DEFAULT_WISDOM_FILE)
const _DEFAULT_WISDOM = _read_wisdom(_DEFAULT_WISDOM_FILE)

"""
    export_boxcode_wisdom(path) -> path

Writes the wisdom of this session (`calibrate_boxcode`, `import_boxcode_wisdom`) to the TOML file `path`.
"""
export_boxcode_wisdom(path::AbstractString) = _write_wisdom(path, _registered_wisdom())

"""
    import_boxcode_wisdom(path) -> Vector{BoxWisdom}

Reads the wisdom of a TOML file written by `export_boxcode_wisdom` into this session, in place of any of the same
kernel, backend, threads, element type and BLAS.
"""
function import_boxcode_wisdom(path::AbstractString)
    ws = _read_wisdom(path)
    foreach(_register_wisdom!, ws)
    return ws
end

# ---- the planner ----
#
# For a density and a tolerance, the box code (order, basis, p, refinement tolerance) predicted fastest among those
# predicted within tol off the nodes: per order, the trees of a few refinement tolerances in each basis on one sampling
# of f (as `_ladder`), each tree's error predicted from its own η and m (above), its cost from the wisdom; build/solves +
# the time of an application is minimized. Every order of the error model is tried: the best cost is not unimodal in
# the order (a tree changes by whole levels). Over the measured runs of 12-05 and 12-07 (three problems; 32 tolerances
# on the host, 17 on Metal) the fastest run within ε per order had more than one local minimum in 30 and 17 of them,
# and a search outward from `default_order` that stopped after two worse orders missed the fastest in 7 and 5, by up
# to 2.7 times the time.
#
# The orders are refined from `default_order(tol)` outward, and an order's refinement stops (`_refine`) past the
# boxes of a tree that would cost about twice the best so far (`_leaf_budget`): a low order can afford many more leaves
# than a high one (its products are r × r), and refined far below its own tolerance it would otherwise sample f on
# millions of boxes.

# ĝ₆, the error model's scale over m (S = ĝ₆·m): BoxCode's scale over m at order 6, the largest row sum of the
# order-6 self table (`_boxcode`)
const _GHAT6 = 0.18238185200798232

# The wisdom of kernel K for the session's key (backend, threads, element type, BLAS): the session's own; else for a
# kernel other than Laplace the session's Laplace wisdom, scaled (the cost model above); else the shipped one of the
# kernel, backend and element type; else the shipped Laplace wisdom of the backend and element type, scaled. With a
# warning but for the first: (w, shipped)
function _plan_wisdom(key::Tuple{String,Int,String,String}, K=Laplace3D())
    _plan_model(K)                                               # a kernel the planner is not calibrated for is refused
    name = _kernel_name(K)
    w = _wisdom((name, key...))
    w === nothing || return w, false
    at = "$(key[1]) in $(key[3]) ($(key[2]) threads$(isempty(key[4]) ? "" : ", $(key[4])"))"
    hint = "`calibrate_boxcode($(name == "Laplace3D" ? "" : "kernel=$name()"))` measures this machine's (`export_boxcode_wisdom` keeps it)."
    if name != "Laplace3D"
        w = _wisdom(("Laplace3D", key...))
        if w !== nothing
            @warn "plan_boxcode: no $name wisdom of this session for $at; this session's Laplace3D wisdom is used, scaled. $hint" maxlog = 1
            return w, false
        end
    end
    shipped(n) = findfirst(x -> x.kernel == n && x.backend == key[1] && x.eltype == key[3], _DEFAULT_WISDOM)
    i = shipped(name)
    if i === nothing && name != "Laplace3D" && (j = shipped("Laplace3D")) !== nothing
        w = _DEFAULT_WISDOM[j]
        @warn "plan_boxcode: no $name wisdom of this session for $at; the shipped $w is used, scaled. $hint" maxlog = 1
        return w, true
    end
    i === nothing && throw(ArgumentError("no box code wisdom for $(key[1]) in $(key[3]): `calibrate_boxcode` measures it"))
    w = _DEFAULT_WISDOM[i]
    @warn "plan_boxcode: no wisdom of this session for $at; the shipped $w is used. $hint" maxlog = 1
    return w, true
end

# The refinement tolerances of a basis with κ for the floors (far(p) + ρ)·max|u|/S of the p, increasing, and the p
# they serve (indices): per p its η* = (tol − floor)/κ, at which the tree is within tol at that p (η ≤ refine_tol),
# and √10 and 10 times looser (η/refine_tol is often below 0.3: the tree changes by whole levels). A p whose η* is
# below the largest over √10 (its floor takes more than 2/3 of tol) is left out; of two tolerances within 10^(1/8) the
# tighter is kept.
function _rungs(tol::Float64, κ::Float64, floors::AbstractVector{Float64})
    ηs = [(tol - fl) / κ for fl in floors]
    ηhi = maximum(ηs)
    ηhi > 0 || return Float64[], Int[]
    use = findall(>=(ηhi / sqrt(10)), ηs)
    ts = sort!([ηs[i] * s for i in use for s in (10.0, sqrt(10.0), 1.0)])
    kept = Float64[]
    for t in ts
        (isempty(kept) || t > kept[end] * 10^(1 / 8)) && push!(kept, t)
    end
    return kept, use
end

# The most leaves a tree of order q in the basis of `degree` with p may have and cost no more than `cost`, its counts
# per leaf those of the tree of counts c (the best so far; the predicted time is linear in the counts); negative if
# the build alone costs more
function _leaf_budget(w::BoxWisdom, q::Int, degree::Union{Nothing,Int}, p::Int, c, cost::Float64, solves::Float64,
                      C::Int=_ncomp(w); cut=nothing)
    unit = map(x -> x / c.leaves, c)
    t0 = _predicted_time(w, q, degree, p, map(zero, unit), C; cut=cut)
    t1 = _predicted_time(w, q, degree, p, unit, C; cut=cut) - t0
    room = cost - _predicted_build(w, q, degree, C; p=p, cut=cut) / solves - t0
    return room <= 0 ? -1.0 : t1 > 0 ? room / t1 : Inf
end

const _Candidate = @NamedTuple{method::Symbol, order::Int, degree::Union{Nothing,Int}, p::Int, cut::Float64,
                               refine_tol::Float64, leaves::Int, η::Float64, umax_over_S::Float64, error::Float64,
                               time::Float64, build::Float64, cost::Float64}

"""
    BoxPlan

A box code chosen by `plan_boxcode`, built by `BoxCode(plan)` (or `DeviceBoxCode(plan)` for a device's plan): the
problem (`kernel`, `f`, `bbox`, `tol`), where it runs (`device`, `nothing` for the host, and `eltype`), the choice
(`method`: `:cube` for `CubeKernelIndependent{3}`, `:bb` for `BlackBox` with its translations compressed at the
cutoff `cut`; `order`, `degree`, `p`, `refine_tol`) and the refinement's limits (`min_level`, `max_level`,
`threaded`). Also the planner's inputs (`solves`, `aggressive`, `umax`: the bound on |u| used), its prediction for
the choice (`predicted`: the error off the nodes over S = ĝ₆·m, the time of an application and of the build in
seconds, the leaves, η and max|u|/S), the best of each method, order and basis tried (`candidates`, by
`build/solves + time`), and the wisdom the costs came from (`shipped`: the package's, not this session's; of another
kernel than the plan's, Laplace's scaled).
"""
struct BoxPlan{K,F,Dv}
    kernel::K
    f::F
    bbox::Tuple{SVector{3,Float64},Float64}
    tol::Float64
    device::Dv
    eltype::DataType
    method::Symbol
    order::Int
    degree::Union{Nothing,Int}
    p::Int
    cut::Float64
    refine_tol::Float64
    min_level::Int
    max_level::Int
    threaded::Bool
    solves::Float64
    aggressive::Bool
    umax::Float64
    predicted::_Candidate
    candidates::Vector{_Candidate}
    wisdom::BoxWisdom
    shipped::Bool
end

_sig3(x) = round(x; sigdigits=3)
function Base.show(io::IO, pl::BoxPlan)
    c = pl.predicted
    print(io, "BoxPlan(", pl.device === nothing ? "host" : "$(pl.wisdom.backend) $(pl.eltype)", ", tol ", pl.tol,
          pl.method === :bb ? ": the black box (cutoff $(_sig3(pl.cut))), order " : ": order ", pl.order,
          pl.degree === nothing ? "" : ", degree $(pl.degree)", ", p ", pl.p, ", refine_tol ",
          _sig3(pl.refine_tol), ", ", c.leaves, " leaves; predicted error ", _sig3(c.error), ", ", _sig3(c.time),
          " s an application, build ", _sig3(c.build), " s)")
end
function Base.show(io::IO, ::MIME"text/plain", pl::BoxPlan)
    show(io, pl)
    print(io, "\n  wisdom ", pl.wisdom, pl.shipped ? " (shipped)" : "", pl.wisdom.kernel == _kernel_name(pl.kernel) ? "" : " (scaled)",
          "; max|u| ", _sig3(pl.umax), ", solves ", pl.solves,
          pl.aggressive ? ", aggressive" : "")
    print(io, "\n  method order degree  p  refine_tol  leaves      error   time (s)  build (s)")
    for c in first(pl.candidates, 10)
        print(io, "\n  ", rpad(c.method, 6), lpad(c.order, 6), lpad(something(c.degree, "-"), 7), lpad(c.p, 3),
              lpad(_sig3(c.refine_tol), 12),
              lpad(c.leaves, 8), lpad(_sig3(c.error), 11), lpad(_sig3(c.time), 11), lpad(_sig3(c.build), 11))
    end
end

"""
    plan_boxcode(kernel, f; bbox, tol, device=nothing, eltype=Float64, methods=nothing, basis=:any, orders=nothing,
                 solves=Inf, umax=nothing, aggressive=false, min_level=3, max_level=20, threaded=false) -> BoxPlan

The box code of `f` (as `BoxCode`'s) for `Laplace3D()` or `Stokeslet3D()` (`f` of three components), with
`CubeKernelIndependent{3}` (`:cube`) or `BlackBox` (`:bb`, its translations compressed at a cutoff the planner
sets: `methods`, by default every method of the wisdom, the black box's measured by `calibrate_boxcode(method=:bb)`),
the planner's calibrations, predicted fastest among those predicted within `tol` off the nodes:
at any point of the box, through the leaves' interpolants, the error (for the Stokeslet its Euclidean norm) at most
`tol·S`, `S = ĝ₆·m` (`BoxCode`'s `scale` at order 6; at another order `scale` is up to 4% larger, 3% for the
Stokeslet). Every order of the error model (6 to 14, and 16; for the Stokeslet 6 to 12; or those of `orders`), in
the tensor basis and with total degree `order + 1` to `order + 3` (`basis = :any`; `:tensor` or `:degree` for one
family), is refined on `f` at a few tolerances; each tree's error is predicted from its own measure η (`E/S ≈ κ·η +
(far(p) + ρ)·max|u|/S`; the black box's far field adds its compression's, 0.1, 0.3 or 0.6 of tol as the planner
chooses, its cutoff from that), its cost from the wisdom of this machine for the kernel (`calibrate_boxcode`,
`import_boxcode_wisdom`; without it, with a warning, for the Stokeslet this machine's wisdom of Laplace scaled to
its three components, else the wisdom shipped with the package). `build/solves + time` of an application is
minimized: `solves`, the applications the box code is built for.

`max|u|` is that of a small box code's potential at its nodes (order 6, p = 4, refined at `max(1e-3, 10·tol)`; for
the Stokeslet the largest norm), times 1.05, unless `umax` is given. `aggressive` takes the 90% quantile of κ in
place of its largest value. `device` and `eltype` plan `DeviceBoxCode` on that device (`DeviceBoxCode`'s `to`) in
that element type: in Float32 the arithmetic adds 3e-6 to 9e-6 of max|u| (the Stokeslet's 2e-6 to 7.5e-6 at p ≤ 6,
3.7e-5 at p = 8), and p stops at 8. A `tol` no box code is predicted to reach is refused.

The black box's p are those of its wisdom, odd ones too (its interpolation at p points per dimension); its error
model is in `src/volume/plan.jl` (`_PLAN_FAR_BB`, measured as the cube's).

    pl = plan_boxcode(Laplace3D(), f; bbox, tol=1e-8)
    bc = BoxCode(pl)                  # or BoxCode(Laplace3D(), f; bbox, tol=1e-8, plan=:estimate)
    d = DeviceBoxCode(plan_boxcode(Laplace3D(), f; bbox, tol=1e-5, device=to, eltype=Float32))
"""
function plan_boxcode(K, f; bbox, tol::Real, device=nothing, eltype::Type=Float64, methods=nothing, basis::Symbol=:any,
                      orders=nothing, solves::Real=Inf, umax::Union{Nothing,Real}=nothing, aggressive::Bool=false,
                      min_level::Integer=3, max_level::Integer=20, threaded::Bool=false)
    em = _plan_model(K)                                          # a kernel the planner is not calibrated for is refused
    C = ncomp(K, Val(3))
    500 * eps() <= tol < 1 || throw(ArgumentError("tol must lie in [$(500 * eps()), 1)"))
    basis in (:any, :tensor, :degree) || throw(ArgumentError("basis must be :any, :tensor or :degree"))
    solves > 0 || throw(ArgumentError("solves must be positive"))
    umax === nothing || umax > 0 || throw(ArgumentError("umax must be positive"))
    1 <= min_level <= max_level || throw(ArgumentError("expected 1 ≤ min_level ≤ max_level"))
    device === nothing && eltype !== Float64 && throw(ArgumentError("the host box code is planned in Float64"))
    eltype in (Float32, Float64) || throw(ArgumentError("eltype must be Float32 or Float64"))
    qs = orders === nothing ? sort!(unique([q for (_, q) in keys(em.kappa)])) : sort!(unique(Int.(collect(orders))))
    isempty(qs) && throw(ArgumentError("no order to try"))
    foreach(q -> _kappa(q, nothing, false, K), qs)               # an order the error model does not know is refused
    w, shipped = _plan_wisdom(_session_key(device, eltype), K)
    ms = methods === nothing ? (isempty(w.bbs) ? [:cube] : [:cube, :bb]) : unique(Symbol.(collect(methods)))
    (!isempty(ms) && all(in((:cube, :bb)), ms)) || throw(ArgumentError("methods must be :cube and/or :bb"))
    :bb in ms && isempty(w.bbs) &&
        throw(ArgumentError("plan_boxcode: no black-box costs in the wisdom $w: `calibrate_boxcode(method=:bb)` measures them"))
    origin, W = SVector{3,Float64}(bbox[1]), Float64(bbox[2])
    W > 0 || throw(ArgumentError("box width must be positive"))
    f0 = f(Tuple(origin .+ W / 2)...)
    length(f0) == C || throw(ArgumentError("the density must have $C component" * (C == 1 ? "" : "s")))
    Tf = promote_type(Float64, Base.eltype(f0))
    Tf <: Number || throw(ArgumentError("the density must be a number" * (C == 1 ? "" : ", or $C of them")))
    T = eltype                                                   # the arithmetic, of the error model
    host = device === nothing
    tol, solves = Float64(tol), Float64(solves)
    min_level, max_level = Int(min_level), Int(max_level)
    a = table_scaling(K, Val(3))[1] - 3
    if umax === nothing
        probe = BoxCode(CubeKernelIndependent{3}(K; p=4), f; bbox=(origin, W), tol=tol, order=6,
                        refine_tol=max(1e-3, 10 * tol), min_level=min_level, max_level=max_level, threaded=threaded)
        umax = 1.05 * _field_max(volume_potential(probe), C)
    end
    umax = Float64(umax)
    q0 = default_order(tol, Val(3))
    cands = _Candidate[]
    best = nothing
    best_counts = nothing
    first_order = true
    # the options (method, p, θ) at order q; their error's floor over S at max|u|/S = uS (the black box's compression
    # the share θ of tol, its cutoff from uS)
    options(q1) = [[(:cube, p, 0.0) for p in w.ps if :cube in ms && _modeled(T, q1, p, K)];
                   [(:bb, p, θ) for p in _bb_ps(w) for θ in _BB_PLAN_SHARES if :bb in ms && _modeled(T, q1, p, K, :bb)]]
    cutof((m, _, θ), uS) = m === :bb ? _bb_plan_cut(tol, uS, K, θ) : nothing
    floorof(q1, (m, p, θ), uS) = (_far(p, K, m) + _rho(T, q1, p, K, m)) * uS + θ * tol
    for q in sort(qs; by=q -> (abs(q - q0), -q))
        opts = options(q)
        isempty(opts) && continue
        bs = Union{Nothing,Int}[b for b in (nothing, q + 1, q + 2, q + 3)
                                if basis === :any || (b === nothing) == (basis === :tensor)]
        # the boxes each basis may examine: those of a tree of about twice the best's cost
        cap = Dict{Union{Nothing,Int},Int}()
        for b in bs
            L = best === nothing ? Inf :
                maximum(o -> _leaf_budget(w, q, b, o[2], best_counts, best.cost, solves, C;
                                          cut=cutof(o, best.umax_over_S)), opts)
            cap[b] = L <= 0 ? 0 : L >= 1e15 ? typemax(Int) : ceil(Int, 16 / 7 * L)
        end
        filter!(b -> cap[b] > 0, bs)
        isempty(bs) && continue
        # the rungs of every basis on one sampling of f, each basis's on its estimates δ (as `_ladder`): each tree is
        # the one BoxCode builds at that refine_tol
        samples = Dict{Tuple{Int,SVector{3,Int}},Vector{Tf}}()
        absint = Dict{Tuple{Int,SVector{3,Int}},Float64}()
        errs = Dict(b => Dict{Tuple{Int,SVector{3,Int}},Float64}() for b in bs)
        rungs = Tuple{Union{Nothing,Int},Float64,DensityRule,Tree{3,Float64},Float64}[]
        t = @elapsed begin
            # S at this order, of the loosest tree of the first basis without a floor: its m is at most a tighter
            # tree's, so the floors it places are if anything high (each rung's own S below)
            r0 = DensityRule(f, Tf, origin, W, q, a, 10 * tol / _kappa(q, bs[1], aggressive, K), min_level, max_level,
                             threaded, C; degree=bs[1], samples=samples, err=errs[bs[1]], absint=absint)
            if _refine(r0; max_boxes=cap[bs[1]], lists=false) !== nothing
                uS = umax / (em.ghat6 * r0.mass)
                floors = [floorof(q, o, uS) for o in opts]
                if first_order
                    # a tol below every order's floor is refused before any order is refined at it
                    fl = minimum(floorof(q1, o, uS) for q1 in qs for o in options(q1))
                    fl < tol || throw(ArgumentError("plan_boxcode: tol = $tol is below the far field's and the arithmetic's " *
                                                    "error, $(_sig3(fl)) of S at best (max|u|/S = $(_sig3(uS)))"))
                    first_order = false
                end
                # loosest first: a tighter tree only adds leaves, so at a p the first rung within tol is its best tree,
                # and a rung past the cap or max_level leaves the tighter ones there too
                for b in bs
                    ts, open = _rungs(tol, _kappa(q, b, aggressive, K), floors)
                    for rt in reverse(ts)
                        rule = DensityRule(f, Tf, origin, W, q, a, rt, min_level, max_level, threaded, C; degree=b,
                                           samples=samples, err=errs[b], absint=absint)
                        r = _refine(rule; max_boxes=cap[b], lists=false)
                        (r === nothing || rule.unresolved > 0) && break
                        push!(rungs, (b, rt, rule, r...))
                        uSr = umax / (em.ghat6 * rule.mass)
                        filter!(i -> _predicted_error(q, b, r[2], opts[i][2], uSr, T; aggressive=aggressive, kernel=K,
                                                      method=opts[i][1], cut=something(cutof(opts[i], uSr), 0.0)) > tol, open)
                        isempty(open) && break
                    end
                end
            end
        end
        for (b, rt, rule, tree, η) in rungs
            uS = umax / (em.ghat6 * rule.mass)
            rows = C * _basis_rows(q, b)
            refine = t * nnodes(tree) / length(samples)
            dc = host ? nothing : _device_counts(tree, CubeKernelIndependent{3}(K; p=4), rows, device)
            for o in opts
                m, p, _ = o
                cut = cutof(o, uS)
                e = _predicted_error(q, b, η, p, uS, T; aggressive=aggressive, kernel=K, method=m, cut=something(cut, 0.0))
                e <= tol || continue
                c = host ? _host_counts(tree, _plan_method(K, m, p, something(cut, 0.0)), rows) : dc
                time = _predicted_time(w, q, b, p, c, C; cut=cut)
                build = refine + _predicted_build(w, q, b, C; p=p, cut=cut)
                cand = _Candidate((m, q, b, p, something(cut, 0.0), rt, c.leaves, η, uS, e, time, build, time + build / solves))
                push!(cands, cand)
                if best === nothing || (cand.cost, cand.error) < (best.cost, best.error)
                    best, best_counts = cand, c
                end
            end
        end
    end
    best === nothing && throw(ArgumentError("plan_boxcode: no box code of orders $qs is predicted within tol = $tol" *
                                            (first_order ? "" : " with a tree of at most max_level = $max_level levels")))
    top = Dict{Tuple{Symbol,Int,Union{Nothing,Int}},_Candidate}()
    for c in cands
        k = (c.method, c.order, c.degree)
        (!haskey(top, k) || (c.cost, c.error) < (top[k].cost, top[k].error)) && (top[k] = c)
    end
    return BoxPlan(K, f, (origin, W), tol, device, eltype, best.method, best.order, best.degree, best.p, best.cut,
                   best.refine_tol, min_level, max_level, threaded, solves, aggressive, umax, best,
                   sort!(collect(values(top)); by=c -> (c.cost, c.error)), w, shipped)
end

# the method of a plan's choice: the cube's at p, or the black box's at p with its translations' cutoff `cut` (no
# finer than its own)
_plan_method(K, m::Symbol, p::Int, cut::Real) =
    m === :bb ? _bb_with_floor(BlackBox(K; p=p), cut) : CubeKernelIndependent{3}(K; p=p)

# the largest of a field at the nodes: of |u|, or of its Euclidean norm (C components, component major columns)
function _field_max(U::AbstractMatrix, C::Int)
    C == 1 && return maximum(abs, U)
    n = size(U, 1) ÷ C
    return maximum(sqrt(sum(abs2(U[a*n+k, j]) for a in 0:C-1)) for j in axes(U, 2) for k in 1:n)
end

BoxCode(pl::BoxPlan) = BoxCode(_plan_method(pl.kernel, pl.method, pl.p, pl.cut), pl.f; bbox=pl.bbox, tol=pl.tol, order=pl.order,
                               degree=pl.degree, refine_tol=pl.refine_tol, min_level=pl.min_level, max_level=pl.max_level,
                               threaded=pl.threaded)
function DeviceBoxCode(pl::BoxPlan)
    pl.device === nothing && throw(ArgumentError("a plan of the host box code: BoxCode(plan)"))
    return DeviceBoxCode(BoxCode(pl), pl.device; eltype=pl.eltype)
end
