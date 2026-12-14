# Black-box FMM operators (Fong & Darve), in 2D and 3D, on first-kind Chebyshev tensor grids.
#
# Coordinates: a box of width w maps to [-1,1]^D by x̂ = 2(x - c)/w. Tensor index
# n ↔ (j, k[, l]) with j fastest, pairing T_j(x̂₁)T_k(x̂₂)[T_l(x̂₃)] with node (x_j, x_k[, x_l]).
# Multipole = moments m_n = Σ_i T_n(x̂_i) τ_i. The equivalent nodal weights are
# w = VIᵀ m, where VI is the inverse tensor Vandermonde (values at nodes →
# coefficients). Local = Chebyshev coefficients of the field in x̂ coordinates.
#   M2L[f] = VI · K(shifted nodes → nodes) · VIᵀ
#   M2M block k = (VI·V_k)ᵀ,  L2L block k = VI·V_k,
# with V_k the tensor Vandermonde at child k's nodes expressed in parent
# coordinates, x̂ᴾ = x̂ᵏ/2 + (δ_k - 1/2). The partial→actual transforms are the identity.
#
# A kernel that is covariant under the signed permutations of the axes (`covariant`)
# has M2L_{g·r} = P_g·M2L_r·P_gᵀ, P_g a signed permutation of the coefficients:
# g reflects axis k, T_j(-x) = (-1)^j T_j(x); it permutes the axes, the tensor
# indices; it rotates a vector kernel's components (`bb_symmetry_classes`). Its
# translations are then one operator per class of far offsets (7 in 2D, 16 of the
# 316 in 3D) and the permutations, applied class by class (`m2l_level!`); any other
# kernel keeps one dense operator per offset.
#
# Compressed (Fong & Darve's SVD compression, the default): the translations of a
# width share the bases of their stacked forms, M2L_o ≈ U·C_o·Vᴴ, U the dominant left
# singular vectors of [M2L_1 ⋯ M2L_nfar] and V the right ones of their vertical
# stack, C_o = Uᴴ·M2L_o·V; a level then compresses its multipoles once (Vᴴ·M),
# translates them by C_o (r × r, against N × N; `CompressedM2L`) and expands the sum
# once (U·L̃). The rank is that of the singular values above `tol` times the largest;
# by default `tol` is a hundredth of the interpolation error measured at the level's
# width (`_bb_interpolation_error`), so that the compression stays below the method's
# own error for any kernel (a tenth raised the FMM's error 2.4 to 12 times), or a floor
# where that is larger: a box code's 0.3·tol (`_boxcode`), which knows its tolerance.
# The compressed operators of the offsets are not related by signed permutations (the
# bases mix the coefficients), so they are kept per offset.
#
# Stresslets and pressure (the Stokeslets'; `X`, `stresslets`/`pressure`): the far field
# interpolates the Stokeslet extended by a column and a row (`_BBStokes`), [G w·k; w·kᵀ 0],
# k the pressure kernel (2c·d/r^D: the velocity of a point source of fluid and the
# pressure of a stokeslet), w the box width. The multipoles then carry a fourth (2D:
# third) component, the moments of the stresslets' sources of fluid −(f·ν) per unit
# width, and the locals the coefficients of w·p: a stresslet is −(ν_k f_l + f_k ν_l)
# ∂_{s_k} of the stokeslet's columns plus −(f·ν) times the source's (velocity and
# pressure both), a stokeslet's, doublet's or rotlet's pressure that of its own
# moments through the row. Per unit width, the blocks scale as G (homogeneous of
# degree −1 in 3D, the levels sharing their operators), and M2M and L2L halve the
# extra components.

struct BlackBox{D,K,P,C,X} <: AbstractMethod
    kernel::K
    tol::Float64              # compression: NaN by the interpolation error, 0 none, else the relative cutoff
    floor::Float64            # with tol NaN, the least cutoff (a box code's, from its tolerance; 0 none)
end
# X: the Stokeslet's extensions (bit 1: the sources of fluid of stresslets, a multipole component; bit 2: the
# pressure, a local component)

"""
    BlackBox(kernel; p=8, tol=nothing, stresslets=false, pressure=false)
    BlackBox{D}(kernel; p=8, tol=nothing, stresslets=false, pressure=false)

The black-box (Chebyshev interpolation) method with `p` points per dimension, in `D`
dimensions: that of a built-in kernel (3 for `Laplace3D`, `Helmholtz3D`, `Yukawa3D`,
`Stokeslet3D`), else 2; `BlackBox{3}(f; p)` for a function of 3D points. The
translations are compressed by the SVD of their stacked forms, to the singular values
above `tol` times the largest (`tol=nothing`: a hundredth of the interpolation error
the method measures at each width, and in a `BoxCode` no less than 0.3 times the box
code's `tol`; `tol=0`: no compression, the dense operators, one per symmetry class for
a covariant kernel). Densities: charges, dipoles, and for the
Stokes kernels stokeslets, rotlets, doublets and, with `stresslets=true`, stresslets;
outputs: the potential and its gradient and, with `pressure=true`, the pressure
(Stokes). The two extend the interpolated kernel by a column and a row: a matvec
costs up to 1.1 times the plain one on a GPU and 1.3–1.5 times on a CPU (both; one
alone up to 1.15), so they are off unless asked for (`StokesFMMPlan(...; method=:bb)`
asks for both by default; `docs/bbfmm.md`). On
a device (`DevicePlan`) the compressed translations go by sibling groups and by
offset, the passes by tensor products (`docs/bbfmm.md`).
"""
function BlackBox{D}(kernel; p::Integer=8, tol::Union{Nothing,Real}=nothing, stresslets::Bool=false,
                     pressure::Bool=false) where {D}
    D in (2, 3) || throw(ArgumentError("the black-box method is written for 2 and 3 dimensions"))
    p >= 2 || throw(ArgumentError("p must be at least 2"))
    t = tol === nothing ? NaN : Float64(tol)
    (isnan(t) || t >= 0) || throw(ArgumentError("tol must be nonnegative"))
    X = (stresslets ? 1 : 0) | (pressure ? 2 : 0)
    X == 0 || kernel isa (D == 2 ? Stokeslet2D : Stokeslet3D) ||
        throw(ArgumentError("stresslets and pressure are the Stokeslet's (Stokeslet$(D)D)"))
    return BlackBox{D,typeof(kernel),Int(p),t != 0,X}(kernel, t, 0.0)
end
# the method with the default cutoff no finer than `floor` (a box code's, from its tolerance)
_bb_with_floor(m::BlackBox{D,K,P,C,X}, floor::Real) where {D,K,P,C,X} = BlackBox{D,K,P,C,X}(m.kernel, m.tol, Float64(floor))
BlackBox(kernel; kwargs...) = BlackBox{_bb_dimension(kernel)}(kernel; kwargs...)
_bb_dimension(K) = 2
_bb_dimension(::Union{Laplace3D,Helmholtz3D,Yukawa3D,Stokeslet3D}) = 3

order(::BlackBox{D,K,P}) where {D,K,P} = P
dimension(::BlackBox{D}) where {D} = D
# uncompressed: one operator per class of far offsets and the permutations (a covariant kernel), or one per offset
_bb_classes(m::BlackBox) = !_bb_compressed(m) && covariant(m.kernel)
_bb_compressed(::BlackBox{D,K,P,C}) where {D,K,P,C} = C
function operators_type(m::BlackBox{D}) where {D}
    T = operator_eltype(m)
    R = floattype(m.kernel)
    L = _bb_compressed(m) ? CompressedM2L{T} : _bb_classes(m) ? PermutedM2L{M2LOperator{T}} : M2LOperator{T}
    return LevelOperators{T,R,BBExtras{D,R,T},L}
end
expansion_length(m::BlackBox{D,K,P}) where {D,K,P} = ncomp(m.kernel, Val(D)) * P^D
# the extensions (`X`), the kernel's components and those of the multipoles and locals
_bb_x(::BlackBox{D,K,P,C,X}) where {D,K,P,C,X} = X
_bb_nc(m::BlackBox{D}) where {D} = ncomp(m.kernel, Val(D))
_bb_nin(m::BlackBox) = _bb_nc(m) + (_bb_x(m) & 1)
_bb_nout(m::BlackBox) = _bb_nc(m) + ((_bb_x(m) >> 1) & 1)
multipole_length(m::BlackBox{D,K,P}) where {D,K,P} = _bb_nin(m) * P^D
partial_multipole_length(m::BlackBox) = multipole_length(m)
local_length(m::BlackBox{D,K,P}) where {D,K,P} = _bb_nout(m) * P^D
partial_local_length(m::BlackBox) = local_length(m)

"""
    _BBStokes{X}(kernel, w)

The Stokeslet `kernel` extended for the black box's far field at box width `w`: with
`X & 1` a column, the velocity of a point source of fluid of strength 1/w, with `X & 2`
a row, w times the pressure: `[G w·k; w·kᵀ 0]`, `k = pressure_kernel(kernel, s, t)`
(2c·d/r^D both). Every block then scales as G.
"""
struct _BBStokes{X,K,R}
    kernel::K
    w::R
end
floattype(E::_BBStokes) = floattype(E.kernel)
@inline function (E::_BBStokes{X})(s::SVector, t::SVector) where {X}
    G = E.kernel(s, t)
    k = E.w * pressure_kernel(E.kernel, s, t)
    X == 1 && return hcat(G, k)
    X == 2 && return vcat(G, transpose(k))
    return vcat(hcat(G, k), hcat(transpose(k), SMatrix{1,1}(zero(eltype(G)))))
end
# the far field's kernel at width w: the method's, or extended
_bb_far_kernel(m::BlackBox, w) =
    _bb_x(m) == 0 ? m.kernel : _BBStokes{_bb_x(m),typeof(m.kernel),floattype(m.kernel)}(m.kernel, floattype(m.kernel)(w))
# M2M and L2L per component: the extended components (per unit width, `_BBStokes`) halve from width to width
_bb_component_scales(::Type{R}, nc::Int, n::Int) where {R} = Diagonal(R[b <= nc ? 1 : 1 // 2 for b in 1:n])
near_kernel(m::BlackBox) = m.kernel
function operator_eltype(m::BlackBox{D}) where {D}
    R = floattype(m.kernel)
    return eltype(kernel_eltype(m.kernel, SVector{D,R}, SVector{D,R}))
end

"""
    CompressedM2L{T}

The translation of one far offset as `U·C·Vt` (`N × ru`, `ru × rv`, `rv × N`), the
bases `U`, `Vt` shared by the offsets of a width (`BBCompression`). The black box's
`m2l_level!` compresses a level's multipoles once and expands the sum of their
translations once; `apply!` here applies the three factors (allocating), for the checks.
"""
struct CompressedM2L{T}
    U::Matrix{T}
    C::Matrix{T}
    Vt::Matrix{T}
end
Base.size(op::CompressedM2L) = (size(op.U, 1), size(op.Vt, 2))
workspace_rows(::CompressedM2L) = 0
apply!(out::AbstractVecOrMat, op::CompressedM2L{T}, x::AbstractVecOrMat, α=true) where {T} =
    mul!(out, op.U, op.C * (op.Vt * x), T(α), false)
apply!(out::AbstractVecOrMat, op::CompressedM2L, x::AbstractVecOrMat, α, work) = apply!(out, op, x, α)

"""
    BBCompression{T}

The compressed translations of one width: the bases `U` (`N × ru`) and `Vt`
(`rv × N`), the operators of the far offsets stacked, `C[:, :, f]` (`ru × rv`), the
relative cutoff `tol` used and the interpolation error measured (`interp`, NaN when
`tol` was given).
"""
struct BBCompression{T}
    U::Matrix{T}
    Vt::Matrix{T}
    C::Array{T,3}
    tol::Float64
    interp::Float64
end

struct BBExtras{D,R,T}
    nodes::Vector{SVector{D,R}}         # tensor nodes in physical units, relative to the center
    scale::R                            # 2/w
    VI::Matrix{R}                       # inverse tensor Vandermonde
    sc::Union{Nothing,SymmetryClasses{D}}   # the classes of the far offsets (a covariant kernel), or nothing
    reps::Vector{M2LOperator{T}}        # the operators of the class representatives (empty: one per offset)
    comp::Union{Nothing,BBCompression{T}}   # the compressed translations, or nothing
end

"""
    tensor_vandermonde(points, p)

`V[i, n] = T_{j₁}(x_{i,1})⋯T_{j_D}(x_{i,D})` for points in `[-1,1]^D`, `n` the tensor
index of `(j₁, …, j_D)` (coordinate 1 fastest).
"""
function tensor_vandermonde(points::AbstractVector{SVector{D,R}}, p::Int) where {D,R}
    V = Matrix{R}(undef, length(points), p^D)
    cart = CartesianIndices(ntuple(_ -> p, Val(D)))
    for (i, x) in enumerate(points)
        ts = ntuple(d -> chebyshev_vandermonde([x[d]], p), Val(D))
        for (n, J) in enumerate(cart)
            V[i, n] = prod(d -> ts[d][1, J[d]], 1:D)
        end
    end
    return V
end

"""
    bb_symmetry_classes(::Val{D}, p, nc, es=0, et=es) -> SymmetryClasses

The classes of the far offsets for the black-box expansions (`nc` components of `p^D`
Chebyshev coefficients, component major, then `es` scalar ones in the multipoles and
`et` in the locals: the extended Stokeslet's, `_BBStokes`) and per offset the signed
permutation of the entries for the element `g` taking the class's representative to
it: entry `(b, n)` of `P_g·x` is `σ_b·s(n)·x[(perm_b, n′)]`, with `n′` the tensor
index `n` with its axes permuted (`n′[perm[k]] = n[k]`), `s(n) = Π_k sign_k^{n_k}`
(the reflections, `T_j(-x) = (-1)^j T_j(x)`) and, for a component of a vector kernel
(`nc > 1`, `b ≤ nc`), `perm_b = perm[b]` and `σ_b = sign[b]` (else `b` and 1). The
same `P_g` acts on multipoles and locals where they have the same components.
"""
function bb_symmetry_classes(::Val{D}, p::Int, nc::Int, es::Int=0, et::Int=es) where {D}
    offs = far_offsets(Val(D))
    G = hyperoctahedral_group(Val(D))
    cart = CartesianIndices(ntuple(_ -> p, Val(D)))
    lin = LinearIndices(cart)
    N = p^D
    reps = SVector{D,Int}[]
    class = Int[]; idxs = Vector{Int}[]; sgns = Vector{Int8}[]; idxt = Vector{Int}[]; sgnt = Vector{Int8}[]
    for o in offs
        r = canonical_offset(o)
        c = findfirst(==(r), reps)
        c === nothing && (push!(reps, r); c = length(reps))
        push!(class, c)
        g = G[findfirst(R -> R(r) == o, G)]
        ip = sortperm(Vector(g.perm))
        for (ix, sg, n) in ((idxs, sgns, nc + es), (idxt, sgnt, nc + et))
            idx = Vector{Int}(undef, n * N); sgn = Vector{Int8}(undef, n * N)
            for b in 1:n, J in cart
                s = 1
                for k in 1:D
                    g.sign[k] == -1 && isodd(J[k] - 1) && (s = -s)
                end
                vec = nc > 1 && b <= nc
                bs = vec ? g.perm[b] : b
                vec && (s *= g.sign[b])
                src = (bs - 1) * N + lin[CartesianIndex(ntuple(m -> J[ip[m]], Val(D)))]
                idx[src] = (b - 1) * N + lin[J]
                sgn[src] = Int8(s)
            end
            push!(ix, idx); push!(sg, sgn)
        end
    end
    return SymmetryClasses{D}(reps, class, idxs, sgns, idxt, sgnt)
end

# For a kernel with nc components the interpolation acts per component: with the
# component-major layout of `kernel_matrix`, that is kron(I_nc, VI).
"""
    bb_child_factors(p, T=Float64) -> Array{T,3}

The 1-D factors of the black box's L2L, `B[:, :, δ+1] = VI·V(x/2 + δ − 1/2)` for the
child at δ ∈ {0, 1} along an axis (x the Chebyshev points, V their Vandermonde
matrix, VI its inverse): the L2L block of the child at (δ_1, …, δ_D) is
`B_{δ_D} ⊗ ⋯ ⊗ B_{δ_1}` on each component, the M2M block its transpose.
"""
function bb_child_factors(p::Integer, ::Type{T}=Float64) where {T}
    x = chebyshev_points(p, T)
    VI1 = chebyshev_vandermonde_inverse(p, T)
    B = zeros(T, p, p, 2)
    for δ in 0:1
        B[:, :, δ+1] = VI1 * chebyshev_vandermonde(x ./ 2 .+ (δ - T(1) / 2), p)
    end
    return B
end

function level_operators(m::BlackBox{D,K,P}, w::Real) where {D,K,P}
    R = floattype(m.kernel)
    w = R(w)
    Kf = _bb_far_kernel(m, w)
    nc, ni, no = _bb_nc(m), _bb_nin(m), _bb_nout(m)
    nodes = chebyshev_tensor_nodes(Val(D), P, R)
    VI1 = chebyshev_vandermonde_inverse(P, R)
    VI = reduce(kron, ntuple(_ -> Matrix(VI1), Val(D)))
    VIi = kron(Matrix{R}(I, ni, ni), VI)
    VIo = kron(Matrix{R}(I, no, no), VI)
    Si = Matrix(_bb_component_scales(R, nc, ni)); So = Matrix(_bb_component_scales(R, nc, no))
    phys = [n * (w / 2) for n in nodes]
    blocksM = Matrix{R}[]
    blocksL = Matrix{R}[]
    for δ in child_offsets(Val(D))
        shift = SVector{D,R}(δ) .- R(0.5)
        B = VI * tensor_vandermonde([n / 2 + shift for n in nodes], P)
        push!(blocksL, kron(So, B))
        push!(blocksM, Matrix(transpose(kron(Si, B))))
    end
    T = operator_eltype(m)
    kmat(o) = Matrix{T}(VIo * kernel_matrix(Kf, phys .+ Ref(SVector{D,R}(o) * w), phys) * transpose(VIi))
    offs = far_offsets(Val(D))
    sc = nothing
    reps = M2LOperator{T}[]
    comp = nothing
    if _bb_compressed(m)
        A, csc = _bb_forms(m, w)
        interp = _bb_interpolation_error(m, w, A, csc)
        comp = _bb_compress(A, csc, isnan(m.tol) ? max(interp / 100, m.floor) : m.tol, interp, length(offs);
                            sectors=csc === nothing ? nothing : (_bb_sectors(Val(D), P, nc, no - nc), _bb_sectors(Val(D), P, nc, ni - nc)),
                            deflate=true)
        M2L = [CompressedM2L{T}(comp.U, comp.C[:, :, f], comp.Vt) for f in eachindex(offs)]
    elseif _bb_classes(m)
        sc = bb_symmetry_classes(Val(D), P, nc, ni - nc, no - nc)
        reps = [M2LOperator(kmat(r)) for r in sc.reps]
        M2L = [PermutedM2L{M2LOperator{T}}(reps[sc.class[f]], sc.idx[f], sc.sgn[f], sc.idx_t[f], sc.sgn_t[f])
               for f in eachindex(sc.class)]
    else
        M2L = [M2LOperator(kmat(o)) for o in offs]
    end
    return LevelOperators(w, Matrix{T}(reduce(hcat, blocksM)), Matrix{T}(reduce(vcat, blocksL)), M2L,
                          BBExtras{D,R,T}(phys, 2 / w, VI, sc, reps, comp))::operators_type(m)
end

# the dense translations between boxes of width w, of the class representatives with the classes (a covariant
# kernel) or of every far offset with `nothing`
function _bb_forms(m::BlackBox{D,K,P}, w::Real) where {D,K,P}
    R = floattype(m.kernel)
    w = R(w)
    Kf = _bb_far_kernel(m, w)
    nc, ni, no = _bb_nc(m), _bb_nin(m), _bb_nout(m)
    nodes = chebyshev_tensor_nodes(Val(D), P, R)
    VI = reduce(kron, ntuple(_ -> Matrix(chebyshev_vandermonde_inverse(P, R)), Val(D)))
    VIi = kron(Matrix{R}(I, ni, ni), VI)
    VIo = kron(Matrix{R}(I, no, no), VI)
    phys = [n * (w / 2) for n in nodes]
    T = operator_eltype(m)
    kmat(o) = Matrix{T}(VIo * kernel_matrix(Kf, phys .+ Ref(SVector{D,R}(o) * w), phys) * transpose(VIi))
    csc = covariant(m.kernel) ? bb_symmetry_classes(Val(D), P, nc, ni - nc, no - nc) : nothing
    return csc === nothing ? [kmat(o) for o in far_offsets(Val(D))] : [kmat(r) for r in csc.reps], csc
end

# the dense translation of far offset f: A[f], or from its class's representative, P_t·A[c]·P_sᵀ
# (the target permutation on the rows, the source one on the columns; the black box's are one)
function _bb_dense(A::Vector{<:Matrix}, sc, f::Int)
    sc === nothing && return A[f]
    B = A[sc.class[f]]
    out = similar(B)
    is = sc.idx[f]; ss = sc.sgn[f]; it = sc.idx_t[f]; st = sc.sgn_t[f]
    @inbounds for j in axes(B, 2), i in axes(B, 1)
        out[it[i], is[j]] = st[i] * ss[j] * B[i, j]
    end
    return out
end

"""
    _bb_interpolation_error(m, w, A, sc) -> Float64

The error of the interpolated kernel between boxes of width `w` at the offsets of
greatest coordinate 2 (the nearest far boxes; their class representatives for a
covariant kernel, `sc`), on a grid of 4 points per axis in each box, the corners
included: the largest difference between the kernel and its interpolant (the
translation between Chebyshev moments and coefficients of a unit source) over the
largest kernel value. The default compression cutoff is a tenth of it.
"""
function _bb_interpolation_error(m::BlackBox{D,K,P}, w, A::Vector{<:Matrix}, sc) where {D,K,P}
    R = floattype(m.kernel)
    Kf = _bb_far_kernel(m, w)
    ni, no = _bb_nin(m), _bb_nout(m)
    g1 = R[-1, -1 // 3, 1 // 3, 1]
    grid = vec([SVector{D,R}(ntuple(d -> g1[J[d]], Val(D))) for J in CartesianIndices(ntuple(_ -> 4, Val(D)))])
    V1 = tensor_vandermonde(grid, P)
    Vi = kron(Matrix{R}(I, ni, ni), V1)
    Vg = kron(Matrix{R}(I, no, no), V1)
    phys = grid .* (R(w) / 2)
    offs = far_offsets(Val(D))
    err = 0.0
    big = 0.0
    for f in eachindex(offs)
        o = offs[f]
        maximum(abs, o) == 2 || continue
        sc === nothing || offs[f] == sc.reps[sc.class[f]] || continue      # a covariant kernel: the representatives
        E = kernel_matrix(Kf, phys .+ Ref(SVector{D,R}(o) * R(w)), phys)
        Af = sc === nothing ? A[f] : A[sc.class[f]]
        err = max(err, Float64(maximum(abs, E - Vg * Af * transpose(Vi))))
        big = max(big, Float64(maximum(abs, E)))
    end
    return err / big
end

"""
    _bb_compress(A, sc, tol, interp, nfar; sectors=nothing, deflate=false, route=:auto) -> BBCompression

The shared bases and the compressed translations of the `nfar` far offsets, from their
dense forms `A` (per offset, or per class with the permutations `sc`): `U` the
dominant left singular vectors of the stacked `[M2L_1 ⋯ M2L_nfar]` and `V` the right
ones of `[M2L_1; ⋯; M2L_nfar]`, those of singular values above `tol` times the largest,
in Float64 (whatever the kernel's precision), and `C_o = Uᴴ·M2L_o·V`. Three routes
(`route=:auto` chooses by `tol`, the deflated one where `deflate`):

- **`:gram`, from `tol` = 1e-8 up:** the eigenvectors of `Σ_o M2L_o·M2L_oᴴ` and
  `Σ_o M2L_oᴴ·M2L_o` (for a covariant kernel from the class products, permuted: 16
  products in 3D in place of 316). Their eigenvalues, the squares of the singular
  values, leave the operators an error floor of 1e-9 to 2e-9 of the largest entry.
- **`:deflated`, from 1e-13 to 1e-8 (the black box's):** the Gram's eigenvectors above `1e-6` of the
  largest singular value (`U₀`, `V₀`), then the Gram of the stack projected off them,
  `Σ_o (I − U₀U₀ᴴ)·M2L_o·M2L_oᴴ·(I − U₀U₀ᴴ)` (and the same for `V`), formed offset by
  offset. Its entries are at most `1e-12` of the first Gram's, so its rounding is too:
  its eigenvectors above `tol` resolve singular values to about `1e-14` of the
  largest. `sectors` (the black box's, `_bb_sectors`; a pair: the rows' and the columns') splits both Grams into the blocks
  of the reflections' parities, which they cannot couple; each offset's projection
  and Gram then cost an eighth (in 3D). The Gram's eigenvectors near `1e-6` are
  inaccurate, and the second Gram makes up for them with vectors of its own: none to
  two more than the QR route's rank for the black box, but 28 more for the cube
  method's nearly full-rank operators at `p = 12` (651 of 728 against 623; cutoff
  1.3e-12), whose FMM error rose tenfold. So the cube and harmonic methods keep the QR
  route.
- **`:qr`, below 1e-8 without `deflate`, and below 1e-13:** the triangular factor of a
  QR of the stacked forms taken in blocks of offsets (the singular values of `R` are
  those of the stack, to rounding).

Measured on 18 cores (3D Laplace, the default cutoffs; `bench/method_comparison/bb_compress.jl`):
the deflated route by sectors gave the QR route's ranks and errors at `p = 10`
(cutoff 3.7e-9, rank 275, 2.9 s against 24.2 s) and `p = 12` (9.4e-11, rank 409, 6.6 s
against 66.5 s); without the sectors 5.4 and 12.3 s. Earlier, the Gram and QR routes
agreed at 3D Laplace `p = 8` (8.7e-8; 0.5 s against 10.7 s) and the 3D Stokeslet `p = 8`
(4.5e-7; 3.9 s against 102 s).
"""
function _bb_compress(A::Vector{Matrix{T}}, sc, tol::Float64, interp::Float64, nfar::Int;
                      sectors=nothing, deflate::Bool=false, route::Symbol=:auto) where {T}
    W = T <: Complex ? ComplexF64 : Float64
    N1, N2 = size(A[1])                     # targets × sources (the black box's square)
    route === :auto && (route = tol >= 1e-8 ? :gram : deflate && tol >= 1e-13 ? :deflated : :qr)
    secu, secv = sectors isa Tuple ? sectors : (sectors, sectors)        # the rows' and the columns'
    su = secu === nothing || route === :qr ? [collect(1:N1)] : secu
    sv = secv === nothing || route === :qr ? [collect(1:N2)] : secv
    if route === :gram
        Gu, Gv = _bb_grams(A, sc, nfar, W)
        λ1 = maximum(s -> eigmax(Hermitian(Gu[s, s])), su)
        Uc = [_bb_top(Gu[s, s], tol^2 * λ1) for s in su]
        Vc = [_bb_top(Gv[s, s], tol^2 * λ1) for s in sv]
    elseif route === :deflated
        Uc, Vc = _bb_deflated_bases(A, sc, tol, nfar, W, su, sv)
    elseif route === :qr
        dense(f) = Matrix{W}(_bb_dense(A, sc, f))
        Ru = zeros(W, 0, N1); Rv = zeros(W, 0, N2)
        for f0 in 1:8:nfar
            fs = f0:min(f0 + 7, nfar)
            Ru = Matrix(qr(vcat(Ru, (dense(f)' for f in fs)...)).R)        # Ruᴴ·Ru = Σ M2L·M2Lᴴ
            Rv = Matrix(qr(vcat(Rv, (dense(f) for f in fs)...)).R)         # Rvᴴ·Rv = Σ M2Lᴴ·M2L
        end
        sb(F) = count(>(tol * F.S[1]), F.S)
        Fu = svd(Ru'); Fv = svd(Rv)
        Uc = [Fu.U[:, 1:sb(Fu)]]; Vc = [Fv.V[:, 1:sb(Fv)]]
    else
        throw(ArgumentError("route must be :auto, :gram, :deflated or :qr"))
    end
    # at least one vector a side (an operator that vanishes)
    sum(B -> size(B, 2), Uc) == 0 && (Uc[1] = Matrix{W}(I, length(su[1]), 1))
    sum(B -> size(B, 2), Vc) == 0 && (Vc[1] = Matrix{W}(I, length(sv[1]), 1))
    C = _bb_cores(A, sc, nfar, Uc, Vc, su, sv, T, W)
    U = _bb_place(Uc, su, N1); V = _bb_place(Vc, sv, N2)
    return BBCompression{T}(Matrix{T}(U), Matrix{T}(V'), C, tol, interp)
end

# the eigenvectors of a Hermitian matrix with eigenvalues above thr, the largest first
_bb_top(G, thr) = (e = eigen(Hermitian(G)); e.vectors[:, reverse(findall(>(thr), e.values))])
# the bases of the sectors (their rows), placed in the rows of their sectors: one matrix, the sectors' columns in turn
function _bb_place(Bs, secs, n)
    out = zeros(eltype(Bs[1]), n, sum(B -> size(B, 2), Bs))
    c = 0
    for (B, s) in zip(Bs, secs)
        out[s, c+1:c+size(B, 2)] = B
        c += size(B, 2)
    end
    return out
end
# consecutive ranges of the given lengths
_bb_ranges(ns) = (o = cumsum([0; ns]); [o[k]+1:o[k+1] for k in eachindex(ns)])

# C_o = Uᴴ·M2L_o·V by sectors (the rows of each sector's basis are its own): each offset's form permuted to the
# sectors' order once, then a product a sector; the offsets over Julia threads, BLAS on one thread
function _bb_cores(A::Vector{<:Matrix}, sc, nfar::Int, Uc, Vc, su, sv, ::Type{T}, ::Type{W}) where {T,W}
    cu = _bb_ranges(size.(Uc, 2)); cv = _bb_ranges(size.(Vc, 2))      # the bases' columns by sector
    ru = _bb_ranges(length.(su)); rv = _bb_ranges(length.(sv))          # the rows of the permuted forms by sector
    pu = reduce(vcat, su); pv = reduce(vcat, sv)
    nu = last(cu[end]); nv = last(cv[end])
    C = Array{T,3}(undef, nu, nv, nfar)
    chunks = collect(Iterators.partition(1:nfar, cld(nfar, Threads.nthreads())))
    nblas = BLAS.get_num_threads()
    nblas > 1 && BLAS.set_num_threads(1)
    try
        @_threads for c in eachindex(chunks)
            X = zeros(W, nu, length(pv)); Y = zeros(W, nu, nv)
            for f in chunks[c]
                a = Matrix{W}(_bb_dense(A, sc, f))[pu, pv]
                for k in eachindex(su)
                    mul!(view(X, cu[k], :), Uc[k]', view(a, ru[k], :))
                end
                for k in eachindex(sv)
                    mul!(view(Y, :, cv[k]), view(X, :, rv[k]), Vc[k])
                end
                C[:, :, f] .= Y
            end
        end
    finally
        nblas > 1 && BLAS.set_num_threads(nblas)
    end
    return C
end

# Σ_o M2L_o·M2L_oᴴ and Σ_o M2L_oᴴ·M2L_o: per offset, or from the class products permuted (each offset's
# permutation is a bijection, so the columns of a product land in distinct columns: threaded by column)
function _bb_grams(A::Vector{<:Matrix}, sc, nfar::Int, ::Type{W}) where {W}
    N1, N2 = size(A[1])
    Gu = zeros(W, N1, N1); Gv = zeros(W, N2, N2)
    if sc === nothing
        for f in 1:nfar
            a = Matrix{W}(A[f])
            mul!(Gu, a, a', true, true)
            mul!(Gv, a', a, true, true)
        end
        return Gu, Gv
    end
    Pu = [Matrix{W}(a) * Matrix{W}(a)' for a in A]
    Pv = [Matrix{W}(a)' * Matrix{W}(a) for a in A]
    for f in 1:nfar
        c = sc.class[f]
        _bb_scatter!(Gu, Pu[c], sc.idx_t[f], sc.sgn_t[f])
        _bb_scatter!(Gv, Pv[c], sc.idx[f], sc.sgn[f])
    end
    return Gu, Gv
end
function _bb_scatter!(G, P, ix, sg)
    @_threads for j in axes(P, 2)
        @inbounds for i in axes(P, 1)
            G[ix[i], ix[j]] += sg[i] * sg[j] * P[i, j]
        end
    end
    return G
end

"""
    _bb_sectors(::Val{D}, p, nc, e=0) -> Vector{Vector{Int}}

The entries of the black box's expansions (`nc` components of `p^D` Chebyshev
coefficients, component major, then `e` scalar ones: the extended Stokeslet's) by
their parities under the reflections `x_k → −x_k`: `T_j(−x) = (−1)^j T_j(x)`, and a
vector kernel's component `k` changes sign with axis `k`. The reflections act
diagonally (±1), and for a covariant kernel the far offsets' Grams commute with them,
so the Grams have no entries between sectors (`_bb_compress`).
"""
function _bb_sectors(::Val{D}, p::Int, nc::Int, e::Int=0) where {D}
    cart = CartesianIndices(ntuple(_ -> p, Val(D)))
    N = p^D
    lab = Vector{Int}(undef, (nc + e) * N)
    for b in 1:nc+e, (n, J) in enumerate(cart)
        bits = 0
        for k in 1:D
            bits |= ((J[k] - 1 + (nc > 1 && b == k ? 1 : 0)) & 1) << (k - 1)
        end
        lab[(b - 1) * N + n] = bits
    end
    return [findall(==(s), lab) for s in 0:(1 << D) - 1]
end

# the cutoff of the first Gram in the deflated route, where its eigenvectors are still accurate (its rounding is
# ε of the largest eigenvalue, the square of the largest singular value)
const _BB_DEFLATE = 1e-6

# The bases of the deflated route (`_bb_compress`): the Gram's dominant eigenvectors, then those of the Gram of the
# stack projected off them, sector by sector; the offsets over Julia threads, each thread its own Grams, BLAS on
# one thread (the sectors' products are small).
function _bb_deflated_bases(A::Vector{<:Matrix}, sc, tol::Float64, nfar::Int, ::Type{W}, su, sv) where {W}
    N1, N2 = size(A[1])
    Gu, Gv = _bb_grams(A, sc, nfar, W)
    λ1 = maximum(s -> eigmax(Hermitian(Gu[s, s])), su)
    U0 = [_bb_top(Gu[s, s], _BB_DEFLATE^2 * λ1) for s in su]
    V0 = [_bb_top(Gv[s, s], _BB_DEFLATE^2 * λ1) for s in sv]
    Gu = Gv = nothing
    nt = Threads.nthreads()
    chunks = collect(Iterators.partition(1:nfar, cld(nfar, nt)))
    HU = [[zeros(W, length(s), length(s)) for s in su] for _ in chunks]
    HV = [[zeros(W, length(s), length(s)) for s in sv] for _ in chunks]
    nblas = BLAS.get_num_threads()
    nblas > 1 && BLAS.set_num_threads(1)
    try
        @_threads for c in eachindex(chunks)
            hu = HU[c]; hv = HV[c]
            Bu = [zeros(W, length(s), N2) for s in su]; Bv = [zeros(W, N1, length(s)) for s in sv]
            Tu = [zeros(W, size(B0, 2), N2) for B0 in U0]; Tv = [zeros(W, N1, size(B0, 2)) for B0 in V0]
            for f in chunks[c]
                a = Matrix{W}(_bb_dense(A, sc, f))
                for k in eachindex(su)
                    copyto!(Bu[k], view(a, su[k], :))
                    mul!(Tu[k], U0[k]', Bu[k]); mul!(Bu[k], U0[k], Tu[k], -1, 1)        # (I − U₀U₀ᴴ)·M2L
                    _bb_gram_add!(hu[k], Bu[k], false)
                end
                for k in eachindex(sv)
                    copyto!(Bv[k], view(a, :, sv[k]))
                    mul!(Tv[k], Bv[k], V0[k]); mul!(Bv[k], Tv[k], V0[k]', -1, 1)        # M2L·(I − V₀V₀ᴴ)
                    _bb_gram_add!(hv[k], Bv[k], true)
                end
            end
        end
    finally
        nblas > 1 && BLAS.set_num_threads(nblas)
    end
    # a sector's basis: U₀ and the deflated Gram's eigenvectors above the cutoff, orthonormalized together
    function bases(B0s, Hs)
        map(eachindex(B0s)) do k
            B1 = _bb_top(Hermitian(sum(h[k] for h in Hs), :U), tol^2 * λ1)
            B1 .-= B0s[k] * (B0s[k]' * B1)
            Matrix(qr(hcat(B0s[k], B1)).Q)
        end
    end
    return bases(U0, HU), bases(V0, HV)
end
# H += B·Bᴴ (the upper triangle), or Bᴴ·B
_bb_gram_add!(H::Matrix{Float64}, B::Matrix{Float64}, t::Bool) = BLAS.syrk!('U', t ? 'T' : 'N', 1.0, B, 1.0, H)
_bb_gram_add!(H::Matrix{ComplexF64}, B::Matrix{ComplexF64}, t::Bool) = BLAS.herk!('U', t ? 'C' : 'N', 1.0, B, 1.0, H)

# M2M and L2L are pure interpolation (width independent); only the M2L scales.
function rescale(ref::LevelOperators{T,R,BBExtras{D,R,T}}, m::BlackBox, w::Real) where {T,R,D}
    a = homogeneity(m.kernel)
    a === nothing && throw(ArgumentError("rescale needs a homogeneous kernel"))
    λ = R(w) / ref.width
    e = ref.extra
    return typeof(ref)(R(w), ref.M2M, ref.L2L, ref.M2L, ref.m2m_scale, ref.l2l_scale,
                       ref.m2l_scale * λ^a, BBExtras{D,R,T}(e.nodes .* λ, e.scale / λ, e.VI, e.sc, e.reps, e.comp))
end

"""
    s2m!(col, m, ops, xs, τs, c)

Chebyshev moments of the sources of a childless node: each density type adds its
action on the basis through `accumulate_moments!`.
"""
function s2m!(col::AbstractVector, m::BlackBox{D,K,P}, ops::LevelOperators, xs::AbstractVector,
              τs::AbstractVector, c::SVector{D}) where {D,K,P}
    fill!(col, zero(eltype(col)))
    return s2m_accumulate!(col, m, ops, xs, τs, c)
end
function s2m_accumulate!(col::AbstractVector, m::BlackBox{D,K,P}, ops::LevelOperators, xs::AbstractVector,
                         τs::AbstractVector, c::SVector{D}) where {D,K,P}
    return _s2m_loop!(col, Val(P), xs, τs, c, ops.extra.scale, Val(_bb_nin(m)))
end
function _s2m_loop!(col, vp::Val, xs, τs, c, s, vn::Val)
    @inbounds for i in eachindex(xs)
        accumulate_moments!(col, vp, (xs[i] - c) * s, s, τs[i], vn)
    end
    return col
end

"""
    accumulate_moments!(col, ::Val{P}, x̂, scale, τ[, ::Val{nc}])

Add the moments of one source at `x̂ ∈ [-1,1]^D` with density `τ` to `col`, row by
row: row `r` (the indices of the slow axes, `k`, or `(k, l)` in 3D) of component `b`
holds the `P` entries `(b, j, r)`, and one source adds to it the Chebyshev values
along x times scalars of the other axes (`_row_add`). A density type adds a method
of `_row_add` (and of `_moment_order`, `_moment_ncomp` when it differs from a
charge's), which serves the host and the device (`_s2m_cheb_kernel!`). `nc`: the
components of `col` (the method's multipoles'; by default the density's).
"""
@inline accumulate_moments!(col, vp::Val, x̂::SVector{D}, scale, τ) where {D} =
    accumulate_moments!(col, vp, x̂, scale, τ, Val(_moment_ncomp(typeof(τ), Val(D))))
@inline function accumulate_moments!(col, ::Val{P}, x̂::SVector{D}, scale, τ, nc::Val) where {P,D}
    o = Val(_moment_order(typeof(τ)))
    X = _cheb_vectors(Val(P), x̂[1], o)
    Y = _cheb_vectors(Val(P), x̂[2], o)
    Z = D == 3 ? _cheb_vectors(Val(P), x̂[3], o) : nothing
    N = P^D
    @inbounds for r in 1:P^(D-1)
        k = (r - 1) % P + 1
        Yk = _pick(Y, k)
        Zl = Z === nothing ? _unit_axis(x̂[1]) : _pick(Z, (r - 1) ÷ P + 1)
        acc = _row_add(_row_zeros(eltype(col), Val(P), nc), τ, scale, X, Yk, Zl, Val(D))
        _row_store_add!(col, acc, (r - 1) * P, N)
    end
    return col
end
# the 1D values T (and T′, T″ to the order a density needs) along an axis: vectors of P, or the scalars of degree k − 1
@inline _cheb_vectors(::Val{P}, x, ::Val{0}) where {P} = (chebyshev_values(Val(P), x), nothing, nothing)
@inline _cheb_vectors(::Val{P}, x, ::Val{1}) where {P} = (chebyshev_values_derivatives(Val(P), x)..., nothing)
@inline _cheb_vectors(::Val{P}, x, ::Val{2}) where {P} = chebyshev_values_derivatives2(Val(P), x)
@inline _pick(V, k) = map(v -> v === nothing ? nothing : (@inbounds v[k]), V)
@inline _unit_axis(x) = (one(x), zero(x), zero(x))           # the missing third axis of 2D
# T_{k−1}(y) and its derivatives by the recurrence (a device work-item's own row)
@inline function _cheb_scalars(k::Int, y, ::Val{o}) where {o}
    t0 = one(y); t1 = y
    d0 = zero(y); d1 = one(y)
    e0 = zero(y); e1 = zero(y)
    k == 1 && return (t0, o >= 1 ? d0 : nothing, o >= 2 ? e0 : nothing)
    for _ in 3:k
        e0, e1 = e1, 4d1 + 2y * e1 - e0
        d0, d1 = d1, 2t1 + 2y * d1 - d0
        t0, t1 = t1, 2y * t1 - t0
    end
    return (t1, o >= 1 ? d1 : nothing, o >= 2 ? e1 : nothing)
end
@inline _row_zeros(::Type{T}, ::Val{P}, ::Val{nc}) where {T,P,nc} = ntuple(_ -> zero(SVector{P,T}), Val(nc))
@inline function _row_store_add!(col, acc::NTuple{nc,SVector{P}}, o::Int, N::Int) where {nc,P}
    base = firstindex(col) - 1 + o
    @inbounds for b in 1:nc, j in 1:P
        col[base + (b - 1) * N + j] += acc[b][j]
    end
    return col
end
# the derivatives a density's moments take (0: values, 1: gradients, 2: Laplacians) and its moments' components
_moment_order(::Type{<:Number}) = 0
_moment_order(::Type{<:SVector}) = 0
_moment_order(::Type{<:Dipole}) = 1
_moment_order(::Type{<:Rotlet}) = 1
_moment_order(::Type{<:Doublet}) = 2
_moment_order(::Type{<:Stresslet}) = 1
# the tuples' by dispatch, which folds to a constant in a GPU kernel (`maximum` over `fieldtypes` did not, on Metal)
_moment_order(::Type{Tuple{}}) = 0
_moment_order(::Type{T}) where {T<:Tuple} = max(_moment_order(fieldtype(T, 1)), _moment_order(Base.tuple_type_tail(T)))
_moment_ncomp(::Type{<:Number}, ::Val{D}) where {D} = 1
_moment_ncomp(::Type{<:Dipole}, ::Val{D}) where {D} = 1
_moment_ncomp(::Type{<:SVector{D}}, ::Val{D}) where {D} = D
_moment_ncomp(::Type{<:Rotlet}, ::Val{D}) where {D} = D
_moment_ncomp(::Type{<:Doublet}, ::Val{D}) where {D} = D
_moment_ncomp(::Type{<:Stresslet}, ::Val{D}) where {D} = D + 1      # and the source of fluid (`_BBStokes`)
# a tuple's, the most of its members' (by dispatch, as `_moment_order`)
_moment_ncomp(::Type{Tuple{}}, ::Val{D}) where {D} = 1
_moment_ncomp(::Type{T}, vd::Val{D}) where {T<:Tuple,D} = max(_moment_ncomp(fieldtype(T, 1), vd), _moment_ncomp(Base.tuple_type_tail(T), vd))

"""
    _row_add(acc, τ, scale, X, Y, Z, ::Val{D}) -> acc

One source's contribution to a row of its moments, added to `acc` (a tuple of an
`SVector{P}` per component): `X = (T, T′, T″)` the vectors along x (`nothing` past
the order the density needs), `Y`, `Z` the scalars of the row's degrees along y and z
(`Z = (1, 0, 0)` in 2D); `scale = 2/w` for the chain rule of derivatives. A
singularity that is a differential operator applied to the kernel contributes that
operator applied to the basis. A density with fewer components than `acc` adds to
its first ones (`_acc_first`: a stokeslet's moments where the multipoles carry the
stresslets' sources of fluid too).
"""
@inline _row_add(acc, τ::Number, s, X, Y, Z, ::Val{D}) where {D} = (acc[1] + X[1] * (Y[1] * Z[1] * τ),)
@inline function _row_add(acc, τ::Dipole{2}, s, X, Y, Z, ::Val{2})
    d = τ.d * s
    return (acc[1] + X[2] * (Y[1] * d[1]) + X[1] * (Y[2] * d[2]),)
end
@inline function _row_add(acc, τ::Dipole{3}, s, X, Y, Z, ::Val{3})
    d = τ.d * s
    return (acc[1] + X[2] * (Y[1] * Z[1] * d[1]) + X[1] * (Y[2] * Z[1] * d[2] + Y[1] * Z[2] * d[3]),)
end
@inline _row_add(acc, τ::Tuple, s, X, Y, Z, vd::Val) = _row_add(_row_add(acc, first(τ), s, X, Y, Z, vd), Base.tail(τ), s, X, Y, Z, vd)
@inline _row_add(acc, ::Tuple{}, s, X, Y, Z, ::Val) = acc
# the first entries of acc plus v (as long as v; acc's others kept)
@inline _acc_first(acc::Tuple, ::Tuple{}) = acc
@inline _acc_first(acc::Tuple, v::Tuple) = (first(acc) + first(v), _acc_first(Base.tail(acc), Base.tail(v))...)
# Stokes: vector moments, component major
@inline function _row_add(acc::Tuple, f::SVector{D}, s, X, Y, Z, ::Val{D}) where {D}
    a = Y[1] * Z[1]
    return _acc_first(acc, ntuple(b -> X[1] * (a * f[b]), Val(D)))
end
# 2D rotlet: u = -ω ε_{jk} ∂_{s_k} G_{ij}  ⇒  moment ω·scale·(-∂₂T_n, ∂₁T_n)
@inline function _row_add(acc::Tuple, τ::Rotlet, s, X, Y, Z, ::Val{2})
    w = τ.ω * s
    return _acc_first(acc, (-(X[1] * (w * Y[2])), X[2] * (w * Y[1])))
end
# the gradient of T_n along the row, (∂₁T, ∂₂T[, ∂₃T])
@inline _row_gradient(X, Y, Z, ::Val{2}) = (X[2] * (Y[1] * Z[1]), X[1] * (Y[2] * Z[1]))
@inline _row_gradient(X, Y, Z, ::Val{3}) = (X[2] * (Y[1] * Z[1]), X[1] * (Y[2] * Z[1]), X[1] * (Y[1] * Z[2]))
# 3D rotlet: u_i = ½ ε_{jkl} ω_j ∂_{s_k} G_{il}  ⇒  moment ½·scale·(ω × ∇T_n)
@inline function _row_add(acc::Tuple, τ::Rotlet, s, X, Y, Z, ::Val{3})
    ω = τ.ω * (s / 2)
    gx, gy, gz = _row_gradient(X, Y, Z, Val(3))
    return _acc_first(acc, (ω[2] * gz - ω[3] * gy, ω[3] * gx - ω[1] * gz, ω[1] * gy - ω[2] * gx))
end
# doublet: u = ½∇²_s G·g  ⇒  moment ½·scale²·(∇²T_n)·g. With the column of the sources of fluid
# (`_BBStokes`: the multipoles' component D + 1), u = −½ (g·∇_s) of a source's  ⇒  that component's
# moment −(scale²/4)·(g·∇T_n) (per unit width): one derivative, and no pressure but the
# compression's (the ½∇² moments' pressure is the interpolation's error of ½∇²_s of the pressure
# row, which vanishes: over the doublets' velocity gradient, 1.7e-7 at p = 6 in 3D on uniform
# points and 6e-6 on clustered ones, against 4e-10 and 4e-8 this way; the velocity's error 15–100
# times smaller too)
@inline function _row_add(acc::NTuple{N,Any}, τ::Doublet{D}, s, X, Y, Z, vd::Val{D}) where {N,D}
    if N > D
        q = _row_dot(τ.g, _row_gradient(X, Y, Z, vd)) * (-(s * s) / 4)
        return ntuple(b -> b == D + 1 ? acc[b] + q : acc[b], Val(N))
    end
    g = τ.g * (s * s / 2)
    lap = X[3] * (Y[1] * Z[1]) + X[1] * (Y[3] * Z[1] + Y[1] * Z[3])
    return _acc_first(acc, ntuple(b -> lap * g[b], Val(D)))
end
# stresslet: u = −(ν_k f_l + f_k ν_l) ∂_{s_k} G_{il} − (f·ν)·(a source of fluid), its pressure alike
# (`_BBStokes`)  ⇒  moments −scale·(f (ν·∇T_n) + ν (f·∇T_n)) and, the source's (per unit width),
# −(f·ν)·(scale/2)·T_n
@inline function _row_add(acc::Tuple, τ::Stresslet{D}, s, X, Y, Z, vd::Val{D}) where {D}
    g = _row_gradient(X, Y, Z, vd)
    f = τ.f * s
    ν = τ.ν
    νg = _row_dot(ν, g)
    fg = _row_dot(f, g)
    q = X[1] * (Y[1] * Z[1] * (-sum(τ.f .* τ.ν) * (s / 2)))
    return _acc_first(acc, (ntuple(b -> -(f[b] * νg + ν[b] * fg), vd)..., q))
end
@inline _row_dot(a, g::NTuple{2}) = a[1] * g[1] + a[2] * g[2]
@inline _row_dot(a, g::NTuple{3}) = a[1] * g[1] + a[2] * g[2] + a[3] * g[3]
supports_density(m::BlackBox, ::Type{<:Stresslet}) = (_bb_x(m) & 1) != 0
supports_output(m::BlackBox, ::Pressure) = (_bb_x(m) & 2) != 0

partial_to_multipole!(M::AbstractVecOrMat, ::BlackBox, ::LevelOperators, pM::AbstractVecOrMat, work) = copyto!(M, pM)
partial_to_local!(L::AbstractVecOrMat, ::BlackBox, ::LevelOperators, pL::AbstractVecOrMat, work) = copyto!(L, pL)

"""
    l2t(m, ops, L, xrel, out=Potential())

The local Chebyshev series (or its gradient) at `xrel` relative to the box center
(`_bb_local`, which the device evaluation calls too).
"""
@inline l2t(m::BlackBox{D,K,P}, ops::LevelOperators, L::AbstractVector, xrel::SVector{D}, out=Potential()) where {D,K,P} =
    _bb_local(Val(D), Val(P), Val(ncomp(m.kernel, Val(D))), L, xrel * ops.extra.scale, ops.extra.scale, out)
@inline _bb_local(::Val{2}, ::Val{P}, vc::Val, L, x̂, s, ::Potential) where {P} = _bb_value(vc, L, P, x̂)
@inline _bb_local(::Val{2}, ::Val{P}, vc::Val, L, x̂, s, ::Gradient) where {P} = _bb_gradient(vc, L, P, x̂) * s
@inline function _bb_local(::Val{3}, ::Val{P}, vc::Val, L, x̂, s, ::Potential) where {P}
    tx = chebyshev_values(Val(P), x̂[1])
    ty = chebyshev_values(Val(P), x̂[2])
    tz = chebyshev_values(Val(P), x̂[3])
    return _bb_value3(vc, L, Val(P), tx, ty, tz)
end
@inline function _bb_local(::Val{3}, ::Val{P}, vc::Val, L, x̂, s, ::Gradient) where {P}
    tx, dx = chebyshev_values_derivatives(Val(P), x̂[1])
    ty, dy = chebyshev_values_derivatives(Val(P), x̂[2])
    tz, dz = chebyshev_values_derivatives(Val(P), x̂[3])
    return _bb_grad3c(vc, L, Val(P), tx, dx, ty, dy, tz, dz) * s
end
# the pressure (`_BBStokes`): the series of the component after the kernel's, w·p
@inline _bb_local(::Val{2}, ::Val{P}, ::Val{nc}, L, x̂, s, ::Pressure) where {P,nc} =
    clenshaw2d(view(L, firstindex(L) + nc * P * P:firstindex(L) - 1 + (nc + 1) * P * P), P, x̂[1], x̂[2]) * (s / 2)
@inline function _bb_local(::Val{3}, ::Val{P}, ::Val{nc}, L, x̂, s, ::Pressure) where {P,nc}
    tx = chebyshev_values(Val(P), x̂[1])
    ty = chebyshev_values(Val(P), x̂[2])
    tz = chebyshev_values(Val(P), x̂[3])
    return _bb_sum3(L, firstindex(L) - 1 + nc * P * P * P, Val(P), tx, ty, tz) * (s / 2)
end
@inline _bb_value(::Val{1}, L, P, x̂) = clenshaw2d(L, P, x̂[1], x̂[2])
@inline function _bb_value(::Val{nc}, L, P, x̂) where {nc}
    return SVector(ntuple(a -> clenshaw2d(view(L, (a - 1) * P * P + 1:a * P * P), P, x̂[1], x̂[2]), Val(nc)))
end
@inline function _bb_gradient(::Val{1}, L, P, x̂::SVector{2})
    gx, gy = clenshaw2d_gradient(L, P, x̂[1], x̂[2])
    return SVector(gx, gy)
end
# velocity gradient ∂u_a/∂x_j as an SMatrix (rows a, columns j)
@inline function _bb_gradient(::Val{2}, L, P, x̂::SVector{2})
    g1 = clenshaw2d_gradient(view(L, 1:P * P), P, x̂[1], x̂[2])
    g2 = clenshaw2d_gradient(view(L, P * P + 1:2 * P * P), P, x̂[1], x̂[2])
    return SMatrix{2,2}(g1[1], g2[1], g1[2], g2[2])
end

# 3D: the 1D values (and derivatives) at the point, then the series as nested sums,
# the fast axis innermost: P³ + P² + P multiply-adds for the value
@inline function _bb_sum3(L, o::Int, ::Val{P}, tx, ty, tz) where {P}
    @inbounds begin
        z = zero(L[o+1] * tx[1])
        acc = z * ty[1] * tz[1]
        for l in 1:P
            accl = z * ty[1]
            for k in 1:P
                base = o + (k - 1) * P + (l - 1) * P * P
                a = z
                for j in 1:P
                    a += L[base+j] * tx[j]
                end
                accl += a * ty[k]
            end
            acc += accl * tz[l]
        end
        return acc
    end
end
@inline function _bb_grad3(L, o::Int, ::Val{P}, tx, dx, ty, dy, tz, dz) where {P}
    @inbounds begin
        z = zero(L[o+1] * tx[1])
        gx = gy = gz = z * ty[1] * tz[1]
        for l in 1:P
            vl = gxl = gyl = z * ty[1]
            for k in 1:P
                base = o + (k - 1) * P + (l - 1) * P * P
                a = z; b = z
                for j in 1:P
                    a += L[base+j] * tx[j]
                    b += L[base+j] * dx[j]
                end
                vl += a * ty[k]
                gxl += b * ty[k]
                gyl += a * dy[k]
            end
            gx += gxl * tz[l]
            gy += gyl * tz[l]
            gz += vl * dz[l]
        end
        return SVector(gx, gy, gz)
    end
end
@inline _bb_value3(::Val{1}, L, vp::Val{P}, tx, ty, tz) where {P} = _bb_sum3(L, firstindex(L) - 1, vp, tx, ty, tz)
@inline _bb_value3(::Val{nc}, L, ::Val{P}, tx, ty, tz) where {nc,P} =
    SVector(ntuple(a -> _bb_sum3(L, firstindex(L) - 1 + (a - 1) * P * P * P, Val(P), tx, ty, tz), Val(nc)))
@inline _bb_grad3c(::Val{1}, L, vp::Val{P}, tx, dx, ty, dy, tz, dz) where {P} = _bb_grad3(L, firstindex(L) - 1, vp, tx, dx, ty, dy, tz, dz)
# velocity gradient ∂u_a/∂x_j as an SMatrix (rows a, columns j)
@inline function _bb_grad3c(::Val{nc}, L, ::Val{P}, tx, dx, ty, dy, tz, dz) where {nc,P}
    g = ntuple(a -> _bb_grad3(L, firstindex(L) - 1 + (a - 1) * P * P * P, Val(P), tx, dx, ty, dy, tz, dz), Val(nc))
    return SMatrix{nc,3}(ntuple(i -> g[(i - 1) % nc + 1][(i - 1) ÷ nc + 1], Val(3nc)))
end

# The translations of a level class by class (a covariant kernel): per class, the
# pairs of its list in chunks, each source multipole gathered through its offset's
# P_sᵀ, one GEMM with the class's operator, each product added to its target
# through P_t. Tasks take blocks of targets, so a target's column has one writer.
function m2l_level!(pL::AbstractMatrix, m::BlackBox, ops::LevelOperators{T,R,X,<:PermutedM2L},
                    Mp::AbstractMatrix, il::InteractionList, off::Int, state::FMMState) where {T,R<:Real,X}
    e = ops.extra
    N = size(Mp, 1)                 # the multipoles' entries, and the partial locals' (the extended Stokeslet's may differ)
    No = size(pL, 1)
    nt = length(il.torder)
    nt == 0 && return pL
    lists = _class_lists(state, il, e.sc.class, length(e.reps), off + 1)
    ws = _task_workspaces(state, max(N, No), _TASK_COLUMNS, 0)
    nblocks = cld(nt, _TARGET_BLOCK)
    next = Threads.Atomic{Int}(1)
    nblas = BLAS.get_num_threads()
    nblas > 1 && BLAS.set_num_threads(1)
    try
        @_threads for t in 1:length(ws)
            G, Rw, _ = ws[t]
            while true
                blk = Threads.atomic_add!(next, 1)
                blk > nblocks && break
                g1 = (blk - 1) * _TARGET_BLOCK + 1
                g2 = min(blk * _TARGET_BLOCK, nt)
                for c in eachindex(e.reps)
                    _bb_translate_targets!(pL, Mp, e.reps[c], e.sc, lists[c], g1, g2, G, Rw, ops.m2l_scale, N, No)
                end
            end
        end
    finally
        nblas > 1 && BLAS.set_num_threads(nblas)
    end
    return pL
end
function _bb_translate_targets!(pL, Mp, rep, sc::SymmetryClasses, cl::ClassList, g1::Int, g2::Int, G, Rw, α, N::Int, No::Int)
    r1, r2 = _target_runs(cl, g1, g2)
    r1 > r2 && return pL
    a = Int(cl.ptr[r1])
    b = Int(cl.ptr[r2+1]) - 1
    cap = size(G, 2)
    for ca in a:cap:b
        cb = min(ca + cap - 1, b)
        ncol = cb - ca + 1
        @inbounds for q in 1:ncol
            f = Int(cl.f[ca+q-1])
            _gather_column!(G, Mp, Int(cl.src[ca+q-1]), sc.idx[f], sc.sgn[f], q, N, Val(1))
        end
        apply!(view(Rw, 1:No, 1:ncol), rep, view(G, 1:N, 1:ncol), α)
        s1, s2 = _run_range(cl, ca, cb)
        @inbounds for r in s1:s2
            t = Int(cl.tgt[r])
            for q in max(Int(cl.ptr[r]), ca):min(Int(cl.ptr[r+1]) - 1, cb)
                f = Int(cl.f[q])
                idx = sc.idx_t[f]; sgn = sc.sgn_t[f]
                col = q - ca + 1
                for i in 1:No
                    pL[idx[i], t] += sgn[i] * Rw[i, col]
                end
            end
        end
    end
    return pL
end

# The compressed translations of a level: the multipoles of its nodes compressed at once
# (Mt = Vt·M, rv × nl), per offset the pairs of its list gathered from Mt, one GEMM by
# C_o and each product added to its target's column of the compressed sums Lt (ru × nl),
# whose expansion U·Lt is added to the partial locals at once. Tasks take blocks of
# targets (each column of Lt has one writer), an offset at a time, in blocks of
# `_BB_TARGET_BLOCK` targets: with 316 offsets in 3D a block of 32 targets left GEMMs of
# a few columns.
const _BB_TARGET_BLOCK = 128
function m2l_level!(pL::AbstractMatrix, m::BlackBox, ops::LevelOperators{T,R,X,<:CompressedM2L},
                    Mp::AbstractMatrix, il::InteractionList, off::Int, state::FMMState{S}) where {T,R<:Real,X,S}
    nt = length(il.torder)
    nt == 0 && return pL
    c = ops.extra.comp
    nl = size(pL, 2)
    ru, rv = size(c.U, 2), size(c.Vt, 1)
    nfar = size(c.C, 3)
    Mt = _bb_level_buffer(state, :bb_mt, rv, nl)
    Lt = _bb_level_buffer(state, :bb_lt, ru, nl)
    mul!(Mt, c.Vt, view(Mp, :, off+1:off+nl))
    fill!(Lt, zero(S))
    lists = _class_lists(state, il, _bb_identity(nfar), nfar, off + 1)
    ws = _task_workspaces(state, max(ru, rv), _TASK_COLUMNS, 0)
    nblocks = cld(nt, _BB_TARGET_BLOCK)
    next = Threads.Atomic{Int}(1)
    nblas = BLAS.get_num_threads()
    nblas > 1 && BLAS.set_num_threads(1)
    try
        @_threads for t in 1:length(ws)
            G, Rw, _ = ws[t]
            while true
                blk = Threads.atomic_add!(next, 1)
                blk > nblocks && break
                g1 = (blk - 1) * _BB_TARGET_BLOCK + 1
                g2 = min(blk * _BB_TARGET_BLOCK, nt)
                for f in 1:nfar
                    _bb_compressed_targets!(Lt, Mt, view(c.C, :, :, f), lists[f], g1, g2, G, Rw, ops.m2l_scale, off)
                end
            end
        end
    finally
        nblas > 1 && BLAS.set_num_threads(nblas)
    end
    mul!(pL, c.U, Lt, true, true)
    return pL
end
_bb_identity(n::Int) = get!(() -> collect(1:n), _BB_IDENTITY, n)
const _BB_IDENTITY = Dict{Int,Vector{Int}}()
# a work matrix of the state, rows × cols at least (a view of that size)
function _bb_level_buffer(state::FMMState{S}, key::Symbol, rows::Int, cols::Int) where {S}
    A = get(state.scratch, key, nothing)
    if A === nothing || size(A, 1) != rows || size(A, 2) < cols
        A = Matrix{S}(undef, rows, max(cols, A === nothing ? 0 : size(A, 2)))
        state.scratch[key] = A
    end
    return view(A::Matrix{S}, :, 1:cols)
end
function _bb_compressed_targets!(Lt, Mt, C, cl::ClassList, g1::Int, g2::Int, G, Rw, α, off::Int)
    r1, r2 = _target_runs(cl, g1, g2)
    r1 > r2 && return Lt
    a = Int(cl.ptr[r1])
    b = Int(cl.ptr[r2+1]) - 1
    cap = size(G, 2)
    ru, rv = size(C)
    for ca in a:cap:b
        cb = min(ca + cap - 1, b)
        ncol = cb - ca + 1
        @inbounds for q in 1:ncol
            s = Int(cl.src[ca+q-1]) - off
            for i in 1:rv
                G[i, q] = Mt[i, s]
            end
        end
        mul!(view(Rw, 1:ru, 1:ncol), C, view(G, 1:rv, 1:ncol), α, false)
        s1, s2 = _run_range(cl, ca, cb)
        @inbounds for r in s1:s2
            t = Int(cl.tgt[r])
            for q in max(Int(cl.ptr[r]), ca):min(Int(cl.ptr[r+1]) - 1, cb)
                col = q - ca + 1
                for i in 1:ru
                    Lt[i, t] += Rw[i, col]
                end
            end
        end
    end
    return Lt
end

"""
    multipole_field(m, ops, M, xrel)

Far field of the moments `M` at `xrel`: the equivalent nodal weights `VIᵀ M` acting
through the kernel. Used by tests.
"""
function multipole_field(m::BlackBox{D}, ops::LevelOperators, M::AbstractVector, xrel::SVector{D}) where {D}
    if _bb_x(m) != 0                    # the extended Stokeslet's: its velocity rows (the pressure: `multipole_field(.., Pressure())`)
        return multipole_field(m, ops, M, xrel, Potential())
    end
    K = m.kernel
    nodes = ops.extra.nodes
    nn = length(nodes)
    nc = Val(ncomp(K, Val(D)))
    wts = kron(Matrix{eltype(ops.extra.VI)}(I, ncomp(K, Val(D)), ncomp(K, Val(D))), transpose(ops.extra.VI)) * M
    S = promote_type(eltype(wts), eltype(kernel_eltype(K, eltype(nodes), typeof(xrel))))
    acc = _field_zero(S, nc)
    for n in 1:nn
        acc += K(nodes[n], xrel) * _load(wts, n, nn, nc)
    end
    return acc
end
# the extended Stokeslet's far field (`_BBStokes`): the velocity or the pressure of the moments `M`
function multipole_field(m::BlackBox{D}, ops::LevelOperators, M::AbstractVector, xrel::SVector{D}, out) where {D}
    nodes = ops.extra.nodes
    nn = length(nodes)
    nc, ni = _bb_nc(m), _bb_nin(m)
    Kf = _bb_far_kernel(m, ops.width)
    wts = kron(Matrix{eltype(ops.extra.VI)}(I, ni, ni), transpose(ops.extra.VI)) * M
    acc = sum(Kf(nodes[n], xrel) * _load(wts, n, nn, Val(ni)) for n in 1:nn)
    out isa Pressure && return acc[nc+1] / ops.width
    return SVector(ntuple(i -> acc[i], Val(D)))
end
