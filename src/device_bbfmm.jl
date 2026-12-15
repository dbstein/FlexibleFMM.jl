# The black-box method on a device: its far-field data (the scale of each level; the
# order and the components as type parameters, so that the kernels unroll their
# loops over the Chebyshev degrees), the S2M kernel and the evaluation of the local
# Chebyshev series. Its M2M and L2L are dense GEMMs and its translations the class
# GEMMs of the device plan (`_device_plan`), as the other methods'.

# nc: the kernel's components; X: the extended Stokeslet's (`_BBStokes`; bit 1 a multipole component, bit 2 a
# local one, after the kernel's)
struct DeviceChebyshev{P,nc,X,V,A}
    scales::V             # 2/w per level
    t1d::A                # P × P × 2: the 1-D factors B_δ of the children's L2L (M2M: their transposes), δ = 0, 1
end
DeviceChebyshev{P,nc,X}(scales::V, t1d::A) where {P,nc,X,V,A} = DeviceChebyshev{P,nc,X,V,A}(scales, t1d)
Adapt.adapt_structure(to, far::DeviceChebyshev{P,nc,X}) where {P,nc,X} =
    DeviceChebyshev{P,nc,X}(Adapt.adapt(to, far.scales), Adapt.adapt(to, far.t1d))
# the components of the multipoles and of the locals
_cheb_nin(::DeviceChebyshev{P,nc,X}) where {P,nc,X} = nc + (X & 1)
_cheb_nout(::DeviceChebyshev{P,nc,X}) where {P,nc,X} = nc + ((X >> 1) & 1)

_device_far(ops::Vector, m::BlackBox{D,K,P}, L::Int, to, ::Val{D}, R::Type=floattype(m.kernel)) where {D,K,P} =
    DeviceChebyshev{P,ncomp(m.kernel, Val(D)),_bb_x(m)}(to(R[ops[l].extra.scale for l in 1:L]),
                                                        to(R.(bb_child_factors(P, floattype(m.kernel)))))

# the far field of leaf i at the targets xs, onto accs: its local series (`_bb_local`, as `l2t`)
@inline function _leaf_far(far::DeviceChebyshev{P,nc}, locals, i, level, centers, xs, accs, K, output, ::Val{D}, ::Val) where {P,nc,D}
    @inbounds begin
        s = far.scales[Int(level[i])]
        c0 = centers[i]
        L = view(locals, :, i)
        accs = map((acc, x) -> acc + convert(typeof(acc), _bb_local(Val(D), Val(P), Val(nc), L, (x - c0) * s, s, output)), accs, xs)
    end
    return accs
end

# a work-item per target (the evaluation at other targets, and the backends without the kernels by tiles)
@kernel function _evaluate_chebyshev_kernel!(out, @Const(oidx), @Const(targets), @Const(tnode), @Const(tskip), @Const(locals),
                                             far, @Const(level), @Const(centers), @Const(colleagues), @Const(gplo),
                                             @Const(gphi), sources, τ, sg::Int32, K, output, ::Val{D}) where {D}
    q = @index(Global, Linear)
    @inbounds begin
        x = targets[q]
        i = Int(tnode[q])
        acc = _leaf_far(far, locals, i, level, centers, (x,), (zero(eltype(out)),), K, output, Val(D), Val(1))[1]
        skip = Int(tskip[q])
        for c in 1:3^D
            node = Int(colleagues[c, i])
            node == 0 && continue
            acc = _device_near(K, sources, τ, gplo, gphi, node, x, Int(sg), skip, acc, output, 1)
        end
        out[oidx[q]] = acc
    end
end
function _launch_far!(far::DeviceChebyshev, backend, workgroupsize, out, oidx, targets, nodes, skip, sg, dev::DeviceEvaluator{D}, ds, output) where {D}
    kern = _evaluate_chebyshev_kernel!(backend, workgroupsize)
    kern(out, oidx, targets, nodes, skip, ds.locals, far, dev.level, dev.centers, dev.colleagues, dev.gplo, dev.gphi,
         ds.sources, ds.τ, Int32(sg), dev.kernel, output, Val(D); ndrange=length(targets))
    return out
end

# Multipoles of the childless nodes: a work-item per (node, row), a row being the P
# entries (b, j, r) of every component b at the slow axes' degrees r (k, or (k, l) in
# 3D), which it sums over the node's sources (`_row_add`, as the CPU's
# `accumulate_moments!`): the values along x as vectors, its own degrees of the other
# axes by the recurrence. The rows of a node are neighbouring work-items, which read
# the same source at once.
@kernel function _s2m_cheb_kernel!(M, @Const(nodes), @Const(centers), @Const(level), far::DeviceChebyshev{P,nk,X}, @Const(gplo),
                                   @Const(gphi), sources, τ, ::Val{D}) where {P,nk,X,D}
    g = @index(Global, Linear)
    @inbounds begin
        nr = Int32(P^(D - 1))
        g0 = (g - 1) % Int32
        q = Int(g0 ÷ nr) + 1
        r0 = g0 % nr                                    # the row, from 0
        k = Int(r0 % Int32(P)) + 1
        l = Int(r0 ÷ Int32(P)) + 1
        node = Int(nodes[q])
        c = centers[node]
        s = far.scales[Int(level[node])]
        nc = nk + (X & 1)                               # the multipoles' components (a stresslet's source of fluid)
        acc = _row_zeros(eltype(M), Val(P), Val(nc))
        acc = _s2m_cheb_groups(acc, sources, τ, gplo, gphi, node, c, s, k, l, Val(P), Val(D), 1)
        N = P^D
        o = Int(r0) * P
        for b in 1:nc, j in 1:P
            M[(b - 1) * N + o + j, q] = acc[b][j]
        end
    end
end
@inline function _s2m_cheb_groups(acc, sources::Tuple, τ::Tuple, gplo, gphi, node, c, s, k, l, ::Val{P}, ::Val{D}, g::Int) where {P,D}
    τg = first(τ)
    if τg !== nothing
        xs = first(sources)
        o = Val(_moment_order(eltype(τg)))
        @inbounds for j in Int(gplo[g, node]):Int(gphi[g, node])
            x̂ = (xs[j] - c) * s
            X = _cheb_vectors(Val(P), x̂[1], o)
            Y = _cheb_scalars(k, x̂[2], o)
            Z = D == 3 ? _cheb_scalars(l, x̂[D], o) : _unit_axis(x̂[1])
            acc = _row_add(acc, τg[j], s, X, Y, Z, Val(D))
        end
    end
    return _s2m_cheb_groups(acc, Base.tail(sources), Base.tail(τ), gplo, gphi, node, c, s, k, l, Val(P), Val(D), g + 1)
end
@inline _s2m_cheb_groups(acc, ::Tuple{}, ::Tuple{}, gplo, gphi, node, c, s, k, l, ::Val, ::Val, g::Int) = acc

function _device_s2m_cheb!(plan::DevicePlan{D}, ds, l::Int, backend) where {D}
    dev = plan.dev
    far = dev.far::DeviceChebyshev
    P = typeof(far).parameters[1]
    nq = length(plan.s2m_nodes[l])
    _s2m_cheb_kernel!(backend, 64)(plan.Mup[l], plan.s2m_nodes[l], dev.centers, dev.level, far, dev.gplo, dev.gphi,
                                   ds.sources, ds.τ, Val(D); ndrange=nq * P^(D - 1))
    return plan
end

# ---- the compressed translations on the device ----
#
# The multipoles of the levels compressed (M̃ = Vt·M, a GEMM), the far pairs
# translated between compressed coefficients (L̃_t += C_o·M̃_s), the sums expanded
# into the partial locals (P (+)= U·L̃, a GEMM). Two ways for the pairs:
#
# - A sibling group whose pairs are mostly of use, the children of a parent P: every
#   far pair (t, s) of P's children is a pair of children of P and of a colleague
#   Q_κ of P, so L̃[children of P] = [B_1 ⋯ B_n]·[M̃(children of Q_1); ⋯], B_κ the
#   blocks C_d between the children (d = 2·O_κ + δ_b − δ_a, zero where they are
#   neighbours). One GEMM takes a chunk of groups (`fat`: 2^D·ru × (3^D − 1)·2^D·rv),
#   from a gather of the colleagues' children's compressed multipoles (consecutive
#   nodes), its columns written into the sums of the children (consecutive too). A
#   colleague without children and a child without sources are zero blocks, a target
#   without points a product of no use: a group goes this way when the product of its
#   targets with points and its colleagues' children with sources is `_BB_GROUP_FILL`
#   of the most at least (uniform points: all; on a sphere 5% of all groups' products
#   were of use).
# - The other pairs by offset: the compressed multipoles of each offset's sources
#   gathered into a slab of `lb` columns, the products of all offsets one
#   strided-batched GEMM (C_o of each slab), and each target summing its pairs'
#   products itself (no atomics: the sums in the order of its pairs, the same
#   every run). Three launches for all offsets: as a GEMM per offset (316 in 3D),
#   with its gather and scatter, a million points on a sphere spent 12 of the
#   matvec's 17 ms launching them. The offsets in the order of their pairs' counts
#   (most first, the level's two lists together; the operators permuted alike), an
#   offset's pairs past `lb` go in further batches of the offsets that have them,
#   a prefix of that order: 1.1–1.3 times the pairs in columns on a sphere and
#   clustered, against 2.9–3.2 for every offset in every batch.
#
# A kernel whose levels share their operators (homogeneous) takes all levels at once,
# another level by level.

# (measured best within 3% at 0.25–0.4 on a million points uniform, clustered, on a sphere;
# a setting for the tests, which force the groups on)
const _BB_GROUP_FILL = Ref(0.4)
# the entries of the groups' gather and of the lists' gather and products (a batch's), at most (settings for the tests)
const _BB_GROUP_ENTRIES = Ref(1 << 25)
# the groups' operators, at most (0: an eighth of the device's memory where the backend reports it,
# `_device_memory`, and at least 2 GiB). 512 MiB left the Stokeslet at p = 8 without groups, 1.5–1.8
# times slower on a million points; no other case changed by more than 10%. The operators grow with
# the ranks squared, those of Float64 at high orders past 2 GiB (the cube's Stokeslet at p = 10 is
# 8 GB): without groups all pairs go through the lists by offset, three times slower. The CPU
# backend reports the machine's memory: with the 2 GiB floor, the Stokeslet at p = 8 in Float64
# (3.0 GB) had no groups there, and a matvec on 10⁶ points took 88–289 s at 100–200 points per
# leaf against 2.6–7.6 s with them (POCL, 16 threads; the lists' sums scan all targets per batch).
const _BB_GROUP_BYTES = Ref(0)
_device_memory(backend) = 0
_device_memory(::CPU) = Int(Sys.total_memory())
_bb_group_budget(backend) = _BB_GROUP_BYTES[] > 0 ? _BB_GROUP_BYTES[] : max(1 << 31, _device_memory(backend) ÷ 8)
const _BB_LIST_ENTRIES = Ref(1 << 25)

# the pairs of a level (merged: of all levels) by offset, those of targets with points or of those without
struct BBList{VI}
    np::Int                 # pairs
    lmax::Int               # the most pairs of an offset
    lb::Int                 # columns per offset of a batch
    kb::Vector{Int}         # per batch (pairs b·lb:(b+1)·lb−1 of each offset) its offsets, a prefix of the level's order
    off::Int                # node = off + target (level-local)
    csrc::VI                # the sources, offset-major
    cfirst::VI              # per offset its first pair there (and np + 1)
    far::VI; rank::VI       # per pair (target-major, a target's by rank) its offset and its place among the offset's (from 0)
    eptr::Vector{Int}       # per batch its entries eptr[b]+1:eptr[b+1] (host)
    etq::VI; ep0::VI; ep1::VI   # per entry its target (level-local) and its first and last pair in the batch
    counts::Vector{Int}     # per offset its pairs (host)
end

# A box code's pairs of parents (`pairs`): every far pair of children is a pair of children of P and of a colleague Q
# of P (P the target's parent), so per pair of colleagues with children L̃[children of P] += S_κ·M̃[children of Q],
# S_κ (2^D·ru × 2^D·rv) the group operator's slot κ (the blocks C_d between the children, zero where two are
# neighbours: 19 of 208 in 3D). The children of a node are consecutive, so a pair gathers one stretch of 2^D·rv and
# its product is one stretch of 2^D·ru. The pairs slot-major, the slots in the order of their pairs' counts (most
# first, the operators permuted alike): per batch (pairs b0:b0+lb−1 of each slot) a gather, one strided-batched GEMM
# of the slots that have pairs there, and per target parent the sum of its products (its slots' in order: the same
# every run). Against the sibling groups it multiplies no colleague without children, and leaves no pair to the
# lists. It needs a tree whose nodes all have sources, without ghosts: a box code's.
struct BBPairs{VI}
    np::Int                 # pairs
    lmax::Int               # the most pairs of a slot
    lb::Int                 # columns per slot of a batch
    kb::Vector{Int}         # per batch the slots with pairs there: a prefix of the order
    src::VI                 # per pair, slot-major in the order, the first child of its source parent
    first::VI               # per slot (in the order) its first pair, and np + 1
    tcf::VI                 # per target parent (one with pairs) its first child
    trank::VI               # slots × targets: the target's pair in each slot (in the order), its place there (from 0; −1: none)
    counts::Vector{Int}     # per slot (in the order) its pairs (host)
end

struct BBCompressedM2L{M,M3,V,VI}
    merged::Bool
    nb::Int                              # scalar expansions per box (4: the Stokes harmonic method's), each its own columns
    cf::VI                               # the tree's first children
    set::Vector{Int}                     # per level: its compression (0: levels 1 and 2)
    Vt::Vector{M}; U::Vector{M}          # per compression, padded to the plan's ranks rv and ru
    fat::Vector{M}                       # per compression: a group's operator (empty where its levels have none)
    stack::Vector{M3}                    # per level (merged: level 3's): the operators C_o, ru × rv × offsets, in its order
    order::Vector{VI}                    # per level (merged: level 3's): the offset of each slab
    slab::Vector{VI}                     # per level (merged: level 3's): the slab of each offset
    groups::Vector{VI}                   # per level (merged: level 3's): the parents whose children go as a group
    lists::Vector{Union{Nothing,BBList{VI}}}    # per level (merged: level 3's): the other pairs, of targets
    elists::Vector{Union{Nothing,BBList{VI}}}   # with points and without
    Mt::M; Lt::M                         # rv × nb·nodes, ru × nb·nodes: the compressed multipoles and sums, block-major
    Bg::M; Yg::M; gcap::Int              # the groups' gather and products (nb columns a group), `gcap` groups a GEMM
    G::V; Y::V                           # the lists' (or the pairs') gather and products (rv, ru × nb·lb × offsets)
    pairs::Vector{Union{Nothing,BBPairs{VI}}}   # per level (merged: level 3's): the pairs of parents, or nothing
end
_zero_gemm_outputs!(b::BBCompressedM2L) = (foreach(A -> fill!(A, zero(eltype(A))), (b.Mt, b.Lt, b.Yg, b.Y)); b)

# the compressions of the levels (merged: level 3's for all) and per level its index in them
function _bb_level_compressions(ops::Vector, L::Int, merged::Bool)
    l3 = min(3, L)
    keys = BBCompression[]
    set = zeros(Int, L)
    for l in 3:L
        c = ops[merged ? l3 : l].extra.comp
        k = findfirst(x -> x === c, keys)
        k === nothing && (push!(keys, c); k = length(keys))
        set[l] = k
    end
    isempty(keys) && push!(keys, ops[l3].extra.comp)
    return keys, set
end
# The cube and harmonic methods' translations as the black box's: their dense operators (by class with the
# classes' permutations, else one per offset) compressed on shared bases at `cut`, per width (the levels of
# a homogeneous kernel share level 3's). Where a basis keeps every dimension (the harmonic expansions, which
# do not compress), the identity and the dense operators. Not the Stokes harmonic method: its translations
# couple its four expansions through the offset.
_device_compresses(m, ::Val) = false
_device_compresses(m::BlackBox, ::Val) = _bb_compressed(m)
_device_compresses(m::CubeKernelIndependent, ::Val{3}) = true
_device_compresses(m::SphericalHarmonics{<:Laplace3D}, ::Val{3}) = true
_device_compresses(m::StokesHarmonics, ::Val{3}) = true
# a thousandth of the cube method's worst translation error at d = 0.1, from the Laplace measurements of
# docs/kifmm.md (2e-5, 1e-6, 3e-8 at p = 6, 8, 10); no finer than the device's precision resolves. (A
# hundredth, the black box's share of its own error, raised the FMM's error 1.4 times at p = 10 and 1.1 at
# p = 6 for the Stokeslet's stresslets; a thousandth left it within 10%: the cube's ranks are 95% of its
# expansion at p = 6 for the Stokeslet, 85% at p = 8 and 10 for Laplace.) In Float32 no finer than 8ε
# (1e-6), where the arithmetic sets the error: at ε the Stokeslet's ranks at p = 8 (~600) put its groups'
# operator past `_BB_GROUP_BYTES`, and the translations by offset took 99 and 277 ms on the bench's
# uniform and clustered 10⁶ points on an RTX A6000, against 38 and 95 at 8ε with the same errors; the
# Laplace kernel's ran 5–8% faster at 8ε, its errors within the Float32 spread.
_device_cut(m::CubeKernelIndependent, tol::Real, ::Type{R}) where {R} = tol > 0 ? Float64(tol) : max(2e-8 * 10^(-0.7 * (m.p - 6)), 8 * Float64(eps(R)))
_device_cut(m::Union{SphericalHarmonics,StokesHarmonics}, tol::Real, ::Type{R}) where {R} = tol > 0 ? Float64(tol) : Float64(eps(R))
function _method_compression(m::CubeKernelIndependent{D}, ops, cut::Float64) where {D}
    K = m.kernel; e = ops.extra; w = ops.width
    if covariant(K)
        sc, A = class_operators(K, e.small, e.embed, w, e.p)
        return _bb_full(_bb_compress(A, sc, cut, NaN, length(sc.class)), A, sc)
    end
    A = [_cube_m2l_matrix(K, e, w, o) for o in far_offsets(Val(D))]
    return _bb_full(_bb_compress(A, nothing, cut, NaN, length(A)), A, nothing)
end
function _method_compression(m::Union{SphericalHarmonics,StokesHarmonics}, ops, cut::Float64)
    e = ops.extra
    A = [r isa LowRankM2L ? r.U * r.Vt : Matrix(r.A) for r in e.reps]
    return _bb_full(_bb_compress(A, e.sc, cut, NaN, length(e.sc.class)), A, e.sc)
end
# a compression that kept every dimension: the identity bases and the dense operators
function _bb_full(c::BBCompression{T}, A, sc) where {T}
    N1, N2 = size(A[1])
    (size(c.U, 2) == N1 && size(c.Vt, 1) == N2) || return c
    C = Array{T,3}(undef, N1, N2, size(c.C, 3))
    for f in axes(C, 3)
        C[:, :, f] = _bb_dense(A, sc, f)
    end
    return BBCompression{T}(Matrix{T}(I, N1, N1), Matrix{T}(I, N2, N2), C, c.tol, c.interp)
end
# per level its compression (merged or homogeneous: level 3's), from the cache
function _device_compressions(m, ops::Vector, L::Int, perlevel::Bool, cut::Float64, cache)
    l3 = min(3, L)
    comp(l) = _device_memo(() -> _method_compression(m, ops[l], cut), cache, (:m2l_comp, Float64(ops[l].width), cut))
    keys = BBCompression[]
    set = zeros(Int, L)
    for l in 3:L
        c = comp(perlevel ? l : l3)
        k = findfirst(x -> x === c, keys)
        k === nothing && (push!(keys, c); k = length(keys))
        set[l] = k
    end
    isempty(keys) && push!(keys, comp(l3))
    return keys, set
end

# the largest ranks of the compressions (the bases and operators of a lower rank padded with zeros)
_bb_ranks(keys) = (maximum(c -> size(c.U, 2), keys), maximum(c -> size(c.Vt, 1), keys))

# the operators C_o of the far offsets of a compression, ru × rv × offsets
function _bb_offset_stack(comp::BBCompression, ::Type{TO}, ru::Int, rv::Int) where {TO}
    A = zeros(TO, ru, rv, size(comp.C, 3))
    A[1:size(comp.C, 1), 1:size(comp.C, 2), :] .= comp.C
    return A
end
# a group's operator: block (a, (κ, b)) is C_d, d = 2·O_κ + δ_b − δ_a, in blocks of ru × rv
function _bb_group_operator(comp::BBCompression, ::Val{D}, ::Type{TO}, ru::Int, rv::Int) where {D,TO}
    su, sv = size(comp.C, 1), size(comp.C, 2)
    chs = child_offsets(Val(D)); nch = length(chs)
    cols = colleague_offsets(Val(D)); self = self_colleague_slot(Val(D))
    fidx = Dict(o => f for (f, o) in enumerate(far_offsets(Val(D))))
    B = zeros(TO, nch * ru, (length(cols) - 1) * nch * rv)
    κ = 0
    for k in eachindex(cols)
        k == self && continue
        κ += 1
        O = SVector{D,Int}(cols[k])
        for a in 1:nch, b in 1:nch
            d = 2 * O + SVector{D,Int}(chs[b]) - SVector{D,Int}(chs[a])
            is_far_offset(d) || continue
            c0 = (κ - 1) * nch * rv + (b - 1) * rv
            B[(a-1)*ru+1:(a-1)*ru+su, c0+1:c0+sv] .= view(comp.C, :, :, fidx[d])
        end
    end
    return B
end

# per parent P (lo + q − 1): whether its children go as a group (`_BB_GROUP_FILL`), from `_block_flags!`'s counts
@kernel function _bb_group_flags!(flag, @Const(col), @Const(bflag), lo::Int32, self::Int32, need::Int32)
    q = @index(Global, Linear)
    @inbounds begin
        P = Int(lo) + q - 1
        t = Int32(bflag[1, P])
        s = Int32(0)
        if t != 0
            for k in 1:size(col, 1)
                k == Int(self) && continue
                Q = Int(col[k, P])
                Q == 0 || (s += Int32(bflag[2, Q]))
            end
        end
        flag[q] = UInt8(t * s >= need)
    end
end

# The pairs by offset of the targets lo:lo+nl−1 (`sel` 1: with points, 2: without; `_pair_count!`), but those of
# the groups (`bl`, `_by_parents`): placed offset-major by a counting sort over blocks of `_BB_SORT_BLOCK` targets
# (a block's counts per offset, their offset-major scan, each block placing its pairs in order), so that an
# offset's pairs keep the targets' order; nothing without pairs.
const _BB_SORT_BLOCK = 64
@kernel function _bb_block_count!(bcnt, @Const(far), @Const(ptr), nl::Int32)
    b = @index(Global, Linear)
    @inbounds begin
        for c in 1:size(bcnt, 2)
            bcnt[b, c] = Int32(0)
        end
        for q in (b - 1) * _BB_SORT_BLOCK + 1:min(b * _BB_SORT_BLOCK, Int(nl))
            for p in ptr[q]:ptr[q+1]-Int32(1)
                bcnt[b, far[p]] += Int32(1)
            end
        end
    end
end
@kernel function _bb_block_place!(csrc, rank, cursor, @Const(bstart), @Const(src), @Const(far), @Const(ptr), nl::Int32)
    b = @index(Global, Linear)
    @inbounds for q in (b - 1) * _BB_SORT_BLOCK + 1:min(b * _BB_SORT_BLOCK, Int(nl))
        for p in ptr[q]:ptr[q+1]-Int32(1)
            c = far[p]
            pos = cursor[b, c] + Int32(1)
            cursor[b, c] = pos
            csrc[pos] = src[p]
            rank[p] = pos - Int32(1) - bstart[1, c]
        end
    end
end
# The lists' sums go batch by batch over the targets with pairs in the batch only (scanning all targets with
# pairs in each batch made the sums 113 of 138 s of a Stokes matvec at p = 8 with 542 batches, POCL): a
# target's pairs sorted by their place among their offset's (`rank`), so that those of a batch are consecutive,
# each run an entry (the target, its first and last pair), the entries placed batch-major by the counting sort
# over blocks of targets.
@kernel function _bb_rank_sort!(far, rank, @Const(ptr))
    q = @index(Global, Linear)
    @inbounds begin
        p0 = Int(ptr[q]); p1 = Int(ptr[q+1]) - 1
        for i in p0+1:p1                                   # insertion sort: a target has at most 6^D − 3^D pairs
            r = rank[i]; f = far[i]
            j = i - 1
            while j >= p0 && rank[j] > r
                rank[j+1] = rank[j]; far[j+1] = far[j]
                j -= 1
            end
            rank[j+1] = r; far[j+1] = f
        end
    end
end
@kernel function _bb_entry_count!(bcnt, @Const(rank), @Const(ptr), nl::Int32, lb::Int32)
    b = @index(Global, Linear)
    @inbounds begin
        for c in 1:size(bcnt, 2)
            bcnt[b, c] = Int32(0)
        end
        for q in (b - 1) * _BB_SORT_BLOCK + 1:min(b * _BB_SORT_BLOCK, Int(nl))
            prev = Int32(-1)
            for p in ptr[q]:ptr[q+1]-Int32(1)
                t = rank[p] ÷ lb
                if t != prev
                    bcnt[b, t+1] += Int32(1)
                    prev = t
                end
            end
        end
    end
end
@kernel function _bb_entry_place!(etq, ep0, ep1, cursor, @Const(rank), @Const(ptr), nl::Int32, lb::Int32)
    b = @index(Global, Linear)
    @inbounds for q in (b - 1) * _BB_SORT_BLOCK + 1:min(b * _BB_SORT_BLOCK, Int(nl))
        p = ptr[q]
        pe = ptr[q+1] - Int32(1)
        while p <= pe
            t = rank[p] ÷ lb
            s = p
            while p < pe && rank[p+1] ÷ lb == t
                p += Int32(1)
            end
            pos = cursor[b, t+1] + Int32(1)
            cursor[b, t+1] = pos
            etq[pos] = Int32(q); ep0[pos] = s; ep1[pos] = p
            p += Int32(1)
        end
    end
end
# the entries of the list's pairs (far, rank: sorted in place) in batches of lb: per batch its entries
# eptr[b]+1:eptr[b+1] (host)
function _bb_entries!(far, rank, ptr, nl::Int, lmax::Int, lb::Int)
    backend = get_backend(far)
    _bb_rank_sort!(backend, 64)(far, rank, ptr; ndrange=nl)
    nbt = cld(lmax, lb)
    nbk = cld(nl, _BB_SORT_BLOCK)
    bcnt = similar(far, nbk, nbt)
    _bb_entry_count!(backend, 64)(bcnt, rank, ptr, Int32(nl), Int32(lb); ndrange=nbk)
    bstart = similar(bcnt)
    _exclusive_scan!(vec(bstart), vec(bcnt))
    ne = _last_entry(vec(bstart)) + _last_entry(vec(bcnt))
    etq = similar(far, ne); ep0 = similar(far, ne); ep1 = similar(far, ne)
    _bb_entry_place!(backend, 64)(etq, ep0, ep1, copy(bstart), rank, ptr, Int32(nl), Int32(lb); ndrange=nbk)
    eptr = vcat(Int.(Array(bstart[1, :])), ne)
    return eptr, etq, ep0, ep1
end
function _bb_list(dt::DeviceTree{D}, lo::Int, nl::Int, far_index, nfar::Int, bl, sel::Int, cap::Int) where {D}
    nl <= 0 && return nothing
    backend = get_backend(dt.parent)
    cnt = similar(dt.parent, nl)
    _pair_count!(backend, 256)(cnt, dt.cell, dt.parent, dt.child_first, dt.colleagues, dt.ghost, dt.has_source, bl, Int32(1),
                               Int32(lo), Int32(sel), Val(D); ndrange=nl)
    ptr, np = _pair_offsets(cnt)
    np == 0 && return nothing
    src = similar(cnt, np); far = similar(cnt, np)
    _pair_fill!(backend, 256)(src, far, ptr, dt.cell, dt.parent, dt.child_first, dt.colleagues, dt.ghost, dt.has_source, bl,
                              Int32(1), far_index, Int32(lo), Int32(sel), Val(D); ndrange=nl)
    nb = cld(nl, _BB_SORT_BLOCK)
    bcnt = similar(cnt, nb, nfar)
    _bb_block_count!(backend, 64)(bcnt, far, ptr, Int32(nl); ndrange=nb)
    bstart = similar(bcnt)
    _exclusive_scan!(vec(bstart), vec(bcnt))
    csrc = similar(cnt, np); rank = similar(cnt, np)
    _bb_block_place!(backend, 64)(csrc, rank, copy(bstart), bstart, src, far, ptr, Int32(nl); ndrange=nb)
    cf = vcat(Int32.(Array(bstart[1, :])) .+ Int32(1), Int32(np + 1))
    lmax = Int(maximum(diff(cf)))
    lb = min(_pad_cols(lmax), cap >= 16 ? prevpow(2, cap) : max(1, cap))
    eptr, etq, ep0, ep1 = _bb_entries!(far, rank, ptr, nl, lmax, lb)
    up(x) = (y = similar(cnt, length(x)); copyto!(y, x); y)
    return BBList(np, lmax, lb, Int[], lo - 1, csrc, up(cf), far, rank, eptr, etq, ep0, ep1, Int.(diff(cf)))
end
# the batches of a list in the level's order of the offsets (`slab`, host): per batch the last slab with pairs there
function _bb_batches(li::BBList, slab::Vector{Int})
    kb = [maximum((slab[c] for c in eachindex(li.counts) if li.counts[c] > b0); init=0) for b0 in 0:li.lb:li.lmax-1]
    return BBList(li.np, li.lmax, li.lb, kb, li.off, li.csrc, li.cfirst, li.far, li.rank, li.eptr, li.etq, li.ep0, li.ep1,
                  li.counts)
end

# The pairs of the parents p0:p0+np−1 with children and their colleagues with children (`BBPairs`), and the order of
# the slots (host-built, from the tree's colleagues and first children); nothing without pairs. `cap`: the most
# pairs of a slot in a batch.
# The pairs of a slot in a batch: as many as the most of a slot, within `cap` (`_BB_LIST_ENTRIES`), past 128 a multiple
# of 128. A batch reads every slot's operator (the Stokeslet's at p = 8 in Float32: 160 MB of 26 slots), so batches
# are few and wide: on an RTX A6000 1024 pairs a slot took "many 1e-4" in 3.9 ms, 128 in 6.8. But cuBLAS's tiles
# are 128 wide: "two 1e-5" (at most 140 a slot) took 1.11 ms in one batch of 144, 0.87 in two of 128 (the second of
# the slots past 128). One GEMM per slot, each of its own pairs, was no faster on large trees and 3 times slower on
# small ones. (`_BB_PAIR_LB`: a setting for the tests and benches.)
const _BB_PAIR_LB = Ref(0)
_bb_pair_width(lmax::Int, cap::Int) = _BB_PAIR_LB[] > 0 ? _BB_PAIR_LB[] :
    lmax <= 128 ? min(_pad_cols(lmax), cap >= 16 ? prevpow(2, cap) : max(1, cap)) :
    cap >= 128 ? min(128 * (lmax ÷ 128), prevpow(2, cap)) : cap >= 16 ? prevpow(2, cap) : max(1, cap)
# The pairs of parents go where their slots have 16 pairs each on average (`_BB_PAIR_MIN`, a setting for the tests): a
# box code of 120 leaves ("paper", 4 a slot) took 0.18 ms in its translations by pairs on an RTX A6000, against 0.12
# by the lists (whose operators of a child pair take a fifth of the bytes), and 0.41 against 0.22 on an H100 in
# Float64; at 18 a slot ("paper 1e-9" on the H100) the pairs won, 1.16 against 1.45 ms.
const _BB_PAIR_MIN = Ref(16)      # the pairs of a slot in a batch (0: as many as the most of a slot, within `cap`)
function _bb_pairs(dt::DeviceTree{D}, p0::Int, np::Int, cap::Int) where {D}
    np <= 0 && return nothing, Int[]
    col = Array(dt.colleagues); cf = Array(dt.child_first)
    self = self_colleague_slot(Val(D)); nslot = 3^D - 1
    srcs = [Int32[] for _ in 1:nslot]; tgts = [Int[] for _ in 1:nslot]
    tcf = Int32[]
    for P in p0:p0+np-1
        cf[P] == 0 && continue
        t = length(tcf) + 1
        κ = 0; has = false
        for k in axes(col, 1)
            k == self && continue
            κ += 1
            Q = Int(col[k, P])
            (Q == 0 || cf[Q] == 0) && continue
            push!(srcs[κ], cf[Q]); push!(tgts[κ], t); has = true
        end
        has && push!(tcf, cf[P])
    end
    counts = length.(srcs)
    npairs = sum(counts)
    npairs == 0 && return nothing, Int[]
    ord = sortperm(counts; rev=true)                        # (stable)
    trank = fill(Int32(-1), nslot, length(tcf))
    for (j, κ) in enumerate(ord), (r, t) in enumerate(tgts[κ])
        trank[j, t] = Int32(r - 1)
    end
    lmax = counts[ord[1]]
    lb = _bb_pair_width(lmax, cap)
    kb = [count(>(b0), counts) for b0 in 0:lb:lmax-1]
    up(x) = (y = similar(dt.parent, length(x)); copyto!(y, Int32.(x)); y)
    first = cumsum(vcat(1, counts[ord]))
    return BBPairs(npairs, lmax, lb, kb, up(reduce(vcat, srcs[ord])), up(first), up(tcf), up(vec(trank)), counts[ord]), ord
end
# the operators of the slots of a compression in the order `ord`: the group operator's slots, 2^D·ru × 2^D·rv each
function _bb_pair_stack(comp::BBCompression, ::Val{D}, ::Type{TO}, ru::Int, rv::Int, ord::Vector{Int}) where {D,TO}
    nch = 1 << D
    B = reshape(_bb_group_operator(comp, Val(D), TO, ru, rv), nch * ru, nch * rv, 3^D - 1)
    return B[:, :, ord]
end

# the compressed translations of a plan: its bases and operators on the device, the groups (with `groups`) and
# the lists of the other pairs, by level or merged; with `pairs` (a box code's tree, nb = 1) the pairs of parents
# instead (`BBPairs`), where their operators fit (`_bb_group_budget`)
function _bb_compressed_m2l(dt::DeviceTree{D}, keys::Vector, set::Vector{Int}, merged::Bool, to, ::Type{TO}, cache;
                            groups::Bool=true, nb::Int=1, pairs::Bool=false) where {D,TO}
    L = nlevels(dt)
    n = nnodes(dt)
    nch = 1 << D
    ru, rv = _bb_ranks(keys)
    N1, N2 = size(keys[1].U, 1), size(keys[1].Vt, 2)        # the partial locals', the multipoles' lengths
    nfar = length(far_offsets(Val(D)))
    nslot = 3^D - 1
    K = nslot * nch * rv
    padv(c) = (A = zeros(TO, rv, N2); A[1:size(c.Vt, 1), :] .= c.Vt; A)
    padu(c) = (A = zeros(TO, N1, ru); A[:, 1:size(c.U, 2)] .= c.U; A)
    wkey(c) = (objectid(c), ru, rv)
    Vt = [_device_memo(() -> to(padv(c)), cache, (:bb_vt, wkey(c), to, TO)) for c in keys]
    U = [_device_memo(() -> to(padu(c)), cache, (:bb_u, wkey(c), to, TO)) for c in keys]
    proto = to(zeros(TO, 1, 1))
    mk(r, c) = fill!(similar(proto, r, c), zero(TO))
    VI = typeof(to(Int32[]))
    lo = [first(dt.level_range[l]) for l in 1:L]
    nl = [length(dt.level_range[l]) for l in 1:L]
    parts = [l for l in 3:L if !merged || l == 3]
    M3 = typeof(to(zeros(TO, 1, 1, 1)))
    # the pairs of parents: of all levels' parents (merged) or each level's, where every compression's operators fit and
    # every level's slots have `_BB_PAIR_MIN` pairs on average
    built = nothing
    if pairs && nb == 1 && L >= 3 && !isempty(parts) &&
       length(unique(set[parts])) * nch * ru * K * sizeof(TO) <= _bb_group_budget(get_backend(proto))
        cap = _BB_LIST_ENTRIES[] ÷ (nslot * nch * (ru + rv))
        built = [(l, _bb_pairs(dt, lo[l-1], merged ? n - lo[l-1] + 1 : nl[l-1], cap)...) for l in parts]
        all(pr === nothing || pr.np >= _BB_PAIR_MIN[] * nslot for (_, pr, _) in built) || (built = nothing)
    end
    if built !== nothing
        prs = Union{Nothing,BBPairs{VI}}[nothing for _ in 1:L]
        pstack = M3[to(zeros(TO, 0, 0, 0)) for _ in 1:L]
        gmax = ymax = 1
        for (l, pr, ord) in built
            pr === nothing && continue
            prs[l] = pr
            pstack[l] = to(_bb_pair_stack(keys[set[l]], Val(D), TO, ru, rv, ord))
            gmax = max(gmax, nch * rv * pr.lb * pr.kb[1]); ymax = max(ymax, nch * ru * pr.lb * pr.kb[1])
        end
        none() = [similar(dt.parent, 0) for _ in 1:L]
        nolist() = Union{Nothing,BBList{VI}}[nothing for _ in 1:L]
        return BBCompressedM2L(merged, nb, dt.child_first, set, Vt, U, [similar(proto, 0, 0) for _ in keys], pstack, none(),
                               none(), none(), nolist(), nolist(), mk(rv, nb * n), mk(ru, nb * n), mk(1, 1), mk(1, 1), 1,
                               vec(mk(gmax, 1)), vec(mk(ymax, 1)), prs)
    end
    # the groups: all levels' parents (merged) or each level's
    groups = groups && L >= 3
    grp = [similar(dt.parent, 0) for _ in 1:L]
    bl = fill!(similar(dt.ghost, UInt8, 2, n), 0x00)        # the lists' exclusions: the groups' parents
    keep = falses(length(keys))
    if groups
        bflag = similar(dt.ghost, UInt8, 2, n)
        _block_flags!(get_backend(bflag), 256)(bflag, dt.child_first, dt.ghost, dt.has_source, Val(D); ndrange=n)
        need = max(1, ceil(Int, _BB_GROUP_FILL[] * nch^2 * nslot))
        sels = Dict{Int,Vector{Int}}()
        for l in parts
            p0 = lo[l-1]
            np = merged ? n - p0 + 1 : nl[l-1]
            flag = similar(dt.ghost, UInt8, np)
            _bb_group_flags!(get_backend(flag), 256)(flag, dt.colleagues, bflag, Int32(p0), Int32(self_colleague_slot(Val(D))),
                                                     Int32(need); ndrange=np)
            sels[l] = findall(!iszero, Array(flag)) .+ (p0 - 1)
        end
        # an operator for each compression whose levels have groups, at most 2^29 bytes of them: those of
        # the most groups first (a kernel of many levels' operators, complex, keeps its busiest levels')
        ngk = zeros(Int, length(keys))
        for l in parts
            ngk[set[l]] += length(sels[l])
        end
        budget = _bb_group_budget(get_backend(proto))
        for k in sortperm(ngk; rev=true)
            (ngk[k] > 0 && budget >= nch * ru * K * sizeof(TO)) || break
            keep[k] = true
            budget -= nch * ru * K * sizeof(TO)
        end
        hbl = zeros(UInt8, 2, n); hbl[2, :] .= 0x01
        for l in parts
            keep[set[l]] || continue
            sel = sels[l]
            hbl[1, sel] .= 0x01
            g = similar(dt.parent, length(sel)); copyto!(g, Int32.(sel)); grp[l] = g
        end
        copyto!(bl, hbl)
        groups = any(keep)
    end
    fat = [keep[k] ? _device_memo(() -> to(_bb_group_operator(c, Val(D), TO, ru, rv)), cache, (:bb_group, wkey(c), to, TO)) :
           similar(proto, 0, 0) for (k, c) in enumerate(keys)]
    far_index = to(Int32.(far_index_table(Val(D))))
    cap = _BB_LIST_ENTRIES[] ÷ (nfar * (ru + rv) * nb)        # pairs per offset of a batch
    lists = Union{Nothing,BBList{VI}}[nothing for _ in 1:L]
    elists = Union{Nothing,BBList{VI}}[nothing for _ in 1:L]
    stack = M3[to(zeros(TO, 0, 0, 0)) for _ in 1:L]
    order = [similar(dt.parent, 0) for _ in 1:L]; slab = [similar(dt.parent, 0) for _ in 1:L]
    for l in parts
        nt = merged ? n - lo[l] + 1 : nl[l]
        li = _bb_list(dt, lo[l], nt, far_index, nfar, bl, 1, cap)
        le = _bb_list(dt, lo[l], nt, far_index, nfar, bl, 2, cap)
        tot = zeros(Int, nfar)
        for x in (li, le)
            x === nothing || (tot .+= x.counts)
        end
        ord = sortperm(tot; rev=true)                      # the level's order of the offsets (stable)
        sl = invperm(ord)
        lists[l] = li === nothing ? nothing : _bb_batches(li, sl)
        elists[l] = le === nothing ? nothing : _bb_batches(le, sl)
        od = similar(dt.parent, nfar); copyto!(od, Int32.(ord)); order[l] = od
        sd = similar(dt.parent, nfar); copyto!(sd, Int32.(sl)); slab[l] = sd
        st = _device_memo(() -> to(_bb_offset_stack(keys[set[l]], TO, ru, rv)), cache, (:bb_stack, wkey(keys[set[l]]), to, TO))
        stack[l] = st[:, :, ord]
    end
    ng = maximum(length, grp; init=0)
    gcap = max(1, min(ng, _BB_GROUP_ENTRIES[] ÷ (K * nb)))
    lbs = [li.lb for li in Iterators.flatten((lists, elists)) if li !== nothing]
    lb = maximum(lbs; init=1)
    return BBCompressedM2L(merged, nb, dt.child_first, set, Vt, U, fat, stack, order, slab, grp, lists, elists, mk(rv, nb * n),
                           mk(ru, nb * n), mk(groups ? K : 1, groups ? nb * gcap : 1), mk(groups ? nch * ru : 1, groups ? nb * gcap : 1),
                           gcap, vec(mk(rv * lb * nfar * nb, 1)), vec(mk(ru * lb * nfar * nb, 1)),
                           Union{Nothing,BBPairs{VI}}[nothing for _ in 1:L])
end

# gather the compressed multipoles of the colleagues' children of the groups g1:g1+nc−1 (parents grp), each
# slot's block scaled by the targets' level's scale (a zero block for a colleague without children); with nb
# blocks a box, column (a − 1)·nc + j the group j's block a. The Stokes harmonic method's coupling Ψ̂ += o·Φ̂
# (o = s − t, of the pair's centers in the scaled units of the level) splits at the parent P, o = (s − P) −
# (t − P): Ψ_s + (s − P)·Φ_s here, − (t − P)·Φ̂_t at the store (`_bb_group_store!`)
@kernel function _bb_group_gather!(Bg, @Const(Mt), @Const(grp), @Const(cf), @Const(col), @Const(level), @Const(scale),
                                   g1::Int, self::Int32, ::Val{nch}, ::Val{nb}, nc::Int, @Const(centers), @Const(cscale),
                                   tl::ColumnTiles) where {nch,nb}
    jj, i0 = _tile_start(@index(Group, Linear), @index(Local, Linear), tl)
    @inbounds begin
        rv = size(Mt, 1)
        n = size(Mt, 2) ÷ nb
        blk = nch * rv
        for _ in 1:Int(tl.K)
            jj > tl.ncol && break
            a = 1 + (jj > nc) + (jj > 2nc) + (jj > 3nc)            # the block (nb ≤ 4), without a division
            j = jj - (a - 1) * nc
            P = Int(grp[g1+j-1])
            s = scale[Int(level[Int(cf[P])])]
            κ = 0
            for k in 1:size(col, 1)
                k == Int(self) && continue
                Q = Int(col[k, P])
                q0 = Q == 0 ? 0 : Int(cf[Q])
                o = κ * blk
                m0 = ((a - 1) * n + q0 - 1) * rv
                i = i0
                while i <= blk
                    v = q0 == 0 ? zero(eltype(Bg)) : Mt[m0+i]
                    if nb == 4 && a == 4 && q0 != 0
                        c = Int((Int32(i) - Int32(1)) ÷ Int32(rv))     # the child of Q
                        d = (centers[q0+c] - centers[P]) * cscale[Int(level[q0])]
                        v += d[1] * Mt[m0+i-3n*rv] + d[2] * Mt[m0+i-2n*rv] + d[3] * Mt[m0+i-n*rv]
                    end
                    Bg[o+i, jj] = s * v
                    i += Int(tl.rs)
                end
                κ += 1
            end
            jj += Int(tl.cpg)
        end
    end
end
# the groups' products into the sums of their children (written: no other pair has them as targets); with the
# Stokes coupling's − (t − P)·Φ̂_t of the groups' pairs (`_bb_group_gather!`)
@kernel function _bb_group_store!(Lt, @Const(Yg), @Const(grp), @Const(cf), g1::Int, ::Val{nb}, nc::Int, @Const(centers),
                                  @Const(cscale), @Const(level), tl::ColumnTiles) where {nb}
    jj, i0 = _tile_start(@index(Group, Linear), @index(Local, Linear), tl)
    @inbounds begin
        n = size(Yg, 1)
        ru = size(Lt, 1)
        nn = size(Lt, 2) ÷ nb
        for _ in 1:Int(tl.K)
            jj > tl.ncol && break
            a = 1 + (jj > nc) + (jj > 2nc) + (jj > 3nc)
            j = jj - (a - 1) * nc
            P = Int(grp[g1+j-1])
            c0 = Int(cf[P])
            o = ((a - 1) * nn + c0 - 1) * ru
            i = i0
            while i <= n
                v = Yg[i, jj]
                if nb == 4 && a == 4
                    c = Int((Int32(i) - Int32(1)) ÷ Int32(ru))
                    d = (centers[c0+c] - centers[P]) * cscale[Int(level[c0])]
                    v -= d[1] * Yg[i, j] + d[2] * Yg[i, nc+j] + d[3] * Yg[i, 2nc+j]
                end
                Lt[o+i] = v
                i += Int(tl.rs)
            end
            jj += Int(tl.cpg)
        end
    end
end
# G[:, a·lb + j, k] = block a + 1 of M̃ of the pair b0 + j of the offset of slab k (zero past its pairs): a
# workgroup per column; the Stokes coupling Ψ + o·Φ with the slab's offset o
@kernel function _bb_list_gather!(G, @Const(Mt), @Const(csrc), @Const(cfirst), @Const(order), b0::Int32, lb::Int32,
                                  ::Val{nb}, @Const(offs)) where {nb}
    g = @index(Group, Linear) % Int32 - Int32(1)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        rv = size(Mt, 1)
        n = size(Mt, 2) ÷ nb
        k = g ÷ (Int32(nb) * lb)
        r = g - k * Int32(nb) * lb
        a = r ÷ lb
        c = order[k+Int32(1)]
        pos = cfirst[c] + b0 + (r - a * lb)
        s = pos < cfirst[c+Int32(1)] ? Int(csrc[pos]) : 0
        o = Int(g) * rv
        m0 = (Int(a) * n + s - 1) * rv
        w = offs[Int(c)]
        i = l
        while i <= rv
            v = s == 0 ? zero(eltype(G)) : Mt[m0+i]
            if nb == 4 && a == Int32(3) && s != 0
                v += w[1] * Mt[m0+i-3n*rv] + w[2] * Mt[m0+i-2n*rv] + w[3] * Mt[m0+i-n*rv]
            end
            G[o+i] = v
            i += gs
        end
    end
end
# L̃_t += scale·Σ (the products of t's pairs in the batch b0:b0+lb−1, in their order): a workgroup per entry of the
# batch (a target with pairs there, `_bb_entries!`), from its e0 + 1
@kernel function _bb_list_sum!(Lt, @Const(Y), @Const(etq), @Const(ep0), @Const(ep1), @Const(far), @Const(slab), @Const(rank),
                               @Const(level), @Const(scale), off::Int, e0::Int, b0::Int32, lb::Int32)
    k = @index(Group, Linear)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        ru = size(Lt, 1)
        e = e0 + k
        node = off + Int(etq[e])
        sc = scale[Int(level[node])]
        p0 = Int(ep0[e]); p1 = Int(ep1[e])
        nb = size(Lt, 2) ÷ length(level)
        for a in 0:nb-1
            i = l
            while i <= ru
                acc = zero(eltype(Lt))
                for p in p0:p1
                    acc += Y[i + (((Int(slab[Int(far[p])]) - 1) * nb + a) * Int(lb) + Int(rank[p] - b0)) * ru]
                end
                Lt[i, a*length(level)+node] += sc * acc
                i += gs
            end
        end
    end
end
# the pairs b0:b0+lb−1 of each slot of a batch: the compressed multipoles of their sources' children (a workgroup
# per column; zero past a slot's pairs)
@kernel function _bb_pair_gather!(G, @Const(Mt), @Const(src), @Const(first), b0::Int32, lb::Int32, ::Val{nch}) where {nch}
    g = @index(Group, Linear) % Int32 - Int32(1)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        rv = size(Mt, 1)
        blk = nch * rv
        j = g ÷ lb
        pos = first[j+Int32(1)] + b0 + (g - j * lb)
        s = pos < first[j+Int32(2)] ? Int(src[pos]) : 0
        o = Int(g) * blk
        m0 = (s - 1) * rv
        i = l
        while i <= blk
            G[o+i] = s == 0 ? zero(eltype(G)) : Mt[m0+i]
            i += gs
        end
    end
end
# L̃[children of P] += scale·Σ (the products of P's pairs in the batch, its slots' in order): a workgroup per target
@kernel function _bb_pair_sum!(Lt, @Const(Y), @Const(tcf), @Const(trank), @Const(level), @Const(scale), kb::Int32, b0::Int32,
                               lb::Int32, ::Val{nch}, ::Val{nslot}) where {nch,nslot}
    t = @index(Group, Linear)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        ru = size(Lt, 1)
        blk = nch * ru
        c0 = Int(tcf[t])
        sc = scale[Int(level[c0])]
        r0 = (t - 1) * nslot
        i = l
        while i <= blk
            acc = zero(eltype(Lt))
            for j in 1:Int(kb)
                r = trank[r0+j]
                (r >= b0 && r < b0 + lb) || continue
                acc += Y[i+((j-1)*Int(lb)+Int(r - b0))*blk]
            end
            Lt[(c0-1)*ru+i] += sc * acc
            i += gs
        end
    end
end
# the translations of the pairs of parents of level l (merged: of all levels), batch by batch
function _bb_pairs!(b::BBCompressedM2L, pr::BBPairs, l::Int, plan::DevicePlan{D}, backend) where {D}
    nch = 1 << D
    rv, ru = size(b.Mt, 1), size(b.Lt, 1)
    lb = pr.lb
    st = b.stack[l]
    gv = clamp(32 * cld(nch * rv, 32), 32, 256)
    gu = clamp(32 * cld(nch * ru, 32), 32, 256)
    nt = length(pr.tcf)
    for (ib, b0) in enumerate(0:lb:pr.lmax-1)
        k = pr.kb[ib]
        k == 0 && continue
        G = reshape(view(b.G, 1:nch*rv*lb*k), nch * rv, lb, k)
        Y = reshape(view(b.Y, 1:nch*ru*lb*k), nch * ru, lb, k)
        A = reshape(view(vec(st), 1:nch*ru*nch*rv*k), nch * ru, nch * rv, k)
        _bb_pair_gather!(backend, gv)(b.G, b.Mt, pr.src, pr.first, Int32(b0), Int32(lb), Val(nch); ndrange=gv * lb * k)
        _batched_mul!(Y, A, G)
        _bb_pair_sum!(backend, gu)(b.Lt, b.Y, pr.tcf, pr.trank, plan.dev.level, plan.m2l_scale, Int32(k), Int32(b0), Int32(lb),
                                   Val(nch), Val(3^D - 1); ndrange=gu * nt)
    end
    return b
end
# the sums of batch ib (its pairs b0:b0+lb−1 of each offset) into the compressed locals
function _bb_list_batch_sum!(b::BBCompressedM2L, li::BBList, l::Int, plan::DevicePlan, backend, ib::Int)
    e0 = li.eptr[ib]; ne = li.eptr[ib+1] - e0
    ne == 0 && return b
    ru = size(b.Lt, 1)
    gu = clamp(32 * cld(ru, 32), 32, 256)
    _bb_list_sum!(backend, gu)(b.Lt, b.Y, li.etq, li.ep0, li.ep1, li.far, b.slab[l], li.rank, plan.dev.level, plan.m2l_scale, li.off,
                               e0, Int32((ib - 1) * li.lb), Int32(li.lb); ndrange=gu * ne)
    return b
end

# the nodes and the compression of the translations of level l (merged: those of all levels, at l = 3)
function _bb_m2l_range(b::BBCompressedM2L, plan::DevicePlan, l::Int)
    (plan.nlevels < 3 || b.set[l] == 0 || (b.merged && l != 3)) && return nothing
    lo = plan.lo[l]
    hi = b.merged ? size(plan.multipoles, 2) : lo + plan.nl[l] - 1
    return lo, hi, b.set[l]
end
# compress the multipoles, zero the sums, translate the groups (the lists and the expansion: `_m2l_finish!`)
function _block_m2l!(b::BBCompressedM2L, plan::DevicePlan{D}, backend, l::Int) where {D}
    r = _bb_m2l_range(b, plan, l)
    r === nothing && return plan
    lo, hi, s = r
    n = size(plan.multipoles, 2)
    if b.nb == 1
        _gemm!(view(b.Mt, :, lo:hi), b.Vt[s], view(plan.multipoles, :, lo:hi))
        fill!(view(b.Lt, :, lo:hi), zero(eltype(b.Lt)))
    else                                    # block by block into the block-major columns
        N2 = size(b.Vt[s], 2)
        for a in 1:b.nb
            _gemm!(view(b.Mt, :, (a-1)*n+lo:(a-1)*n+hi), b.Vt[s], view(plan.multipoles, (a-1)*N2+1:a*N2, lo:hi))
            fill!(view(b.Lt, :, (a-1)*n+lo:(a-1)*n+hi), zero(eltype(b.Lt)))
        end
    end
    b.pairs[l] === nothing || _bb_pairs!(b, b.pairs[l], l, plan, backend)
    grp = b.groups[l]
    ng = length(grp)
    ng == 0 && return plan
    nch = 1 << D
    self = Int32(self_colleague_slot(Val(D)))
    dev = plan.dev
    csc = _coupling_scales(dev.far, dev.level)
    for g0 in 1:b.gcap:ng
        nc = min(b.gcap, ng - g0 + 1)
        tl, gs, nr = _column_tiles(nch * size(b.Mt, 1), b.nb * nc, _tile_per(backend))
        _bb_group_gather!(backend, gs)(b.Bg, b.Mt, grp, b.cf, dev.colleagues, dev.level, plan.m2l_scale, g0, self, Val(nch), Val(b.nb),
                                       nc, dev.centers, csc, tl; ndrange=nr)
        _gemm!(view(b.Yg, :, 1:b.nb*nc), b.fat[s], view(b.Bg, :, 1:b.nb*nc))
        tl, gs, nr = _column_tiles(size(b.Yg, 1), b.nb * nc, _tile_per(backend))
        _bb_group_store!(backend, gs)(b.Lt, b.Yg, grp, b.cf, g0, Val(b.nb), nc, dev.centers, csc, dev.level, tl; ndrange=nr)
    end
    return plan
end
# the scaled units of a level (1/w) for the Stokes coupling, the harmonic methods' (unused elsewhere)
_coupling_scales(far::DeviceHarmonic, level) = far.scales
_coupling_scales(far, level) = level
# the lists (with the empty targets' with `empty`), then the expansion of the sums
_skips_empty(b::BBCompressedM2L) = any(!isnothing, b.elists)
function _m2l_finish!(b::BBCompressedM2L, plan::DevicePlan, backend, l::Int, empty::Bool)
    r = _bb_m2l_range(b, plan, l)
    r === nothing && return plan
    lo, hi, s = r
    _bb_lists!(b, b.lists[l], l, plan, backend)
    empty && _bb_lists!(b, b.elists[l], l, plan, backend)
    n = size(plan.plocals, 2)
    N1 = size(b.U[s], 1)
    for a in 1:b.nb
        Pv = b.nb == 1 ? view(plan.plocals, :, lo:hi) : view(plan.plocals, (a-1)*N1+1:a*N1, lo:hi)
        Lv = view(b.Lt, :, (a-1)*n+lo:(a-1)*n+hi)
        b.merged ? _gemm!(Pv, b.U[s], Lv) : _gemm_add!(Pv, b.U[s], Lv)
    end
    return plan
end
function _bb_lists!(b::BBCompressedM2L, li::Union{Nothing,BBList}, l::Int, plan::DevicePlan, backend)
    li === nothing && return b
    rv, ru = size(b.Mt, 1), size(b.Lt, 1)
    lb = li.lb
    st = b.stack[l]
    gv = clamp(32 * cld(rv, 32), 32, 256)
    for (ib, b0) in enumerate(0:lb:li.lmax-1)
        k = li.kb[ib]
        k == 0 && continue
        nb = b.nb
        G = reshape(view(b.G, 1:rv*nb*lb*k), rv, nb * lb, k)
        Y = reshape(view(b.Y, 1:ru*nb*lb*k), ru, nb * lb, k)
        A = reshape(view(vec(st), 1:ru*rv*k), ru, rv, k)
        _bb_list_gather!(backend, gv)(b.G, b.Mt, li.csrc, li.cfirst, b.order[l], Int32(b0), Int32(lb), Val(nb), plan.offs;
                                      ndrange=gv * nb * lb * k)
        _batched_mul!(Y, A, G)
        _bb_list_batch_sum!(b, li, l, plan, backend, ib)
    end
    return b
end

# ---- the tensor-product M2M and L2L ----
#
# The children's blocks of the M2M and L2L are Kronecker products of 1-D factors,
# L2L_c = B_{δ_D} ⊗ ⋯ ⊗ B_{δ_1} (`bb_child_factors`; δ the child's place along each
# axis) and M2M_c its transpose. A sibling group goes axis by axis (as DMK's passes,
# github.com/flatironinstitute/dmk): up, the children's moments contracted along axis
# 1 with the pairs that differ in δ_1 summed, then along axis 2, …; down, the parent's
# coefficients expanded along axis 1 into two halves, then 2, …: (2 + ⋯ + 2^D)·P^(D+1)
# multiply-adds a group and component against the dense blocks' 2^D·P^(2D), 37 times
# fewer at P = 8 in 3D. A workgroup per group and component, reading the children's
# (the parent's) columns of the tree and writing the parent's (adding into the
# children's), the stages between in local memory (6·P³ entries in 3D); the dense
# GEMMs where that exceeds 48 KiB or the backend has no local memory (`_local_tiles`).

# out[o][n] = α·Σ_δ Σ_j B_δ[j, n_s]·in[2o + δ][n, n_s → j] (up: two children folded along the axis of stride st);
# slices at src[soff + i·sss + ·] and dst[doff + o·dss + ·]
@inline function _bb_fold!(dst, doff::Int, dss::Int, src, soff::Int, sss::Int, T1, nout::Int, α, ::Val{P}, ::Val{N}, ::Val{st},
                           l::Int, gs::Int) where {P,N,st}
    idx = l - 1
    @inbounds while idx < nout * N
        o = idx ÷ N
        n = idx - o * N
        ns = (n ÷ st) % P
        b = n - ns * st
        acc = zero(eltype(dst))
        for δ in 0:1
            i0 = soff + (2o + δ) * sss + b + 1
            for j in 0:P-1
                acc += T1[j+1, ns+1, δ+1] * src[i0+j*st]
            end
        end
        dst[doff+o*dss+n+1] = α * acc
        idx += gs
    end
    return nothing
end
# out[o + nin·δ][n] (+)= α·Σ_j B_δ[n_s, j]·in[o][n, n_s → j] (down: a slice expanded along the axis of stride st into
# two; `add`: added to the output)
@inline function _bb_unfold!(dst, doff::Int, dss::Int, src, soff::Int, sss::Int, T1, nin::Int, α, add::Bool, ::Val{P}, ::Val{N},
                             ::Val{st}, l::Int, gs::Int) where {P,N,st}
    idx = l - 1
    @inbounds while idx < 2 * nin * N
        oo = idx ÷ N
        n = idx - oo * N
        δ = oo >= nin ? 1 : 0
        o = oo - δ * nin
        ns = (n ÷ st) % P
        b = n - ns * st
        acc = zero(eltype(dst))
        i0 = soff + o * sss + b + 1
        for j in 0:P-1
            acc += T1[ns+1, j+1, δ+1] * src[i0+j*st]
        end
        k = doff + oo * dss + n + 1
        dst[k] = add ? dst[k] + α * acc : α * acc
        idx += gs
    end
    return nothing
end
# Mp[:, parent] = α·M2M of the children (the group's 2^D consecutive nodes from c0 + 2^D·g), component k
# (nc components, those from nk on halved: the extended Stokeslet's, per unit width)
@kernel function _bb_m2m_kernel!(Mp, @Const(T1), @Const(gparent), c0::Int, α, ::Val{P}, ::Val{D}, ::Val{nc}, ::Val{nk}, ::Val{N},
                                 ::Val{S1}, ::Val{S2}) where {P,D,nc,nk,N,S1,S2}
    w = @index(Group, Linear) - 1
    l = Int(@index(Local, Linear))                 # a UInt32 on Metal
    gs = @groupsize()[1]
    b1 = @localmem eltype(Mp) (S1,)
    b2 = @localmem eltype(Mp) (S2,)
    g = w ÷ nc
    k = w - g * nc
    αk = k < nk ? α : α / 2
    Nm = size(Mp, 1)
    si = (c0 - 1 + (1 << D) * g) * Nm + k * N
    so = (Int(gparent[g+1]) - 1) * Nm + k * N
    one_ = one(eltype(Mp))
    if D == 3
        _bb_fold!(b1, 0, N, Mp, si, Nm, T1, 4, one_, Val(P), Val(N), Val(1), l, gs)
        @synchronize
        _bb_fold!(b2, 0, N, b1, 0, N, T1, 2, one_, Val(P), Val(N), Val(P), l, gs)
        @synchronize
        _bb_fold!(Mp, so, N, b2, 0, N, T1, 1, αk, Val(P), Val(N), Val(P * P), l, gs)
    else
        _bb_fold!(b1, 0, N, Mp, si, Nm, T1, 2, one_, Val(P), Val(N), Val(1), l, gs)
        @synchronize
        _bb_fold!(Mp, so, N, b1, 0, N, T1, 1, αk, Val(P), Val(N), Val(P), l, gs)
    end
end
# Pl[:, children] += α·L2L of the parent (gparent[g]) into the group's 2^D consecutive nodes from c0 + 2^D·g
@kernel function _bb_l2l_kernel!(Pl, @Const(T1), @Const(gparent), c0::Int, α, ::Val{P}, ::Val{D}, ::Val{nc}, ::Val{nk}, ::Val{N},
                                 ::Val{S1}, ::Val{S2}) where {P,D,nc,nk,N,S1,S2}
    w = @index(Group, Linear) - 1
    l = Int(@index(Local, Linear))                 # a UInt32 on Metal
    gs = @groupsize()[1]
    b1 = @localmem eltype(Pl) (S1,)
    b2 = @localmem eltype(Pl) (S2,)
    g = w ÷ nc
    k = w - g * nc
    αk = k < nk ? α : α / 2
    Nl = size(Pl, 1)
    si = (Int(gparent[g+1]) - 1) * Nl + k * N
    so = (c0 - 1 + (1 << D) * g) * Nl + k * N
    one_ = one(eltype(Pl))
    if D == 3
        _bb_unfold!(b1, 0, N, Pl, si, N, T1, 1, one_, false, Val(P), Val(N), Val(1), l, gs)
        @synchronize
        _bb_unfold!(b2, 0, N, b1, 0, N, T1, 2, one_, false, Val(P), Val(N), Val(P), l, gs)
        @synchronize
        _bb_unfold!(Pl, so, Nl, b2, 0, N, T1, 4, αk, true, Val(P), Val(N), Val(P * P), l, gs)
    else
        _bb_unfold!(b1, 0, N, Pl, si, N, T1, 1, one_, false, Val(P), Val(N), Val(1), l, gs)
        @synchronize
        _bb_unfold!(Pl, so, Nl, b1, 0, N, T1, 2, αk, true, Val(P), Val(N), Val(P), l, gs)
    end
end
# whether the group's passes go by the tensor kernels: local memory, and its 6·P³ (3D; 2D: 3·P²) entries in 48 KiB
_bb_tensor(::DeviceChebyshev{P}, ::Val{D}, ::Type{T}, backend) where {P,D,T} =
    _local_tiles(backend) && (D == 3 ? 6 : 3) * P^D * sizeof(T) <= 48 * 1024
function _m2m_level!(far::DeviceChebyshev{P,nk}, plan::DevicePlan{D}, l::Int, backend) where {P,nk,D}
    Mp = plan.multipoles
    _bb_tensor(far, Val(D), eltype(Mp), backend) || return invoke(_m2m_level!, Tuple{Any,DevicePlan,Int,Any}, far, plan, l, backend)
    ng = plan.nl[l+1] >> D
    ng == 0 && return plan
    N = P^D
    gs = D == 3 ? 128 : 64
    nc = _cheb_nin(far)
    _bb_m2m_kernel!(backend, gs)(Mp, far.t1d, plan.group_parent[l+1], plan.lo[l+1], eltype(Mp)(plan.m2m_scale[l]), Val(P), Val(D),
                                 Val(nc), Val(nk), Val(N), Val(2^(D - 1) * N), Val(max(1, 2^(D - 2) * N)); ndrange=gs * ng * nc)
    return plan
end
function _l2l_level!(far::DeviceChebyshev{P,nk}, plan::DevicePlan{D}, l::Int, backend) where {P,nk,D}
    Pl = plan.plocals
    _bb_tensor(far, Val(D), eltype(Pl), backend) || return invoke(_l2l_level!, Tuple{Any,DevicePlan,Int,Any}, far, plan, l, backend)
    ng = plan.nl[l] >> D
    ng == 0 && return plan
    N = P^D
    gs = D == 3 ? 128 : 64
    nc = _cheb_nout(far)
    _bb_l2l_kernel!(backend, gs)(Pl, far.t1d, plan.group_parent[l], plan.lo[l], eltype(Pl)(plan.l2l_scale[l-1]), Val(P), Val(D),
                                 Val(nc), Val(nk), Val(N), Val(2N), Val(D == 3 ? 4N : 1); ndrange=gs * ng * nc)
    return plan
end
