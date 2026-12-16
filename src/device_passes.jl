# The expansion passes on a device (KernelAbstractions + the device's GEMM): the
# upward pass as the S2M kernel, the factored pseudo-inverse and the folded M2M
# as GEMMs; the downward pass as L2L GEMMs, the dense translations by symmetry
# class (one operator per class: a signed-permutation gather of the sources'
# multipoles, one GEMM, a target-owned scatter), and the pseudo-inverse to the
# densities the evaluation kernel reads. Real and complex expansions (complex
# GEMMs need the device's BLAS to support them: CUDA yes, Metal no); dual numbers
# take the CPU passes and the device evaluation. All buffers are whole device
# arrays, because device GEMMs on views fall back to slow generic code; the
# per-level ones that GEMMs read or write have their column counts rounded up to a
# coarse grid (`_pad_cols`), their extra columns zero.

"""
    DevicePlan(fmm, to=identity; tol=0, fast=false)

Everything a device needs for the full matvec of a kernel-independent cube (or
circle) method, of a harmonic method (`SphericalHarmonics`, `StokesHarmonics`:
the class representatives of `docs/harmonics.md`, the S2M and evaluation kernels
through the same folds as the CPU, no pseudo-inverse stages) or of the black box
(`BlackBox`, 2D and 3D: its compressed translations by sibling groups and by offset,
`BBCompressedM2L`, or the exact ones by class; the passes by tensor products;
`docs/bbfmm.md`): the evaluation data (`DeviceEvaluator`), the per-level operators
(folded M2M and L2L, the pseudo-inverse factors, the class operators of the dense
translations), the per-level node lists, the interaction lists by class built on
the device from the tree's flat arrays (`device_lists.jl`), the signed
permutations of the far offsets, and the work buffers.

With `compress` (the default) the 3D cube method and the Laplace harmonic method
translate as the black box does (`BBCompressedM2L`): their operators compressed on
bases shared by all far offsets, singular values above `tol` times the largest (by
default, the cube's a hundredth of its worst translation error at its order, and no
finer than the device's precision; the harmonic expansions keep every dimension),
then the sibling groups and the lists by offset. `compress=false` translates by
class: with `tol > 0` the class operators of the cube method are replaced by their
low-rank factors (`class_factors`), two GEMMs per chunk instead of one. `verbose`
prints the build's stages (evaluator, operators, pair lists, buffers and uploads).
`chunk` is the most pairs of one class a translation GEMM takes (4096; the CUDA
extension's 16384, `_m2l_chunk`). With `block_m2l` (the default) the compressed
translations go by sibling groups where most of a group's pairs are of use, and
those by class between parents whose children all have points by parent pairs
where the method allows (`BlockM2L`: a homogeneous covariant cube method, the levels
merged); `block_m2l=false`: by offset or by class only.
"""
struct DevicePlan{D,E,M,V,VI,MI,MB,VO,BL}
    dev::E
    nlevels::Int
    lo::Vector{Int}               # first node of each level
    nl::Vector{Int}
    nm::Int                       # multipole length
    pml::Int                      # partial multipole length (check data)
    pll::Int                      # partial local length
    nloc::Int                     # local length (density)
    s2m_nodes::Vector{VI}         # per level: childless nodes with sources (global, Int32)
    leaf_nodes::Vector{VI}        # per level: the real leaves (global), whose locals the evaluation reads
    group_parent::Vector{VI}      # per level: parent of each sibling group (global)
    M2M::Vector{M}; m2m_scale::Vector{Float64}
    L2L::Vector{M}; l2l_scale::Vector{Float64}
    Uh_up::Vector{M}; V_up::Vector{M}                        # per level the pseudo-inverses V·(s·S⁻¹·Uᴴ): s·S⁻¹·Uᴴ and V,
    Uh_dn::Vector{M}; V_dn::Vector{M}                        # s the level's scale (`_pinv_left`)
    M2Lc::Vector{Vector{M}}                                  # class operators per level (dense, or A of A·Bt)
    merged::Bool                                             # one list for all levels (in the slot of level 3), which share their operators
    m2l_scale::V; level_log::V                               # per level, on the device: the scale of a translation and of its log term
    mlog::M                                                  # 1 × nodes: the log term of each multipole (its sum times its level's)
    M2Lb::Vector{Vector{M}}                                  # Bt factors per level (empty vectors: dense)
    Zc::Dict{Tuple{Int,Int},M}                               # per (class, chunk length): Bt·Gc work (rank × nb·len)
    idx::MI; inv::MI; sgn::MB; sgn_t::MB                     # Ns × nfar: the gather applies (idx, sgn), the scatter (inv of idx_t, sgn_t)
    nb::Int                                                  # scalar expansions per box (columns per pair)
    offs::VO                                                 # the far offsets (the Stokes coupling)
    pinv::Bool                                               # kernel-independent: pseudo-inverse stages
    lists::Vector{DeviceLevelLists{VI}}                      # per level: the class lists and their runs, on the device
    chunks::Vector{Vector{ClassChunk}}                       # per level: the pieces of the class lists the GEMMs take
    elists::Vector{DeviceLevelLists{VI}}                     # per level: those of the targets without points (empty leaves:
    echunks::Vector{Vector{ClassChunk}}                      # their locals serve an evaluation away from the points only)
    blocks::BL                                               # the translations by parent pairs (`BlockM2L`; their pairs are
                                                             # in no list), or nothing
    chunk::Int
    multipoles::M; plocals::M; locals::M                     # global, one column per node
    pM::Vector{M}; tup::Vector{M}; Mup::Vector{M}            # per level: S2M check data and pinv work
    B::Vector{M}; tM::Vector{M}                              # per level: children block and M2M output
    G::Vector{M}; Y::Vector{M}                               # per level: L2L input and output
    pLq::Vector{M}; tdn::Vector{M}; Ldn::Vector{M}           # per level: the leaves' partial locals, pinv work, leaf densities
    Gc::Dict{Int,M}; Yc::Dict{Int,M}                         # per chunk length: class gather and GEMM output
    scratch::Dict{Any,Any}                                   # the inputs gathered into the tree's order, per type
end

"""
    DeviceEvaluator(fmm, to=identity; fast=false)
    DeviceEvaluator(dt::DeviceTree, method, ops, to; fast=false, real=nothing)

The evaluation data from a host FMM (uploaded) or from a device tree and the
levels' operators; `real`, a kernel-independent method's surfaces in that type
(the box code's lower precision, where the device evaluates no kernel).
"""
function DeviceEvaluator(dt::DeviceTree{D,T}, m, ops::Vector, to; fast::Bool=false, real::Union{Nothing,Type}=nothing) where {D,T}
    n = nnodes(dt)
    far = real === nothing ? _device_far(ops, m, nlevels(dt), to, Val(D)) : _device_far(ops, m, nlevels(dt), to, Val(D), real)
    K = fast ? fastmath(near_kernel(m)) : near_kernel(m)
    centers = similar(dt.sources, SVector{D,T}, n)
    _centers!(get_backend(dt.level), 256)(centers, dt.cell, dt.level, dt.origin, dt.W0; ndrange=n)
    return DeviceEvaluator{D,typeof(K),typeof(dt.colleagues),typeof(dt.level),typeof(centers),typeof(far)}(
        K, dt.colleagues, dt.level, centers, far, dt.gplo, dt.gphi, dt.gpoint_node, dt.gperm)
end
DeviceEvaluator(f::FMM, to=identity; fast::Bool=false) = DeviceEvaluator(DeviceTree(f.tree, to), f.method, f.ops, to; fast=fast)

# the array mover of the points' array type (`CuArray`, `MtlArray`; `identity` for `Array`s)
_mover(::Array) = identity
_mover(xs::AbstractArray) = typeof(xs).name.wrapper
# the most pairs of one class a translation GEMM of a particle plan takes by default, for a device of mover `to`
_m2l_chunk(to) = 4096
# the least product of a parent pair's children with points (target) and with sources (source) for its translations to
# go by parent pairs, out of 64 in 3D (`_by_parents`; a 2D tree's 16 scaled): a parent pair's GEMM runs at about
# twice the rate of the pairs' (Blackwell, A6000), so it pays from half its child pairs on (measured: 64, 48, 32,
# 24, 16 alike within 6% on uniform and circle points; on clustered ones 32 is 6% faster than 64 on the Blackwell)
const _BLOCK_FILL = 32

function DevicePlan(f::FMM{D,T}, to=identity; tol::Real=0, fast::Bool=false, eltype::Type=operator_eltype(f.method),
                    verbose::Bool=false, chunk::Integer=_m2l_chunk(to), merge_levels::Bool=true, block_m2l::Bool=true,
                    compress::Bool=true) where {D,T}
    dt = DeviceTree(f.tree, to)
    return _device_plan(dt, f.method, f.ops, [to(Int32.(f.s2m_nodes[l])) for l in 1:nlevels(dt)],
                        [to(Int32.(f.leaf_nodes[l])) for l in 1:nlevels(dt)], to; cache=f.cache, tol=tol, fast=fast, eltype=eltype,
                        verbose=verbose, chunk=chunk, merge_levels=merge_levels, block_m2l=block_m2l, compress=compress)
end

"""
    DevicePlan(method, xs; ppl=50, bbox, cache=OperatorCache(method), max_levels=30, tol=0, fast=false, eltype, verbose=false)
    DevicePlan(method, groups::Tuple; …)

The plan from points on the device (`xs` a `CuArray`/`MtlArray` of `SVector`s, or a
tuple of them, one per group of sources with its own density type;
`Array`s run on KernelAbstractions' CPU backend): the tree built there
(`device_tree`), the operators of its levels from `cache` (the root box `bbox =
(origin, width)` snapped to a width the cache knows), the node lists by compaction,
the lists and the chunks as in the plan of a host FMM. Nothing of the tree touches
the host but the level counts. Plans built with the same `cache` share the
operators' device copies, computed and uploaded by the first plan at each width:
pass one cache to the plans of a time-stepping loop.
"""
DevicePlan(m::AbstractMethod, xs::AbstractVector{<:SVector}; kwargs...) = DevicePlan(m, (xs,); kwargs...)
function DevicePlan(m::AbstractMethod, groups::Tuple{Vararg{AbstractVector{SVector{D,T}}}}; ppl::Integer=50, bbox,
                    cache::OperatorCache=OperatorCache(m), max_levels::Integer=30, tol::Real=0, fast::Bool=false,
                    eltype::Type=operator_eltype(m), verbose::Bool=false, chunk::Union{Nothing,Integer}=nothing,
                    block_m2l::Bool=true, compress::Bool=true) where {D,T}
    cache.method === m || throw(ArgumentError("the cache was built for a different method"))
    D == dimension(m) || throw(ArgumentError("$(D)-dimensional points with a $(dimension(m))-dimensional method"))
    isempty(groups) && throw(ArgumentError("no groups"))
    xs = length(groups) == 1 ? groups[1] : vcat(groups...)
    to = _mover(xs)
    t_tree = @elapsed begin
        lo, hi = _device_bounds(xs)             # also the containment and finiteness checks of fit_box!
        origin, W0, e0 = fit_box!(cache, lo, hi, bbox)
        dt = device_tree(xs; ppl=ppl, bbox=(origin, W0), max_levels=max_levels, group_sizes=[length(g) for g in groups])
        L = nlevels(dt)
        ops = [get_operators!(cache, e0 + 1 - l) for l in 1:L]
        s2m_flag = map((c, h) -> Int32(c == 0 && h != 0), dt.child_first, dt.has_source)
        leaf_flag = map(x -> Int32(x), dt.leaf)
        s2m_nodes = [_compact(s2m_flag[r])[1] .+ Int32(first(r) - 1) for r in dt.level_range]
        leaf_nodes = [_compact(leaf_flag[r])[1] .+ Int32(first(r) - 1) for r in dt.level_range]
    end
    verbose && println("DevicePlan: tree ", round(t_tree, digits=3), " s (", L, " levels, ", nnodes(dt), " nodes)")
    return _device_plan(dt, m, ops, s2m_nodes, leaf_nodes, to; cache=cache, tol=tol, fast=fast, eltype=eltype, verbose=verbose,
                        chunk=chunk === nothing ? _m2l_chunk(to) : chunk, block_m2l=block_m2l, compress=compress)
end

# Device copies of the operators live in the operator cache (`cache.device`) and are
# shared by every plan built with it, so a plan rebuilt every time step computes and
# uploads none (the first plan at a width pays: 0.02–0.04 s for the cube method's
# dense class operators at p = 8, 1–2 s for their low-rank factors). Computed forms
# are keyed by the level width; plain copies of a matrix the cache owns by that
# matrix's identity, so levels sharing a matrix (the rescaled levels of a homogeneous
# kernel) share its copy too.
_device_memo(f, ::Nothing, key) = f()
_device_memo(f, c::OperatorCache, key) = get!(f, c.device, key)
_device_copy(c, A::AbstractMatrix, to, ::Type{T}) where {T} = _device_memo(() -> to(Matrix{T}(A)), c, (:copy, objectid(A), to, T))
_device_copy(c, A::AbstractVector, to, ::Type{T}) where {T} = _device_memo(() -> to(Vector{T}(A)), c, (:copy, objectid(A), to, T))

# Column counts of the per-level GEMM buffers, which follow the tree, rounded up to
# m·2^e with m in 8:15 (at most an eighth more columns, at least 16): a backend that
# compiles and keeps a graph per GEMM shape (Metal's MPSGraph, about 0.5 MB each,
# never evicted) then sees a few shapes over many trees instead of new ones for
# every tree. The extra columns are zero and no kernel reads them.
_pad_cols(n::Integer) = n <= 16 ? 16 : (s = 1 << (60 - leading_zeros(Int64(n))); cld(n, s) * s)

function _device_plan(dt::DeviceTree{D,T}, m, ops::Vector, s2m_nodes::Vector, leaf_nodes::Vector, to;
                      cache::Union{Nothing,OperatorCache}=nothing, tol::Real=0, fast::Bool=false,
                      eltype::Type=operator_eltype(m), verbose::Bool=false, chunk::Integer=4096,
                      merge_levels::Bool=true, real::Type=floattype(m.kernel), class_lists::Bool=true,
                      block_m2l::Bool=true, compress::Bool=true, pairs::Bool=false) where {D,T}
    t_start = time()
    m isa AbstractKernelIndependent || m isa HarmonicMethod || m isa BlackBox ||
        throw(ArgumentError("the device passes are written for the kernel-independent, harmonic and black-box methods"))
    m isa BlackBox && _bb_x(m) != 0 && !(_bb_compressed(m) && class_lists) &&
        throw(ArgumentError("on a device the black box's stresslets and pressure take its compressed translations (tol ≠ 0)"))
    K = m.kernel
    L = nlevels(dt)
    nc = 1 << D
    nc_kernel = ncomp(K, Val(D))
    Nm, pml, pll, Nl = multipole_length(m), partial_multipole_length(m), partial_local_length(m), local_length(m)
    R = real                             # the real numbers on the device: the kernel's, or a lower precision
    lower = R != floattype(K)            # (`DeviceBoxCode` only: its device evaluates no kernel)
    TO = eltype                          # the operators' and expansions' eltype: the kernel's, or complex for
                                         # complex densities (the operators promote; no complex GEMM on Metal)
    TO <: Number && (promote_type(TO, operator_eltype(m)) == TO || lower && Base.real(TO) == R) ||
        throw(ArgumentError("eltype must hold the operators' element type " * string(operator_eltype(m))))
    pinv = m isa AbstractKernelIndependent      # the harmonic and black-box methods have no partial-to-expansion transforms
    nb = m isa HarmonicMethod ? _nblocks(m) : 1 # scalar expansions per box, translated as columns of one pair
    Ns = Nm ÷ nb                                # rows of the scalar operators and permutations
    t_dev = @elapsed dev = DeviceEvaluator(dt, m, ops, to; fast=fast, real=lower ? R : nothing)
    lo = [first(dt.level_range[l]) for l in 1:L]
    nl = [length(dt.level_range[l]) for l in 1:L]
    # the dense translation operators: one per symmetry class (built at the width of
    # level 3 for a homogeneous kernel and scaled, else per level); for circles the
    # classes of the elements that permute their points (`circle_symmetry_classes`)
    t_ops = @elapsed begin
    l3 = min(3, L)
    a = homogeneity(K)
    # A kernel with K(λs, λt) = K(s, t) + C·log λ has M2L(w) = M2L(w₃) + C·log(w/w₃)·𝟙𝟙ᵀ
    # (check potentials of equivalent densities: a kernel matrix). The operators of
    # level 3 then serve all levels with a column of ones appended, the gather
    # appending to a pair's multipole its sum times the level's C·log(w/w₃) (`mlog`).
    Clog = log_scaling(K)
    loglaw = merge_levels && a === nothing && Clog isa Number && nc_kernel == 1 && tol == 0 && pinv &&
             (!(m isa CubeKernelIndependent) || covariant(K))
    perlevel = a === nothing && !loglaw              # a set of operators per width
    aug(A) = loglaw ? hcat(A, ones(Base.eltype(A), size(A, 1))) : A
    M2Lc = Vector{Vector{typeof(to(zeros(TO, 1, 1)))}}(undef, L)
    M2Lb = [typeof(to(zeros(TO, 1, 1)))[] for _ in 1:L]
    m2l_scale = ones(L)
    ranks = Int[]
    rankl = [Int[] for _ in 1:L]                # per level: the low-rank class ranks (empty: dense)
    wl(l) = Float64(ops[l].width)        # the key of a level's operators in the cache
    # the compressed translations on shared bases, the sibling groups and the lists by offset
    # (`BBCompressedM2L`): the black box's, and with `compress` the cube's and the Laplace harmonic
    # method's (3D); none for a caller with its own lists (the box code)
    bbc = class_lists && (m isa BlackBox ? _bb_compressed(m) : compress && _device_compresses(m, Val(D)))
    if bbc && !(m isa BlackBox)
        # no class operators on the device; the permutation tables of the class path stay trivial
        offs = far_offsets(Val(D))
        nfo = length(offs)
        sc = SymmetryClasses{D}(offs, collect(1:nfo), [collect(1:Ns) for _ in 1:nfo], [ones(Int8, Ns) for _ in 1:nfo])
        for l in 1:L
            M2Lc[l] = typeof(to(zeros(TO, 1, 1)))[]
            m2l_scale[l] = m isa HarmonicMethod ? Float64(ops[l].m2l_scale) :
                           perlevel && l >= 3 ? 1.0 : a === nothing ? 1.0 : (ops[l].width / ops[l3].width)^a
        end
    elseif m isa CubeKernelIndependent && covariant(K)
        # the class operators (or their low-rank factors) at the width of level l, on the device
        classes(l) = _device_memo(cache, (:cube_classes, wl(l), Float64(tol), to, TO, loglaw)) do
            e = ops[l].extra
            r = tol > 0 ? class_factors(K, e.small, e.embed, ops[l].width, e.p, tol) :
                          class_operators(K, e.small, e.embed, ops[l].width, e.p)
            bt, rk = tol > 0 ? (r[3], r[4]) : (Matrix{TO}[], Int[])
            (r[1], [to(Matrix{TO}(aug(A))) for A in r[2]], [to(Matrix{TO}(B)) for B in bt], rk)
        end
        sc, dc, db, ranks = classes(l3)
        for l in 1:L
            if perlevel && l >= 3 && l != l3
                _, M2Lc[l], M2Lb[l], rankl[l] = classes(l)
            else
                M2Lc[l] = dc
                M2Lb[l] = db
                rankl[l] = ranks
                m2l_scale[l] = a === nothing ? 1.0 : (ops[l].width / ops[l3].width)^a
            end
        end
    elseif m isa CubeKernelIndependent          # no covariance: one dense operator per offset, per width
        offs = far_offsets(Val(D))
        nfo = length(offs)
        sc = SymmetryClasses{D}(offs, collect(1:nfo), [collect(1:Nm) for _ in 1:nfo], [ones(Int8, Nm) for _ in 1:nfo])
        dense(l) = _device_memo(cache, (:cube_dense, wl(l), to, TO)) do
            [to(Matrix{TO}(_cube_m2l_matrix(K, ops[l].extra, ops[l].width, o))) for o in offs]
        end
        dc = dense(l3)
        for l in 1:L
            if perlevel && l >= 3 && l != l3
                M2Lc[l] = dense(l)
            else
                M2Lc[l] = dc
                m2l_scale[l] = a === nothing ? 1.0 : (ops[l].width / ops[l3].width)^a
            end
        end
    elseif m isa HarmonicMethod                 # the 34 class representatives, shared by all levels (homogeneous)
        e3 = ops[l3].extra
        sc = e3.sc
        reps = e3.reps
        if reps[1] isa LowRankM2L
            dc = [_device_copy(cache, r.U, to, TO) for r in reps]
            db = [_device_copy(cache, r.Vt, to, TO) for r in reps]
            ranks = [size(r.U, 2) for r in reps]
        else
            dc = [_device_copy(cache, r.A, to, TO) for r in reps]
            db = typeof(to(zeros(TO, 1, 1)))[]
        end
        for l in 1:L
            M2Lc[l] = dc
            M2Lb[l] = db
            rankl[l] = ranks
            m2l_scale[l] = Float64(ops[l].m2l_scale)
        end
    elseif m isa BlackBox                       # the class representatives of a covariant kernel, else an operator per offset;
        nfo = length(far_offsets(Val(D)))       # the levels that share the host's (a homogeneous kernel's, rescaled) share them
        sc = _bb_classes(m) ? ops[l3].extra.sc :
             SymmetryClasses{D}(far_offsets(Val(D)), collect(1:nfo), [collect(1:Nm) for _ in 1:nfo], [ones(Int8, Nm) for _ in 1:nfo])
        if _bb_compressed(m)                    # compressed: the translations of `BBCompressedM2L`, without the lists
            for l in 1:L
                M2Lc[l] = typeof(to(zeros(TO, 1, 1)))[]
                m2l_scale[l] = Float64(ops[l].m2l_scale)
            end
        else
            bbops(l) = _bb_classes(m) ? ops[l].extra.reps : ops[l].M2L
            dc = [_device_copy(cache, r.A, to, TO) for r in bbops(l3)]
            for l in 1:L
                M2Lc[l] = l >= 3 && bbops(l) !== bbops(l3) ? [_device_copy(cache, r.A, to, TO) for r in bbops(l)] : dc
                m2l_scale[l] = Float64(ops[l].m2l_scale)
            end
        end
    else                                        # circles: the host's operator of each class's representative
        offs = far_offsets(Val(D))
        nfo = length(offs)
        sc = covariant(K) ? circle_symmetry_classes(m.nequiv, nc_kernel, has_flux_source(K) || pins_pressure(K)) :
             SymmetryClasses{D}(offs, collect(1:nfo), [collect(1:Nm) for _ in 1:nfo], [ones(Int8, Nm) for _ in 1:nfo])
        rep = [findfirst(==(r), offs) for r in sc.reps]
        dc = loglaw ? _device_memo(() -> [to(Matrix{TO}(aug(ops[l3].M2L[fi].A))) for fi in rep], cache, (:log_dense, wl(l3), to, TO)) :
                      [_device_copy(cache, ops[l3].M2L[fi].A, to, TO) for fi in rep]
        for l in 1:L
            if perlevel && l >= 3 && l != l3
                M2Lc[l] = [_device_copy(cache, ops[l].M2L[fi].A, to, TO) for fi in rep]
            else
                M2Lc[l] = dc                                     # shared reference matrices
                m2l_scale[l] = Float64(ops[l].m2l_scale)
            end
        end
    end
    end
    nfar = length(sc.class)
    # one list for all levels where they share their operators (a homogeneous kernel's
    # scaled, the log law's shifted): the translations of a tree are then as many GEMMs
    # as its pairs fill chunks, whatever its depth
    merged = merge_levels && L >= 3 && !perlevel
    level_log = zeros(L)
    if loglaw
        all(sg -> all(==(1), sg), sc.sgn_t) || error("the log law adds a constant to a target's check data: its classes must be unsigned")
        for l in 3:L
            level_log[l] = Clog * log(ops[l].width / ops[l3].width)
        end
    end
    idx = Matrix{Int32}(undef, Ns, nfar); inv = similar(idx); sgn = Matrix{Int8}(undef, Ns, nfar); sgn_t = similar(sgn)
    for fi in 1:nfar
        idx[:, fi] = sc.idx[fi]; sgn[:, fi] = sc.sgn[fi]          # the gather applies P_sᵀ
        inv[sc.idx_t[fi], fi] = 1:Ns; sgn_t[:, fi] = sc.sgn_t[fi]  # the scatter applies P_t
    end
    offs = to(SVector{D,R}.(far_offsets(Val(D))))                 # the Stokes coupling Ψ̂ += o·Φ
    # the lists, the class lists and the chunks of every level, built on the device
    # from the tree's flat arrays (device_lists.jl); levels 1 and 2 have no far pairs.
    # None without `class_lists`, for a caller that translates by its own lists (the
    # box code's parent pairs, `m2l!` of `_device_passes!`). The pairs whose targets
    # have no points (empty leaves: 52% of the pairs of a million points on a circle,
    # 20% clustered) in lists of their own, which only an evaluation away from the
    # points needs (`device_build_expansions!`; `device_matvec!` skips them). The pairs
    # of parents whose children all have points (targets) and sources go by parent
    # pairs where the method allows (`BlockM2L`, device_m2l.jl): a pair of parents
    # moves eight multipoles and takes eight children's 57.6 pairs (3D) in GEMMs
    # whose inner dimension is eight times a multipole's length.
    nclass = length(sc.reps)
    chunk = Int(chunk)
    VI = typeof(to(Int32[]))
    m2l_d = to(R.(m2l_scale))
    blocks = class_lists && block_m2l && merged && !bbc && _block_m2l_applies(m, L, merge_levels) &&
             _block_m2l_fits(m, Val(D), TO, to)
    t_lists = @elapsed begin
        far_index_d = to(Int32.(far_index_table(Val(D))))
        class_d = to(Int32.(sc.class))
        bflag = nothing
        bfill = max(1, _BLOCK_FILL * (1 << (2D)) ÷ 64)
        if blocks
            bflag = similar(dt.ghost, UInt8, 2, nnodes(dt))
            _block_flags!(get_backend(bflag), 256)(bflag, dt.child_first, dt.ghost, dt.has_source, Val(D); ndrange=nnodes(dt))
        end
        if bbc
            ckeys, cset = m isa BlackBox ? _bb_level_compressions(ops, L, merged) :
                          _device_compressions(m, ops, L, perlevel, _device_cut(m, tol, R), cache)
            bm = _bb_compressed_m2l(dt, ckeys, cset, merged, to, TO, cache; groups=block_m2l, nb=nb, pairs=pairs && block_m2l)
        else
            bm = blocks ? BlockM2L(dt, bflag, bfill, m, ops, m2l_d, to, TO, max(1, chunk >> D); cache=cache) : nothing
        end
        lists = Vector{DeviceLevelLists{VI}}(undef, L); elists = similar(lists)
        chunks = Vector{Vector{ClassChunk}}(undef, L); echunks = similar(chunks)
        for l in 1:L
            if class_lists && !bbc && l >= 3 && (!merged || l == 3)   # merged: the nodes of the levels from 3 on, as one range
                nlist = merged ? nnodes(dt) - lo[3] + 1 : nl[l]
                lists[l], chunks[l] = _device_level_lists(dt, dev.colleagues, lo[l], nlist, far_index_d, class_d, nclass, chunk, Val(D);
                                                          sel=1, bflag=bflag, fill=bfill)
                elists[l], echunks[l] = _device_level_lists(dt, dev.colleagues, lo[l], nlist, far_index_d, class_d, nclass, chunk, Val(D);
                                                            sel=2, bflag=bflag, fill=bfill)
            else
                lists[l], chunks[l] = DeviceLevelLists(to(Int32[])), ClassChunk[]
                elists[l], echunks[l] = DeviceLevelLists(to(Int32[])), ClassChunk[]
            end
        end
    end
    t_up = @elapsed begin
    proto = to(Matrix{TO}(undef, 0, 0))
    mk(r, c) = fill!(similar(proto, r, c), zero(TO))      # zeroed on the device: no host zeros to page in and upload
    # the folded M2M and L2L of each level on the device; the Stokes harmonic ones in
    # their dense form: one large GEMM per level beats the eight child blocks with
    # their kernels on a device
    function m2m_l2l(l)
        nb == 4 || return (_device_copy(cache, ops[l].M2M, to, TO), _device_copy(cache, ops[l].L2L, to, TO))
        return _device_memo(cache, (:stokes_dense, wl(l), to, TO)) do
            A, B = _stokes_dense_operators(ops[l], Ns)
            (to(Matrix{TO}(A)), to(Matrix{TO}(B)))
        end
    end
    mops = [m2m_l2l(l) for l in 1:L]
    lens = unique([ch.len for l in 1:L for ch in Iterators.flatten((chunks[l], echunks[l]))])
    isempty(lens) && push!(lens, 64)
    zranks = Dict{Tuple{Int,Int},Int}()             # per (class, chunk length): the rank over the levels
    for l in 1:L, ch in Iterators.flatten((chunks[l], echunks[l]))
        r = isempty(rankl[l]) ? 1 : rankl[l][ch.class]
        key = (ch.class, ch.len)
        zranks[key] = max(get(zranks, key, 0), r)
    end
    # the pseudo-inverse factors (placeholders for the harmonic methods)
    pm(get) = pinv ? [_device_copy(cache, get(ops[l].extra), to, TO) for l in 1:L] : [mk(1, 1) for l in 1:L]
    pl(get) = pinv ? [_pinv_left(cache, get(ops[l].extra), ops[l].extra.pinv_scale, to, TO) for l in 1:L] : [mk(1, 1) for l in 1:L]
    rup(l) = pinv ? rank(ops[l].extra.P_up) : 1
    rdn(l) = pinv ? rank(ops[l].extra.P_down) : 1
    nq(l) = length(leaf_nodes[l])
    pc(n) = _pad_cols(max(1, n))
    plan = DevicePlan{D,typeof(dev),typeof(to(zeros(TO, 1, 1))),typeof(to(zeros(R, 1))),VI,typeof(to(idx)),typeof(to(sgn)),typeof(offs),
                      typeof(bm)}(
        dev, L, lo, nl, Nm, pml, pll, Nl,
        s2m_nodes, leaf_nodes, dt.group_parent,
        [mops[l][1] for l in 1:L], [Float64(ops[l].m2m_scale) for l in 1:L],
        [mops[l][2] for l in 1:L], [Float64(ops[l].l2l_scale) for l in 1:L],
        pl(e -> e.P_up), pm(e -> e.P_up.V), pl(e -> e.P_down), pm(e -> e.P_down.V),
        M2Lc, merged, m2l_d, to(R.(level_log)), mk(1, loglaw ? nnodes(dt) : 1), M2Lb,
        Dict(key => mk(max(1, r), nb * key[2]) for (key, r) in zranks),
        to(idx), to(inv), to(sgn), to(sgn_t), nb, offs, pinv, lists, chunks, elists, echunks, bm, chunk,
        mk(Nm, nnodes(dt)), mk(pll, nnodes(dt)), mk(Nl, nnodes(dt)),
        [mk(pml, pc(length(s2m_nodes[l]))) for l in 1:L],
        [mk(rup(l), pc(length(s2m_nodes[l]))) for l in 1:L],
        [mk(Nm, pc(length(s2m_nodes[l]))) for l in 1:L],
        [mk(nc * Nm, pc(l < L ? nl[l+1] ÷ nc : 1)) for l in 1:L], [mk(Nm, pc(l < L ? nl[l+1] ÷ nc : 1)) for l in 1:L],
        [mk(pll, pc(nl[l] ÷ nc)) for l in 1:L], [mk(nc * pll, pc(nl[l] ÷ nc)) for l in 1:L],
        [mk(pll, pc(nq(l))) for l in 1:L], [mk(rdn(l), pc(nq(l))) for l in 1:L], [mk(Nl, pc(nq(l))) for l in 1:L],
        Dict(len => mk(Ns + loglaw, nb * len) for len in lens), Dict(len => mk(Ns, nb * len) for len in lens), Dict{Any,Any}())
    end
    if verbose
        t_all = time() - t_start
        println("DevicePlan: evaluator ", round(t_dev, digits=3), " s, operators ", round(t_ops, digits=3), " s, pair lists ",
                round(t_lists, digits=3), " s, buffers and uploads ", round(t_up, digits=3), " s, other ",
                round(t_all - t_dev - t_ops - t_lists - t_up, digits=3), " s")
    end
    return plan
end

# multipoles of the childless nodes of the harmonic methods: one workgroup per node, its
# work-items (m, k) the orders m and S slices k of the node's sources. Each accumulates the
# entries of order m over its slice, the order's chain of harmonics.jl, into its own column
# k of local memory (the orders write disjoint entries), and the workgroup sums the S columns
# into the node's. On the bench's trees of 10⁶ points (Laplace, p = 12, Float32) this took
# the step from 3.9 and 7.2 ms (uniform, clustered) to <<TBD>> on an RTX A6000.
@kernel function _s2m_harmonic_local_kernel!(M, @Const(nodes), @Const(centers), @Const(level), far, @Const(gplo), @Const(gphi),
                                             sources, τ, ::Val{nb}, ::Val{P}, ::Val{S}, ::Val{R}) where {nb,P,S,R}
    q = @index(Group, Linear)
    t = @index(Local, Linear)
    loc = @localmem eltype(M) (R * S,)
    @inbounds begin
        WG = @groupsize()[1]
        NB = nb * (P + 1)^2
        for e in t:WG:R*S
            loc[e] = zero(eltype(M))
        end
        @synchronize()
        if t <= (P + 1) * S
            t0 = (t - 1) % Int32
            m = Int(t0 ÷ Int32(S))
            k = Int(t0 % Int32(S)) + 1
            node = Int(nodes[q])
            c = centers[node]
            s = far.scales[Int(level[node])]
            _s2m_harmonic_groups!(_LocalColumn(loc, (k - 1) * R), sources, τ, gplo, gphi, node, c, s, P, far.tb, m, Val(nb), 1, k, S)
        end
        @synchronize()
        for e in t:WG:NB
            acc = zero(eltype(M))
            for k in 0:S-1
                acc += loc[k*R+e]
            end
            M[e, q] = acc
        end
    end
end
# a column of a local array: R entries from offset off
struct _LocalColumn{A}
    a::A
    off::Int
end
Base.@propagate_inbounds Base.getindex(c::_LocalColumn, i::Int) = c.a[c.off+i]
Base.@propagate_inbounds Base.setindex!(c::_LocalColumn, v, i::Int) = (c.a[c.off+i] = v; c)
# slices S and workgroup size of the local S2M kernel: ~128 work-items, the S columns (rows R,
# odd so that the slices of one order fall in different banks) in 32 KiB of local memory
function _s2m_harmonic_shape(p::Int, nb::Int, ::Type{T}) where {T}
    R = (nb * (p + 1)^2) | 1
    S = max(1, min(128 ÷ (p + 1), (32 * 1024) ÷ (R * sizeof(T))))
    return S, 32 * cld((p + 1) * S, 32), R
end

# multipoles of the childless nodes of the harmonic methods where the backend has no local
# memory: one work-item per node and order m
@kernel function _s2m_harmonic_kernel!(M, @Const(nodes), @Const(centers), @Const(level), far, @Const(gplo), @Const(gphi),
                                       sources, τ, ::Val{nb}) where {nb}
    g = @index(Global, Linear)
    @inbounds begin
        p = far.p
        q = (g - 1) ÷ (p + 1) + 1
        m = (g - 1) % (p + 1)
        node = Int(nodes[q])
        c = centers[node]
        s = far.scales[Int(level[node])]
        col = view(M, :, q)
        N = (p + 1)^2
        for a in 1:nb
            _zero_order!(_block(col, N, a), p, m)
        end
        _s2m_harmonic_groups!(col, sources, τ, gplo, gphi, node, c, s, p, far.tb, m, Val(nb), 1, 1, 1)
    end
end
# the sources k, k + S, k + 2S, … of the node, group by group
@inline function _s2m_harmonic_groups!(col, sources::Tuple, τ::Tuple, gplo, gphi, node, c, s, p, tb, m, ::Val{nb}, g::Int,
                                       k::Int, S::Int) where {nb}
    τg = first(τ)
    if τg !== nothing
        xs = first(sources)
        @inbounds for j in Int(gplo[g, node])+k-1:S:Int(gphi[g, node])
            _device_accumulate!(col, (xs[j] - c) * s, p, tb, τg[j], s, m, Val(nb))
        end
    end
    return _s2m_harmonic_groups!(col, Base.tail(sources), Base.tail(τ), gplo, gphi, node, c, s, p, tb, m, Val(nb), g + 1, k, S)
end
@inline _s2m_harmonic_groups!(col, ::Tuple{}, ::Tuple{}, gplo, gphi, node, c, s, p, tb, m, ::Val{nb}, g::Int, k::Int, S::Int) where {nb} = col
@inline _device_accumulate!(col, ŷ, p, tb, τ, s, m, ::Val{1}) = _accumulate_order!(col, ŷ, p, tb, _scaled_density(τ, s), m)
@inline _device_accumulate!(col, ŷ, p, tb, τ, s, m, ::Val{4}) = _stokes_accumulate_order!(col, (p + 1)^2, ŷ, p, tb, τ, s, m)

# ---- kernels ----

# check data of the childless nodes: one work-item per (node, check point)
@kernel function _s2m_kernel!(pM, @Const(nodes), @Const(centers), @Const(ysoa), lvl, @Const(gplo), @Const(gphi),
                              sources, τ, K, ::Val{D}, ::Val{nc}) where {D,nc}
    g = @index(Global, Linear)
    @inbounds begin
        N = size(ysoa, 1)
        q = (g - 1) ÷ N + 1
        k = (g - 1) % N + 1
        node = Int(nodes[q])
        c = centers[node]
        y = SVector(ntuple(d -> ysoa[k, d, lvl], Val(D)))
        acc = _s2m_groups_device(K, sources, τ, gplo, gphi, node, c, y, _field_zero(eltype(pM), Val(nc)), 1)
        _store!(view(pM, :, q), k, N, acc)
    end
end
# the check potential of one point over the groups of a node (tuples, unrolled by recursion)
@inline function _s2m_groups_device(K, sources::Tuple, τ::Tuple, gplo, gphi, node, c, y, acc, g::Int)
    τg = first(τ)
    if τg !== nothing
        xs = first(sources)
        @inbounds for j in Int(gplo[g, node]):Int(gphi[g, node])
            acc += source_field(K, xs[j] - c, y, τg[j])
        end
    end
    return _s2m_groups_device(K, Base.tail(sources), Base.tail(τ), gplo, gphi, node, c, y, acc, g + 1)
end
@inline _s2m_groups_device(K, ::Tuple{}, ::Tuple{}, gplo, gphi, node, c, y, acc, g::Int) = acc
# The same by tiles, for groups whose sources and densities are arrays of one type each: a workgroup per
# (node, block of TPT·WG check points), TPT to a work-item, the node's sources staged in local memory
# relative to its center, WG at a time (as the evaluation by leaves, `_evaluate_leaves_kernel!`). A
# work-item per check point reading the sources from global memory ran at half the evaluation's rate of
# interactions (2.6 ms for 10⁶ points and 1352 check points a leaf on an RTX A6000).
@kernel function _s2m_tiles_kernel!(pM, @Const(nodes), @Const(centers), @Const(ysoa), lvl, @Const(gplo), @Const(gphi),
                                    sources, τ, K, nblk::Int, ::Val{D}, ::Val{nc}, ::Val{WG}, ::Val{TPT}) where {D,nc,WG,TPT}
    b = @index(Group, Linear)
    t = @index(Local, Linear)
    st_t = @localmem Tuple{eltype(eltype(sources)),eltype(eltype(τ))} (WG,)       # point and density, one element
    @inbounds begin
        q = (b - 1) ÷ nblk + 1
        k0 = ((b - 1) % nblk) * WG * TPT + 1
        N = size(ysoa, 1)
        node = Int(nodes[q])
        c = centers[node]
        ks = _leaf_slots(k0, t, Val(WG), Val(TPT))
        ys = _check_points(ysoa, ks, N, lvl, Val(D))
        accs = _leaf_zeros(_field_type(eltype(pM), Val(nc)), Val(TPT))
        for g in 1:length(sources)
            src = sources[g]
            den = τ[g]
            jlo = Int(gplo[g, node])
            jhi = Int(gphi[g, node])
            for j0 in jlo:WG:jhi
                j = j0 + t - 1
                if j <= jhi
                    st_t[t] = (src[j] - c, den[j])
                end
                @synchronize()
                m = min(WG, jhi - j0 + 1)
                for jj in 1:m
                    p = st_t[jj]
                    accs = _s2m_one(accs, K, p[1], ys, p[2])
                end
                @synchronize()
            end
        end
        for a in 1:TPT
            ks[a] <= N && _store!(view(pM, :, q), ks[a], N, accs[a])
        end
    end
end
# the check points ks of level l (past the last, the last), one source at them onto accs, and the type of a check value
@inline _check_points(ysoa, ks, N, l, ::Val{D}) where {D} = map(@inline(k -> _far_point(ysoa, min(k, N), l, Val(D))), ks)
@inline _s2m_one(accs, K, x, ys, w) = map(@inline((acc, y) -> acc + source_field(K, x, y, w)), accs, ys)
_field_type(::Type{T}, ::Val{nc}) where {T,nc} = typeof(_field_zero(T, Val(nc)))
# The kernels that move columns run over tiles of columns (`ColumnTiles`), so that no
# work-item divides at 64 bits and each moves several entries: the GPUs have no integer
# division, and a 64-bit one is a long sequence; and a work-item that moves a single entry
# caps a gather near 100 GB/s on Metal whatever its index arithmetic, where one that moves
# about 8 reaches 300-345 (a gather of columns of 24 to 256 rows, the M3 Max). A workgroup
# holds `cpg` columns side by side, `rs` work-items along each, which stride down its rows;
# a work-item takes `K` columns, `cpg` apart. Its local number is split in Int32 (at most
# 256); the column numbers and addresses are Int64. A work-item of the class scatter, whose
# entry is a sum over its run's pairs, takes one column: there more columns per work-item
# measured slower (81 ms with the entry's own work-item, 57 with one column, 150 with 8;
# the class gathers 238, 133 and 56; the M2L of Laplace3D, CubeKernelIndependent p = 8, 10⁶
# points, the M3 Max).
struct ColumnTiles
    rs::Int32                                   # work-items along a column
    cpg::Int32                                  # columns side by side in a workgroup
    K::Int32                                    # columns per work-item
    ncol::Int                                   # the columns
end
# the tiles of `ncol` columns of `n` rows, about `per` entries per work-item, the
# workgroup's size and the range of the launch
function _column_tiles(n::Int, ncol::Int, per::Int)
    passes = cld(max(n, 1), 256)                # rows of a column per work-item
    rs = cld(max(n, 1), passes)
    cpg = 256 ÷ rs
    K = max(1, per ÷ passes)
    gs = cpg * rs
    return ColumnTiles(Int32(rs), Int32(cpg), Int32(K), ncol), gs, gs * cld(ncol, cpg * K)
end
# The entries per work-item of the column tiles on a backend (`per` of `_column_tiles`;
# the class scatter takes 1 everywhere), and whether the kernels that run a workgroup per
# column whose entries are sums (`_block_scatter!`, `_pair_scatter!`,
# `_near_scatter_range!`) split a column's rows over several workgroups, one entry per
# work-item. Both are the Metal measurements' choice by default. The CUDA extension takes
# 1 and the split: on an RTX A6000 and an RTX PRO 6000 Blackwell eight entries made the
# small launches of the column moves 2-3 times slower, and a workgroup per column left
# most of the device idle when a chunk has few columns (the parent pairs' scatter 4 times
# slower on a tree of 876 leaves), the sums of every entry in the same order either way.
# The CPU backend takes the split too: the parent pairs' scatter of the Stokeslet at p = 8
# ("flow", 126 target parents, rows of 7112 entries) ran a workgroup per parent on 96
# threads of a Genoa node in 0.5 to 8.5 ms after the GEMM before it, which leaves its
# output in 96 cores' caches, and split in 0.55 to 0.6.
_tile_per(backend) = 8
_split_rows(backend) = false
_split_rows(::CPU) = true
# a work-item's first column and its first row
@inline function _tile_start(G, l, tl::ColumnTiles)
    l0 = l % Int32 - Int32(1)
    lc = l0 ÷ tl.rs
    return (G - 1) * Int(tl.cpg) * Int(tl.K) + Int(lc) + 1, Int(l0 - lc * tl.rs) + 1
end

# columns of `src` (scaled) into the columns `cols` (global node indices) of `dst`
@kernel function _scatter_cols!(dst, @Const(src), @Const(cols), α, tl::ColumnTiles)
    q, i0 = _tile_start(@index(Group, Linear), @index(Local, Linear), tl)
    @inbounds begin
        n = size(src, 1)
        for _ in 1:Int(tl.K)
            q > tl.ncol && break
            c = Int(cols[q])
            i = i0
            while i <= n
                dst[i, c] = α * src[i, q]
                i += Int(tl.rs)
            end
            q += Int(tl.cpg)
        end
    end
end
# the stacked children output of L2L (scaled) added to the partial locals of the level
# whose nodes follow column `off`: the children of a column of Y are consecutive, and so
# are their columns in Pl, so column q of Y's pll × (2^D·ng) view goes to column off + q
@kernel function _add_children!(Pl, @Const(Y), pll::Int, off::Int, α, tl::ColumnTiles)
    q, i0 = _tile_start(@index(Group, Linear), @index(Local, Linear), tl)
    @inbounds for _ in 1:Int(tl.K)
        q > tl.ncol && break
        o = (q - 1) * pll
        i = i0
        while i <= pll
            Pl[i, off+q] += α * Y[o+i]
            i += Int(tl.rs)
        end
        q += Int(tl.cpg)
    end
end
# dst[doff + g] = src[soff + g], linear indices: a range copy as a kernel (a backend's
# copyto! between device arrays is a blit that waits: 0.14 ms a call on Metal, against
# 0.01 ms for a launch)
@kernel function _copy_range!(dst, @Const(src), doff::Int, soff::Int)
    g = @index(Global, Linear)
    @inbounds dst[doff + g] = src[soff + g]
end
# gather P_sᵀ·m_s for the pairs of a class, the nb scalar expansions of a pair as
# consecutive columns: Gc[i, (q−1)nb + a] = sgn[i, f] · M[(a−1)n + idx[i, f], src[q]].
# With the log law Gc has a row more: the log term of the multipole (`mlog`; the
# source's level is the target's). Over tiles of Gc's columns.
@kernel function _class_gather!(Gc, @Const(M), @Const(src), @Const(fs), a::Int32, npk::Int32, @Const(idx), @Const(sgn),
                                @Const(mlog), ::Val{nb}, tl::ColumnTiles) where {nb}
    col, i0 = _tile_start(@index(Group, Linear), @index(Local, Linear), tl)
    @inbounds begin
        n = size(idx, 1)
        r = size(Gc, 1)
        for _ in 1:Int(tl.K)
            col > tl.ncol && break
            c0 = (col - 1) % Int32                      # (q − 1)·nb + blk − 1
            q = c0 ÷ Int32(nb) + Int32(1)
            blk = Int(c0 % Int32(nb)) + 1
            o = (col - 1) * r
            i = i0
            if q <= npk
                p = Int(a) + Int(q) - 1
                s = Int(src[p])
                f = Int(fs[p])
                m0 = (blk - 1) * n
                while i <= r
                    Gc[o+i] = i <= n ? sgn[i, f] * M[m0+Int(idx[i, f]), s] : mlog[s]
                    i += Int(tl.rs)
                end
            else                                        # a padding column
                while i <= r
                    Gc[o+i] = zero(eltype(Gc))
                    i += Int(tl.rs)
                end
            end
            col += Int(tl.cpg)
        end
    end
end
# mlog[i] = logs[level of i] · Σₖ M[k, i]
@kernel function _multipole_log!(mlog, @Const(M), @Const(level), @Const(logs))
    i = @index(Global, Linear)
    @inbounds begin
        s = zero(eltype(mlog))
        for k in 1:size(M, 1)
            s += M[k, i]
        end
        mlog[i] = logs[Int(level[i])] * s
    end
end
# scatter P_t·y_q into the targets (the nodes `off + rtgt`): (P_t y)[j] = sgn_t[inv[j]] ·
# y[inv[j]] over the run's pairs that fall in the chunk, times the scale of the target's
# level; the fourth block of the Stokes method also takes the coupling o·Φ of the pair's
# offset. A work-item owns its entries; over tiles of the columns (run of the chunk t,
# block blk), (t − 1)·nb + blk, of n = size(Yc, 1) entries j.
@kernel function _class_scatter!(Pl, @Const(Yc), @Const(rtgt), @Const(rptr), @Const(fs), a::Int32, npk::Int32, r1::Int32,
                                 @Const(inv), @Const(sgn), @Const(offs), @Const(level), @Const(scale), off::Int, ::Val{nb},
                                 tl::ColumnTiles) where {nb}
    g, j0 = _tile_start(@index(Group, Linear), @index(Local, Linear), tl)
    @inbounds begin
        n = size(Yc, 1)
        for _ in 1:Int(tl.K)
            g > tl.ncol && break
            g0 = (g - 1) % Int32
            t = Int(g0 ÷ Int32(nb)) + 1
            blk = Int(g0 % Int32(nb)) + 1
            run = Int(r1) + t - 1
            node = off + Int(rtgt[run])
            sc = scale[Int(level[node])]
            p0 = max(Int(rptr[run]), Int(a))
            p1 = min(Int(rptr[run+1]) - 1, Int(a) + Int(npk) - 1)
            o = (blk - 1) * n
            j = j0
            while j <= n
                acc = zero(eltype(Pl))
                for p in p0:p1
                    f = Int(fs[p])
                    i = Int(inv[j, f])
                    col = (p - Int(a)) * nb + blk
                    v = Yc[i, col]
                    if nb == 4 && blk == 4
                        w = offs[f]
                        v += w[1] * Yc[i, col-3] + w[2] * Yc[i, col-2] + w[3] * Yc[i, col-1]
                    end
                    acc += sgn[i, f] * v
                end
                Pl[o+j, node] += sc * acc
                j += Int(tl.rs)
            end
            g += Int(tl.cpg)
        end
    end
end

# ---- backend hooks ----

# C = A·B on the device: `mul!`, or a backend's own call where `mul!` costs more than
# the product's launch (the CUDA extension: cuBLAS with α and β kept on the device,
# where CUDA.jl's `mul!` allocates and uploads both for every product)
_gemm!(C, A, B) = mul!(C, A, B)
# C += A·B (β = 1)
_gemm_add!(C, A, B) = mul!(C, A, B, true, true)
# On the CPU backend a large product goes over Julia threads, BLAS on one thread, each task one BLAS call on a block
# of C (`_split_gemm!`), as the host box code's products do (`_host_by_threads`, the same switch): BLAS's threads
# serve one call poorly on many cores. At the box code's shapes (24 MB to 405 MB operators, 128 to 8000 columns)
# the split ran at 1.5 to 3.5 times the rate of BLAS's threads, 2.0 to 4.0 TFlop/s against 0.7 to 1.3 on 96
# threads of a Genoa node (BLAS on 24), 1.2 to 3.0 against 0.7 to 1.3 on 64 of an Icelake one (BLAS on 16), but
# for the few columns of the smallest (257 × 6912 by 6912 × 128: 0.97 against 0.29 there, 0.47 against 0.36 here;
# bench/method_comparison/ka_cpu_gemm_split.jl). Not inside another threaded loop, below `_SPLIT_FLOPS[]` per
# thread, nor with Accelerate (the matrix units, which threads would share). On host matrices and views of them: the
# black box's compressed M2L multiplies views of its buffers' columns, which went to one BLAS call, and under the
# passes' BLAS hold (`_passes_held`) to one thread (its passes on 10⁶ uniform points, Stokeslet at p = 6, took 2470 ms
# against 65 on 94 threads of a Genoa node, 1600 against 157 on 64 of an Icelake one).
const _HostMatrix{T} = Union{Matrix{T},SubArray{T,2,Matrix{T}}}
_gemm!(C::_HostMatrix{T}, A::_HostMatrix{T}, B::_HostMatrix{T}) where {T<:LinearAlgebra.BlasFloat} =
    _split_gemm_ok(C, A) ? _split_gemm!(C, A, B, false) : mul!(C, A, B)
_gemm_add!(C::_HostMatrix{T}, A::_HostMatrix{T}, B::_HostMatrix{T}) where {T<:LinearAlgebra.BlasFloat} =
    _split_gemm_ok(C, A) ? _split_gemm!(C, A, B, true) : mul!(C, A, B, true, true)
const _SPLIT_FLOPS = Ref(1 << 22)
# An application's buffer zeroed: `fill!`, a launch on a device; on the CPU one thread fills at 9 to 28 GB/s (64
# cores of an Icelake node, 96 of a Genoa one) against 107 to 402 over the Julia threads, so a large array goes over
# them (`bench/method_comparison/ka_cpu_gather.jl`)
_zero!(A) = fill!(A, zero(eltype(A)))
function _zero!(A::Array{T}) where {T}
    n = length(A)
    nt = Threads.nthreads()
    (n < 1 << 19 || nt == 1 || _in_threaded_loop()) && return fill!(A, zero(T))
    b = cld(n, nt)
    v = vec(A)
    @_threads for t in 1:nt
        fill!(view(v, (t-1)*b+1:min(t * b, n)), zero(T))
    end
    return A
end
# With BLAS held at one thread (the device box code's application on the CPU backend, as the host box code's), a
# product of `_SPLIT_HELD` flops or more splits, and one thread takes the rest: at the box code's shapes on 96
# threads of a Genoa node a product of 6 to 24 MFlop took 0.08 to 0.4 ms on one thread, 0.35 split (a threaded loop
# there costs 0.3 ms however few its tasks, waking the threads), 0.12 to 0.38 on 48 of BLAS's threads, which in an
# application stalled at times for 2 to 29 ms (a thread of theirs descheduled among the Julia and POCL threads).
const _SPLIT_HELD = Ref(1 << 24)
function _split_gemm_ok(C, A)
    nt = Threads.nthreads()
    nt > 1 && !_in_threaded_loop() && _host_by_threads(:auto) || return false
    f = 2.0 * size(C, 1) * size(A, 2) * size(C, 2)
    return f >= (_blas_threads() == 1 ? _SPLIT_HELD[] : nt * _SPLIT_FLOPS[])
end
# The blocks: rb row blocks × cb column blocks, at most a task a thread. By columns, at least 8 a task, and about 128
# where the product has few, the rest of the threads on its rows (at least 32 a block): a task of fewer columns
# streams its block of A for little work (on 94 threads of a Genoa node, the near field's products of a few hundred
# pairs, 1278 × 10200 by 288 columns, took 7.2 ms in 4 × 23 blocks of 13 columns and 3.2 in 47 × 2; 426 × 11475 by
# 1024, 5.4 in 1 × 94 and 3.9 in 12 × 7; "flow" at 1e-5 took 124 ms an application with the host's near field, 108
# so). By rows too where A exceeds 64 MB (about √threads blocks of at least 256 rows: flow's 10224 × 1275 and
# 7112 × 7112 operators at 3.4 to 4.0 TFlop/s against 2.3 to 2.4 by columns alone).
function _split_gemm_blocks(m::Int, k::Int, n::Int, bytesA::Int, nt::Int)
    rb = bytesA > 64 << 20 ? clamp(m ÷ 256, 1, isqrt(nt)) : 1
    cb = min(clamp(n ÷ 8, 1, nt ÷ rb), max(1, round(Int, n / 128)))
    rb = clamp(nt ÷ cb, rb, max(1, m ÷ 32))
    cb = clamp(nt ÷ rb, 1, max(1, n ÷ 8))
    return rb, cb
end
function _split_gemm!(C, A, B, add::Bool)
    m, n = size(C)
    rb, cb = _split_gemm_blocks(m, size(A, 2), n, sizeof(A), Threads.nthreads())
    mb, nb = cld(m, rb), cld(n, cb)
    @_threads blas for t in 1:rb*cb
        i, j = (t - 1) % rb, (t - 1) ÷ rb               # consecutive tasks share a block of columns
        r = i*mb+1:min((i + 1) * mb, m)
        c = j*nb+1:min((j + 1) * nb, n)
        isempty(r) || isempty(c) || mul!(view(C, r, c), view(A, r, :), view(B, :, c), true, add)
    end
    return C
end
# Whether the device's GEMM reads its output at β = 0, so that the buffers it writes
# are zeroed before an application (below). Metal's does; BLAS and cuBLAS do not, and
# the CUDA extension says so. Unknown backends are taken to. On the CPU backend the
# products are `mul!`, BLAS's or Julia's generic one, neither of which reads C at β = 0;
# the fills cost the box code 3–14% of an application there (16 cores of a Cascade Lake
# workstation: 0.45–42 ms against 16–1105).
_gemm_reads_output(A) = true
_gemm_reads_output(A::AbstractArray) = !(get_backend(A) isa CPU)

# ---- the passes ----

# A buffer a GEMM writes (β = 0) is zeroed before its first GEMM of an application.
# Metal's default matrix multiply (an MPSGraph forming α·A·B + β·C) reads C even for
# β = 0, so a non-finite value left by one application would survive into every later
# one (0·NaN = NaN). BLAS and cuBLAS do not read C there. A fill is a launch (7 μs on
# the M3 Max), so only the buffers an application writes are filled: those of the
# translations here, those of a leaf step by the step (`_pinv_apply!`), and none on a
# backend whose GEMM does not read them (`_gemm_reads_output`).
function _zero_gemm_outputs!(plan::DevicePlan)
    _gemm_reads_output(plan.multipoles) || return plan
    L = plan.nlevels
    for l in 3:L-1
        fill!(plan.tM[l], zero(eltype(plan.tM[l])))
    end
    for l in 4:L
        fill!(plan.Y[l], zero(eltype(plan.Y[l])))
    end
    for A in values(plan.Yc)
        fill!(A, zero(eltype(A)))
    end
    for A in values(plan.Zc)
        fill!(A, zero(eltype(A)))
    end
    plan.blocks === nothing || _zero_gemm_outputs!(plan.blocks)
    return plan
end

# out = V·(s·S⁻¹·Uᴴ)·X: two GEMMs, the scales folded into the left factor at the plan
# (`_pinv_left`; they were a broadcast each, 0.6 ms of a cube matvec on clustered points)
function _pinv_apply!(out, Uh, V, X, tmp)
    _gemm_reads_output(out) && (fill!(tmp, zero(eltype(tmp))); fill!(out, zero(eltype(out))))
    _gemm!(tmp, Uh, X)
    _gemm!(out, V, tmp)
    return out
end
# s·S⁻¹·Uᴴ of a pseudo-inverse P on the device, formed in its own precision (the rows of Uᴴ
# scaled: a product of it rounds as Uᴴ's would, scaled after), one copy per scale
_pinv_left(c, P, s, to, ::Type{T}) where {T} =
    _device_memo(() -> to(Matrix{T}((s .* P.invS) .* P.Uh)), c, (:pinv_left, objectid(P), Float64(s), to, T))

"""
    device_build_expansions!(plan::DevicePlan, ds; sorted=false)

The upward and downward passes on the device from the device state `ds`
(sources and densities): fills `plan.multipoles`, `plan.plocals` and
`plan.locals`, the last of which the evaluation kernel reads.
"""
function device_build_expansions!(plan::DevicePlan, ds; sorted::Bool=false)
    ds = sorted ? (sources=_group_tuple(ds.sources), τ=_group_tuple(ds.τ)) : _sorted_inputs(plan, ds)
    return _device_build_expansions!(plan, ds, true)
end
# from inputs in the tree's order; `empty`: the translations to the targets without
# points too (the empty leaves' locals are needed only away from the points)
# (on the CPU backend BLAS on one thread throughout, as the host's passes: `_passes_held`)
function _device_build_expansions!(plan::DevicePlan, ds, empty::Bool)
    _zero!(plan.locals)
    return @_blas_scope _passes_held(get_backend(plan.multipoles) isa CPU) do
        _device_passes!(plan, (l, backend) -> _device_s2m!(plan, ds, l, backend),
                        (l, backend) -> _device_leaf_locals!(plan, l, backend); empty=empty)
    end
end
# the leaf step of the upward pass from point sources: the multipoles of the
# childless nodes of level l into plan.Mup[l]
function _device_s2m!(plan::DevicePlan{D}, ds, l::Int, backend) where {D}
    dev = plan.dev
    K = dev.kernel
    nq = length(plan.s2m_nodes[l])
    if plan.pinv
        pM = plan.pM[l]
        ysoa = dev.far.ysoa
        nc = ncomp(K, Val(D))
        if _local_tiles(backend) && _homogeneous_groups(ds.sources, ds.τ)
            nblk = cld(size(ysoa, 1), _LEAF_WG * _LEAF_TPT)
            _s2m_tiles_kernel!(backend, _LEAF_WG)(pM, plan.s2m_nodes[l], dev.centers, ysoa, l, dev.gplo, dev.gphi, ds.sources,
                                                  ds.τ, K, nblk, Val(D), Val(nc), Val(_LEAF_WG), Val(_LEAF_TPT);
                                                  ndrange=_LEAF_WG * nblk * nq)
        else
            _s2m_kernel!(backend, 256)(pM, plan.s2m_nodes[l], dev.centers, ysoa, l, dev.gplo, dev.gphi,
                                       ds.sources, ds.τ, K, Val(D), Val(nc); ndrange=nq * size(ysoa, 1))
        end
        _pinv_apply!(plan.Mup[l], plan.Uh_up[l], plan.V_up[l], pM, plan.tup[l])
    elseif dev.far isa DeviceChebyshev
        _device_s2m_cheb!(plan, ds, l, backend)
    elseif _local_tiles(backend)
        p = dev.far.p
        S, WG, R = _s2m_harmonic_shape(p, plan.nb, eltype(plan.Mup[l]))
        _s2m_harmonic_local_kernel!(backend, WG)(plan.Mup[l], plan.s2m_nodes[l], dev.centers, dev.level, dev.far, dev.gplo,
                                                 dev.gphi, ds.sources, ds.τ, Val(plan.nb), Val(p), Val(S), Val(R); ndrange=nq * WG)
    else
        _s2m_harmonic_kernel!(backend, 256)(plan.Mup[l], plan.s2m_nodes[l], dev.centers, dev.level, dev.far, dev.gplo, dev.gphi,
                                            ds.sources, ds.τ, Val(plan.nb); ndrange=nq * (dev.far.p + 1))
    end
    return plan
end
# the leaf step of the downward pass for point targets: the densities the evaluation
# reads (plan.locals), from the partial locals of the level's leaves in plan.pLq[l]
function _device_leaf_locals!(plan::DevicePlan, l::Int, backend)
    nq = length(plan.leaf_nodes[l])
    Lc = plan.locals
    if plan.pinv
        _pinv_apply!(plan.Ldn[l], plan.Uh_dn[l], plan.V_dn[l], plan.pLq[l], plan.tdn[l])
        tl, gs, nr = _column_tiles(plan.nloc, nq, _tile_per(backend))
        _scatter_cols!(backend, gs)(Lc, plan.Ldn[l], plan.leaf_nodes[l], one(eltype(Lc)), tl; ndrange=nr)
    else                                # the locals are the partial locals
        tl, gs, nr = _column_tiles(plan.pll, nq, _tile_per(backend))
        _scatter_cols!(backend, gs)(Lc, plan.pLq[l], plan.leaf_nodes[l], one(eltype(Lc)), tl; ndrange=nr)
    end
    return plan
end
# The passes, with their leaf steps as arguments, where the data enter and leave:
# `leaf_multipoles!(l, backend)` fills plan.Mup[l] for the childless nodes of level l,
# and `leaf_locals!(l, backend)` takes the partial locals of its leaves from
# plan.pLq[l]. The box code's are GEMMs on its leaves' densities and potentials.
# `sync`: wait for the device after each pass; the stream orders the passes without,
# and a backend that captures the launches to replay them (CUDA's graphs) must not wait.
# `m2l!(backend)`: the translations of all levels in place of the plan's own merged
# ones (the box code's by parent pairs, `BlockM2L`). `empty`: also the plan's
# translations to targets without points (`elists`).
function _device_passes!(plan::DevicePlan{D}, leaf_multipoles!::LM, leaf_locals!::LL; sync::Bool=true,
                         m2l!::M2=nothing, empty::Bool=true) where {D,LM,LL,M2}
    backend = get_backend(plan.multipoles)
    nch = 1 << D
    L = plan.nlevels
    Nm, pml, pll = plan.nm, plan.pml, plan.pll
    Mp = plan.multipoles
    _zero!(Mp)
    _zero_gemm_outputs!(plan)
    # upward
    for l in L:-1:3
        nq = length(plan.s2m_nodes[l])
        if nq > 0
            leaf_multipoles!(l, backend)
            tl, gs, nr = _column_tiles(Nm, nq, _tile_per(backend))
            _scatter_cols!(backend, gs)(Mp, plan.Mup[l], plan.s2m_nodes[l], one(eltype(Mp)), tl; ndrange=nr)
        end
        l < L && _m2m_level!(plan.dev.far, plan, l, backend)
    end
    sync && synchronize(backend)
    # downward
    Pl = plan.plocals
    _zero!(Pl)
    length(plan.mlog) > 1 && _multipole_log!(backend, 256)(plan.mlog, Mp, plan.dev.level, plan.level_log; ndrange=length(plan.mlog))
    # The translations read the multipoles only, so those of all levels can go first
    # (one list, where the levels share their operators); L2L then adds each level's
    # finished partial locals to its children's.
    if plan.merged
        m2l! === nothing ? _device_m2l!(plan, 3, backend, empty) : m2l!(backend)
    end
    for l in 3:L
        l > 3 && _l2l_level!(plan.dev.far, plan, l, backend)
        plan.merged || _device_m2l!(plan, l, backend, empty)
        # the densities of the level's real leaves only (the propagation runs on the partials)
        nq = length(plan.leaf_nodes[l])
        if nq > 0
            tl, gs, nr = _column_tiles(pll, nq, _tile_per(backend))
            _gather_cols!(backend, gs)(plan.pLq[l], Pl, plan.leaf_nodes[l], tl; ndrange=nr)
            leaf_locals!(l, backend)
        end
    end
    sync && synchronize(backend)
    return plan
end
# the dense translations of the list in the slot of level l (all levels' if merged):
# per chunk of a class, the signed-permutation gather, one GEMM (two with low-rank
# factors) and the target-owned scatter into the partial locals
function _device_m2l!(plan::DevicePlan, l::Int, backend, empty::Bool=true)
    plan.blocks === nothing || _block_m2l!(plan.blocks, plan, backend, l)   # (merged: l is 3)
    _device_m2l!(plan, l, plan.lists[l], plan.chunks[l], backend)
    empty && _device_m2l!(plan, l, plan.elists[l], plan.echunks[l], backend)
    plan.blocks === nothing || _m2l_finish!(plan.blocks, plan, backend, l, empty)
    return plan
end
_m2l_finish!(::Any, plan, backend, l::Int, empty::Bool) = plan     # a method's own step after the lists
function _device_m2l!(plan::DevicePlan, l::Int, li::DeviceLevelLists, chunks::Vector{ClassChunk}, backend)
    Mp, Pl = plan.multipoles, plan.plocals
    for ch in chunks
        Gc, Yc = plan.Gc[ch.len], plan.Yc[ch.len]
        tl, gs, nr = _column_tiles(size(Gc, 1), size(Gc, 2), _tile_per(backend))
        _class_gather!(backend, gs)(Gc, Mp, li.src, li.f, Int32(ch.a), Int32(ch.npk), plan.idx, plan.sgn, plan.mlog, Val(plan.nb), tl;
                                    ndrange=nr)
        if isempty(plan.M2Lb[l])
            _gemm!(Yc, plan.M2Lc[l][ch.class], Gc)
        else                                    # low-rank: A·(Bt·Gc)
            Z = plan.Zc[(ch.class, ch.len)]
            _gemm!(Z, plan.M2Lb[l][ch.class], Gc)
            _gemm!(Yc, plan.M2Lc[l][ch.class], Z)
        end
        nt = ch.r2 - ch.r1 + 1
        tl, gs, nr = _column_tiles(size(Yc, 1), plan.nb * nt, 1)
        _class_scatter!(backend, gs)(Pl, Yc, li.rtgt, li.rptr, li.f, Int32(ch.a), Int32(ch.npk), Int32(ch.r1), plan.inv, plan.sgn_t,
                                     plan.offs, plan.dev.level, plan.m2l_scale, plan.lo[l] - 1, Val(plan.nb), tl; ndrange=nr)
    end
    return plan
end
# M2M and L2L of one level: one GEMM (the Stokes harmonic method in its dense
# block form; the blockwise application of m2m_apply! was measured slower here)
_device_m2m!(plan::DevicePlan, l::Int, B, ng::Int, backend) = (_gemm!(plan.tM[l], plan.M2M[l], B); plan)
_device_l2l!(plan::DevicePlan, l::Int, G, ng::Int, backend) = (_gemm!(plan.Y[l], plan.L2L[l-1], G); plan)
# M2M of the children of level l + 1 into their parents (the children's columns copied into a block, a GEMM,
# the products into the parents), and L2L of the parents of level l into their children (the parents gathered,
# a GEMM, the products added); a method's far field (`far`) may have its own (the black box's)
function _m2m_level!(far, plan::DevicePlan{D}, l::Int, backend) where {D}
    nch = 1 << D
    Nm, Mp = plan.nm, plan.multipoles
    ng = plan.nl[l+1] ÷ nch
    B = plan.B[l]
    _copy_range!(backend, 256)(B, Mp, 0, (plan.lo[l+1] - 1) * Nm; ndrange=nch * Nm * ng)
    _device_m2m!(plan, l, B, ng, backend)
    tl, gs, nr = _column_tiles(Nm, ng, _tile_per(backend))
    _scatter_cols!(backend, gs)(Mp, plan.tM[l], plan.group_parent[l+1], eltype(Mp)(plan.m2m_scale[l]), tl; ndrange=nr)
    return plan
end
function _l2l_level!(far, plan::DevicePlan{D}, l::Int, backend) where {D}
    nch = 1 << D
    pll, Pl = plan.pll, plan.plocals
    ng = plan.nl[l] ÷ nch
    G = plan.G[l]
    tl, gs, nr = _column_tiles(pll, ng, _tile_per(backend))
    _gather_cols!(backend, gs)(G, Pl, plan.group_parent[l], tl; ndrange=nr)
    _device_l2l!(plan, l, G, ng, backend)
    tl, gs, nr = _column_tiles(pll, nch * ng, _tile_per(backend))
    _add_children!(backend, gs)(Pl, plan.Y[l], pll, plan.lo[l] - 1, eltype(Pl)(plan.l2l_scale[l-1]), tl; ndrange=nr)
    return plan
end
# columns `cols` (global) of `src` into the columns of `dst`
@kernel function _gather_cols!(dst, @Const(src), @Const(cols), tl::ColumnTiles)
    q, i0 = _tile_start(@index(Group, Linear), @index(Local, Linear), tl)
    @inbounds begin
        n = size(dst, 1)
        for _ in 1:Int(tl.K)
            q > tl.ncol && break
            c = Int(cols[q])
            i = i0
            while i <= n
                dst[i, q] = src[i, c]
                i += Int(tl.rs)
            end
            q += Int(tl.cpg)
        end
    end
end

"""
    device_matvec!(out, plan::DevicePlan, ds; output=Potential(), sorted=false, empty_leaves=false)

Expansions on the device and the self evaluation at the sources, `out` in the
original order. The translations to the leaves without points, whose locals only an
evaluation away from the points reads, are skipped (half the pairs of points on a
curve), and those locals hold a NaN. With `empty_leaves=true` the matvec computes
them too, so that `plan.locals` serve `evaluate!` at other targets afterwards, as
after `device_build_expansions!`.
"""
function device_matvec!(out::AbstractVector, plan::DevicePlan, ds; output=Potential(), sorted::Bool=false,
                        empty_leaves::Bool=false)
    ngroups(plan.dev) == 1 || throw(ArgumentError("several groups: pass one output vector per group (a tuple)"))
    return device_matvec!((out,), plan, ds; outputs=(output,), sorted=sorted, empty_leaves=empty_leaves)[1]
end
"""
    device_matvec!(outs::Tuple, plan, ds; outputs=(Potential(), …), sorted=false, empty_leaves=false)

With groups: `ds = (sources=(xs₁, …), τ=(τ₁, …))` (a group with `nothing` densities
is targets only), one output array per group (`nothing` for a group whose output
is not wanted), one output type per group.
"""
function device_matvec!(outs::Tuple, plan::DevicePlan, ds; outputs::Tuple=ntuple(_ -> Potential(), length(outs)), sorted::Bool=false,
                        empty_leaves::Bool=false)
    G = ngroups(plan.dev)
    length(outs) == G == length(outputs) || throw(DimensionMismatch("expected $G outputs"))
    ds = sorted ? (sources=_group_tuple(ds.sources), τ=_group_tuple(ds.τ)) : _sorted_inputs(plan, ds)
    _device_build_expansions!(plan, ds, empty_leaves)
    dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
    leaves = _eval_leaves(plan)
    !empty_leaves && _skips_empty(plan) && _mark_empty!(get_backend(plan.locals), 256)(plan.locals, leaves, plan.dev.gplo, plan.dev.gphi;
                                                                     ndrange=length(leaves))
    for g in 1:G
        outs[g] === nothing || _evaluate_leaves!(outs[g], plan.dev, _eval_items(plan, g), dsl, g; output=outputs[g])
    end
    synchronize(get_backend(plan.multipoles))
    return outs
end
# The locals of the leaves without points after a matvec, which skipped their translations:
# a NaN in each, so that an evaluation away from the points from them shows it
@kernel function _mark_empty!(locals, @Const(leaves), @Const(gplo), @Const(gphi))
    k = @index(Global, Linear)
    @inbounds begin
        i = Int(leaves[k])
        empty = true
        for g in 1:size(gplo, 1)
            empty &= gphi[g, i] < gplo[g, i]
        end
        empty && (locals[1, i] = eltype(locals)(NaN))
    end
end
# whether a plan has translations to targets without points, which a matvec skips: in its class
# lists, or in a method's own (the compressed ones' `elists`)
_skips_empty(plan::DevicePlan) = any(!isempty, plan.echunks) || _skips_empty(plan.blocks)
_skips_empty(::Any) = false
# the plan's real leaves of all levels, for the evaluation by leaves (kept with the plan's buffers)
_eval_leaves(plan::DevicePlan) = get!(() -> reduce(vcat, plan.leaf_nodes), plan.scratch, :eval_leaves)
# The work items of the self evaluation of group g (kept with the plan's buffers): the passes of
# WG·TPT targets of the leaves with targets of the group, as (leaf, first target), the heaviest first
# (by the points of the leaf's colleagues). A workgroup a leaf left the leaves beside refined
# regions, whose colleagues hold many leaves' points, to run alone at the end: the heaviest
# 6.8 times the mean leaf's work for 10⁶ points on a circle at ppl 800, 13 times clustered, their
# passes 3.3 and 3.0 times the mean pass's.
function _eval_items(plan::DevicePlan, g::Int)
    return get!(plan.scratch, (:eval_items, g)) do
        dev = plan.dev
        leaves = _eval_leaves(plan)
        n = length(leaves)
        cost, nt, q1 = similar(leaves, n), similar(leaves, n), similar(leaves, n)
        n > 0 && _leaf_costs!(get_backend(leaves), 256)(cost, nt, q1, leaves, dev.colleagues, dev.gplo, dev.gphi, Int32(g);
                                                        ndrange=n)
        c, t, f, lv = Array(cost), Array(nt), Array(q1), Array(leaves)
        P = _LEAF_WG * _LEAF_TPT
        order = sortperm(c; rev=true)
        ileaf = Int32[]; iq0 = Int32[]
        for k in order, q0 in f[k]:P:f[k]+t[k]-1
            push!(ileaf, lv[k]); push!(iq0, q0)
        end
        di, dq = similar(leaves, length(ileaf)), similar(leaves, length(iq0))
        copyto!(di, ileaf); copyto!(dq, iq0)
        (di, dq)
    end
end
# per leaf: the points of its colleagues over the groups, its targets in group g and the first of them
@kernel function _leaf_costs!(cost, nt, q1, @Const(leaves), @Const(colleagues), @Const(gplo), @Const(gphi), g::Int32)
    k = @index(Global, Linear)
    @inbounds begin
        i = Int(leaves[k])
        c = Int32(0)
        for a in 1:size(colleagues, 1)
            node = Int(colleagues[a, i])
            node == 0 && continue
            for h in 1:size(gplo, 1)
                c += max(Int32(0), Int32(gphi[h, node]) - Int32(gplo[h, node]) + Int32(1))
            end
        end
        cost[k] = c
        nt[k] = max(Int32(0), Int32(gphi[g, i]) - Int32(gplo[g, i]) + Int32(1))
        q1[k] = Int32(gplo[g, i])
    end
end
# the sources and densities gathered into the tree's order by `perm`, into buffers
# the plan keeps per element type (`sorted=true` on the entry points takes inputs
# already in that order, as `device_state` provides them)
function _sorted_inputs(plan::DevicePlan, ds)
    srcs = _group_tuple(ds.sources)
    τs = _group_tuple(ds.τ)
    G = ngroups(plan.dev)
    length(srcs) == G == length(τs) || throw(DimensionMismatch("expected $G groups of sources and densities"))
    sources = ntuple(g -> _gather_input!(plan, :sources, g, srcs[g]), G)
    τ = ntuple(g -> _gather_input!(plan, :τ, g, τs[g]), G)
    return (sources=sources, τ=τ)
end
_gather_input!(plan::DevicePlan, name::Symbol, g::Int, ::Nothing) = nothing
function _gather_input!(plan::DevicePlan, name::Symbol, g::Int, x)
    perm = plan.dev.gperm[g]
    length(x) == length(perm) || throw(DimensionMismatch("expected $(length(perm)) entries in group $g"))
    key = (name, g, typeof(x))
    buf = get(plan.scratch, key, nothing)
    if buf === nothing || length(buf) != length(x)
        buf = similar(x)
        plan.scratch[key] = buf
    end
    _gather_perm!(get_backend(buf), 256)(buf, x, perm; ndrange=length(x))
    return buf
end
