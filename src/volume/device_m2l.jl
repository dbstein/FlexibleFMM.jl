# The translations of the device box code by parent pairs. The far pairs of a box are
# the children of its parent's colleagues that are not its neighbours, so every pair
# belongs to a pair (P, Q) of colleagues, P the target's parent and Q the source's;
# P and its colleague Q exchange the translations of all their children at once,
#
#   Pl[children of P] += B_O · M[children of Q],    O the offset of Q from P,
#
# B_O the 2^D × 2^D blocks of the translations between the children (n × n each, the
# multipole length n), a zero block where two children are neighbours (19 of the 208
# child pairs a box makes with its parent's colleagues in 3D). The children of a node
# are consecutive, so a block of multipoles is one stretch of their array. Under the
# symmetries of the cube lattice (`operators/symmetry.jl`) an element g taking the
# class's offset O_c to O permutes the children of P and of Q alike, and
# B_O = Π_g·B_{O_c}·Π_gᵀ, Π_g that permutation of the blocks times the signed
# permutation P_g of a multipole's entries: one operator per class of the 3^D − 1
# colleague offsets (a face, an edge and a corner in 3D), a gather of the source
# block through Π_gᵀ, one GEMM and a target-owned scatter through Π_g, as the
# translations by class of the device plan (`_device_m2l!`), whose pair is now a pair
# of parents.
#
# Against the pairs of children: a pair moves a block of 2^D·n values instead of a
# multipole of n, for about 2^D·189/208 child pairs (7 in 3D), so the gather and the
# scatter move a seventh of the data; and the GEMMs' inner dimension is 2^D·n, at
# which cuBLAS runs at 18 to 20 TFLOP/s on an RTX A6000 against 13 at n (p = 6, 152).
# The zero blocks add 9% to the products. It needs a tree without ghosts whose nodes
# all have sources, as a box code's (a ghost takes no translations, a sourceless node
# gives none), one operator set for all levels up to a scale (a homogeneous kernel),
# and partial locals as long as multipoles (the cube method).

"""
    BlockM2L

The translations of a box code's tree by parent pairs, on the device: per class of
colleague offsets the operator `B` (`2^D·n × 2^D·n`); per colleague offset the
signed permutation of a block (`idx`, `sgn`, and `inv` for the scatter); the pairs
class-major, each target's consecutive (`src` the first child of the source parent,
`f` the offset), and their runs (`rtgt` the first child of the target parent, `rptr`
its pairs, `rscale` the scale of its children's level); the chunks of the GEMMs and
their buffers.
"""
struct BlockM2L{M,MI,MB,VI,V}
    B::Vector{M}
    idx::MI; inv::MI; sgn::MB
    src::VI; f::VI
    rtgt::VI; rptr::VI; rscale::V
    chunks::Vector{ClassChunk}
    Gc::Dict{Int,M}; Yc::Dict{Int,M}
end

# whether the translations of `m` on a tree of L levels can go by parent pairs, and the bytes of their operators
function _block_m2l_applies(m, L::Int, merge_levels::Bool)
    K = m.kernel
    return m isa CubeKernelIndependent && covariant(K) && homogeneity(K) !== nothing && merge_levels && L >= 3 &&
           partial_local_length(m) == multipole_length(m)
end
_block_m2l_bytes(m, ::Val{D}, ::Type{TO}) where {D,TO} = length(_parent_classes(Val(D))[1]) * ((1 << D) * multipole_length(m))^2 * sizeof(TO)
# The most bytes their operators may take on a backend: 512 MiB, and on the CPU in Float64 an eighth of the memory
# (`_device_memory`). In Float32 the cap holds everywhere: the Stokeslet at p = 8 (607 MB) by parent pairs tripled the
# far field's rounding on an RTX A6000 (`DeviceBoxCode`). On 16 cores of a Cascade Lake workstation, in Float64, its
# operators (1.2 GB) took the box code's passes from 483 ms with the plan's lists to 278 ("flow", the box code bench's
# Stokeslet at tol 1e-5), the same to 3e-14.
_block_m2l_cap(backend, ::Type{TO}) where {TO} = backend isa CPU && real(TO) === Float64 ? max(1 << 29, _device_memory(backend) ÷ 8) : 1 << 29
_block_m2l_fits(m, ::Val{D}, ::Type{TO}, to) where {D,TO} = _block_m2l_bytes(m, Val(D), TO) <= _block_m2l_cap(get_backend(to(zeros(TO, 1))), TO)

# the classes of the colleague offsets (the slots but the box's own): their canonical offsets, and per slot its class
function _parent_classes(::Val{D}) where {D}
    cols = colleague_offsets(Val(D))
    self = self_colleague_slot(Val(D))
    reps = SVector{D,Int}[]
    class = zeros(Int, length(cols))
    for k in eachindex(cols)
        k == self && continue
        r = canonical_offset(SVector{D,Int}(cols[k]))
        c = findfirst(==(r), reps)
        c === nothing && (push!(reps, r); c = length(reps))
        class[k] = c
    end
    return reps, class
end

# The operators of the classes, in the kernel's precision: block (a, b) the translation from child b of the
# colleague at the class's offset to child a, at the width `w` of the children (zero for neighbours)
function _block_operators(K, e, w::R, reps::Vector{SVector{D,Int}}) where {D,R}
    chs = child_offsets(Val(D))
    n = length(e.small) * ncomp(K, Val(D)) + ((has_flux_source(K) || pins_pressure(K)) ? 1 : 0)
    nc = length(chs)
    cache = Dict{SVector{D,Int},Matrix{R}}()
    return map(reps) do O
        B = zeros(R, nc * n, nc * n)
        for a in 1:nc, b in 1:nc
            d = 2 * O + chs[b] - chs[a]
            is_far_offset(d) || continue
            A = get!(() -> _cube_m2l_matrix(K, e, w, d), cache, d)
            size(A) == (n, n) || throw(DimensionMismatch("a translation of $(size(A)) against multipoles of $n"))
            B[(a-1)*n+1:a*n, (b-1)*n+1:b*n] .= A
        end
        B
    end
end

# The signed permutation Π_g of a block for each colleague slot (zeros at the box's own): g the element taking the
# slot's class's offset to the slot's, entry (b, j) of a block to (π_g(b), ι_g(j)) with the sign of ι_g's entry j:
# (Π_gᵀ·m)[r] = sgn[r]·m[idx[r]]
function _block_permutations(K, p::Int, embed::Vector{Int}, n::Int, ::Val{D}) where {D}
    G = hyperoctahedral_group(Val(D))
    cols = colleague_offsets(Val(D))
    chs = child_offsets(Val(D))
    nc = length(chs)
    reps, class = _parent_classes(Val(D))
    aug = has_flux_source(K) || pins_pressure(K)
    idx = zeros(Int32, nc * n, length(cols)); sgn = zeros(Int8, nc * n, length(cols)); inv = zeros(Int32, nc * n, length(cols))
    for k in eachindex(cols)
        class[k] == 0 && continue
        o = SVector{D,Int}(cols[k])
        g = G[findfirst(R -> R(reps[class[k]]) == o, G)]
        ι, s = _entry_permutation(g, _cube_point_map(g, p, embed, Val(D)), ncomp(K, Val(D)), aug)
        length(ι) == n || throw(DimensionMismatch("a permutation of $(length(ι)) entries against multipoles of $n"))
        π = [findfirst(==((g(2 * chs[b] .- 1) .+ 1) .÷ 2), chs) for b in 1:nc]
        for b in 1:nc, j in 1:n
            r = (b - 1) * n + j
            idx[r, k] = (π[b] - 1) * n + ι[j]
            sgn[r, k] = s[j]
        end
        inv[idx[:, k], k] = 1:nc*n
    end
    return idx, sgn, inv
end

# The parent pairs of `tree` (every node of level 2 or finer with children, against each colleague with children),
# class-major and each target's consecutive, their runs, and their chunks of at most `chunk` pairs
function _block_lists(tree::Tree{D}, class::Vector{Int}, nclass::Int, chunk::Int) where {D}
    self = self_colleague_slot(Val(D))
    pairs = [NTuple{2,Int}[] for _ in 1:nclass]          # per class: (source parent, slot), target by target
    runs = [NTuple{3,Int}[] for _ in 1:nclass]           # per class: (target parent, first pair, pairs)
    for l in 2:nlevels(tree), P in tree.level_range[l]
        has_children(tree, P) || continue
        for cl in 1:nclass
            first = length(pairs[cl]) + 1
            for k in axes(tree.colleagues, 1)
                (k == self || class[k] != cl) && continue
                Q = tree.colleagues[k, P]
                (Q == 0 || !has_children(tree, Q)) && continue
                push!(pairs[cl], (Q, k))
            end
            length(pairs[cl]) >= first && push!(runs[cl], (P, first, length(pairs[cl]) - first + 1))
        end
    end
    src = Int32[]; f = Int32[]; rtgt = Int32[]; rptr = Int32[]; rlev = Int[]
    chunks = ClassChunk[]
    for cl in 1:nclass
        off = length(src)
        roff = length(rtgt)
        for (Q, k) in pairs[cl]
            push!(src, tree.child_first[Q]); push!(f, k)
        end
        for (P, a, _) in runs[cl]
            push!(rtgt, tree.child_first[P]); push!(rptr, off + a); push!(rlev, tree.level[P] + 1)
        end
        np = length(pairs[cl])
        r = 1                                            # the run of the chunk's first pair
        for a in 1:chunk:np
            npk = min(chunk, np - a + 1)
            while runs[cl][r][2] + runs[cl][r][3] - 1 < a
                r += 1
            end
            r2 = r
            while runs[cl][r2][2] + runs[cl][r2][3] - 1 < a + npk - 1
                r2 += 1
            end
            push!(chunks, ClassChunk(cl, off + a, npk, _pad_cols(npk), roff + r, roff + r2))
        end
    end
    push!(rptr, length(src) + 1)
    return (; src, f, rtgt, rptr, rlev, chunks)
end

function BlockM2L(tree::Tree{D}, m, ops::Vector, m2l_scale::Vector{Float64}, to, ::Type{TO}, ::Type{R}, chunk::Int) where {D,TO,R}
    K = m.kernel
    e = ops[3].extra
    n = multipole_length(m)
    reps, class = _parent_classes(Val(D))
    # the operators between children of the width of level 3, as the plan's class operators: `m2l_scale` of the
    # children's level takes them to that level (a run's `rscale`)
    B = _block_operators(K, e, ops[3].width, reps)
    idx, sgn, inv = _block_permutations(K, e.p, e.embed, n, Val(D))
    li = _block_lists(tree, class, length(reps), chunk)
    up(A) = to(Matrix{TO}(A))
    mk(r, c) = fill!(similar(up(zeros(TO, 1, 1)), r, c), zero(TO))
    lens = unique(ch.len for ch in li.chunks)
    nb = (1 << D) * n
    return BlockM2L(map(up, B), to(idx), to(inv), to(sgn), to(li.src), to(li.f), to(li.rtgt), to(li.rptr),
                    to(R[m2l_scale[l] for l in li.rlev]), li.chunks,
                    Dict(len => mk(nb, len) for len in lens), Dict(len => mk(nb, len) for len in lens))
end

# Gc[r, c] = sgn[r, f]·M[(src[p] − 1)·n + idx[r, f]], the pair p = a+c−1 of offset f = fs[p]: the source parent's
# children through Π_gᵀ (M's columns of consecutive nodes as one vector, n = size(M, 1)); zero for padding columns.
# A workgroup per column c, its work-items along the rows r (as the near field's kernels, without division).
@kernel function _block_gather!(Gc, @Const(M), @Const(src), @Const(fs), a::Int32, npk::Int32, @Const(idx), @Const(sgn))
    c = @index(Group, Linear)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        nb = size(Gc, 1)
        o = (c - 1) * nb
        r = l
        if c <= npk
            p = Int(a) + c - 1
            f = Int(fs[p])
            m0 = (Int(src[p]) - 1) * size(M, 1)
            while r <= nb
                Gc[o+r] = sgn[r, f] * M[m0+Int(idx[r, f])]
                r += gs
            end
        else
            while r <= nb
                Gc[o+r] = zero(eltype(Gc))
                r += gs
            end
        end
    end
end
# Pl[(rtgt[u] − 1)·n + e] += rscale[u]·Σ_p sgn[i, f]·Yc[i, p − a + 1], i = inv[e, f], over the pairs p of run u = r1+t−1
# within the chunk a:a+npk−1: Π_g of the products, into the target parent's children. A work-item owns its entries;
# a workgroup per run, its work-items along the entries e (`nrb` workgroups per run with `_split_rows`, each taking
# every `nrb`-th stretch of them).
@kernel function _block_scatter!(Pl, @Const(Yc), @Const(rtgt), @Const(rptr), @Const(rscale), @Const(fs), a::Int32, npk::Int32,
                                 r1::Int32, @Const(inv), @Const(sgn), nrb::Int32)
    g = @index(Group, Linear) % Int32 - Int32(1)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        nb = size(inv, 1)
        t0 = g ÷ nrb
        rb = g - t0 * nrb
        u = Int(r1) + Int(t0)
        q0 = max(Int(rptr[u]), Int(a))
        q1 = min(Int(rptr[u+1]) - 1, Int(a) + Int(npk) - 1)
        o = (Int(rtgt[u]) - 1) * size(Pl, 1)
        su = rscale[u]
        e = Int(rb) * gs + l
        while e <= nb
            acc = zero(eltype(Pl))
            for p in q0:q1
                f = Int(fs[p])
                i = Int(inv[e, f])
                acc += sgn[i, f] * Yc[i, p-Int(a)+1]
            end
            Pl[o+e] += su * acc
            e += Int(nrb) * gs
        end
    end
end

# the translations of all levels into the plan's partial locals, from its multipoles
function _block_m2l!(bm::BlockM2L, plan::DevicePlan, backend)
    Mp, Pl = plan.multipoles, plan.plocals
    nb = size(bm.idx, 1)
    gb = min(nb, 256)
    nrb = _split_rows(backend) ? cld(nb, gb) : 1
    for ch in bm.chunks
        Gc, Yc = bm.Gc[ch.len], bm.Yc[ch.len]
        _block_gather!(backend, gb)(Gc, Mp, bm.src, bm.f, Int32(ch.a), Int32(ch.npk), bm.idx, bm.sgn; ndrange=gb * size(Gc, 2))
        _gemm!(Yc, bm.B[ch.class], Gc)
        _block_scatter!(backend, gb)(Pl, Yc, bm.rtgt, bm.rptr, bm.rscale, bm.f, Int32(ch.a), Int32(ch.npk), Int32(ch.r1),
                                     bm.inv, bm.sgn, Int32(nrb); ndrange=gb * nrb * (ch.r2 - ch.r1 + 1))
    end
    return plan
end
_block_m2l!(bm::BlockM2L, plan::DevicePlan, backend, l::Int) = _block_m2l!(bm, plan, backend)
_zero_gemm_outputs!(bm::BlockM2L) = (foreach(A -> fill!(A, zero(eltype(A))), values(bm.Yc)); bm)

# The translations by parent pairs of a particle plan (`DevicePlan`), from its device tree: the pairs (P, Q) of
# `_by_parents` (`bflag`, `_block_flags!`; `fill`), the rest of a tree's pairs left to the plan's lists. The
# operators and the permutations live in the operator cache, by the width of level 3.
function BlockM2L(dt::DeviceTree{D}, bflag, fill::Int, m, ops::Vector, m2l_scale, to, ::Type{TO}, chunk::Int;
                  cache::Union{Nothing,OperatorCache}=nothing) where {D,TO}
    K = m.kernel
    e = ops[3].extra
    n = multipole_length(m)
    reps, class = _parent_classes(Val(D))
    B, idx, inv, sgn = _device_memo(cache, (:block_ops, Float64(ops[3].width), to, TO)) do
        idx, sgn, inv = _block_permutations(K, e.p, e.embed, n, Val(D))
        ([to(Matrix{TO}(A)) for A in _block_operators(K, e, ops[3].width, reps)], to(idx), to(inv), to(sgn))
    end
    li, chunks, rscale = _device_block_lists(dt, dt.colleagues, bflag, fill, to(Int32.(class)), length(reps), chunk, m2l_scale, Val(D))
    mk(r, c) = fill!(similar(B[1], r, c), zero(TO))
    nb = size(idx, 1)
    lens = unique(ch.len for ch in chunks)
    return BlockM2L(B, idx, inv, sgn, li.src, li.f, li.rtgt, li.rptr, rscale, chunks,
                    Dict(len => mk(nb, len) for len in lens), Dict(len => mk(nb, len) for len in lens))
end
