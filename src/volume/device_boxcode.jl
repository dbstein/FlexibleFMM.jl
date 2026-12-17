# The box code on a device. Every stage of an application is a gather, a GEMM and a
# scatter around the passes of the device plan (`device_passes.jl`), whose leaf step
# is here a GEMM on the densities of a level's childless nodes:
#
#   densities   the leaves' into their nodes' columns
#   upward      per level: multipoles = S2M · densities of the childless nodes, with
#               the plan's pseudo-inverse folded into S2M in the safe order of
#               docs/kifmm.md; then the plan's own passes
#   far         per level: potentials = L2T · the leaves' partial locals, folded likewise
#   near        the scaling law makes the unit tables serve all levels, so the
#               leaves of all levels go through the same tables [T̂ₖ; ω], one per
#               colleague slot k, in chunks of leaves: a gather of the nine
#               colleagues' densities (zero where a colleague is missing or refined),
#               one batched GEMM of the nine products, and a scatter that sums them;
#               the last row carries ωᵀf for the log term, and the sum is added to
#               the leaves' columns scaled by their own width. The children of
#               refined colleagues: the pairs (leaf, refined colleague) through
#               [T̂ₖⱼ; ω/4], j a child, of one slot k per class of
#               slots under the symmetries of the tables (an edge and a corner in
#               two dimensions; a face, an edge and a corner in three, in place of
#               26 matrices), gathered through the signed permutation that takes
#               the class's slot to the pair's: it orders the children and
#               permutes the nodes. The products are added by a kernel over the
#               target's nodes, which sums the children's products and the target's
#               pairs of the class through the inverse permutations, so no two
#               work-items write one entry. The same pairs reversed, a leaf's density to
#               the children of its refined colleague: per class, the pairs grouped by
#               the refined colleague, one GEMM of the stacked tables of the 2^D children
#               [T̂ⱼ; 2^D·ω] (a source of twice their width), and a kernel over the
#               children's nodes that sums the pairs of their parent.
#
# The products are batched, one per slot or child, rather than one GEMM over the
# stacked slots: a device GEMM may sum its inner dimension in its own precision one
# term after the other (Metal's does, in Float32, an error growing with that
# dimension), and the stack's is 3^D·q^D (46,656 at order 12 in 3D, an error of
# 2.5e-5 of the potential against the host's 1.3e-6). A batch keeps each sum to q^D
# and adds the 3^D partial products in the scatter. `_batched_mul!` is a loop of
# GEMMs; a backend with a batched GEMM supplies its own (Metal: the package
# extension). In Float64, where the longer sum's rounding is far below any tolerance,
# the CPU and CUDA take one GEMM over the stacked slots instead (`_near_concatenated`),
# which writes and reads a column's products once rather than once per slot. In
# Float32 the slots stay on every backend: cuBLAS's GEMM over the stack rounded the
# near field at 1.0e-5 of max|u| at order 8 in the tensor basis (6.3e-6 at 10), and
# at 7e-7 to 1e-6 per slot (an RTX A6000, 2026-12-14).
#
# A kernel of C components (the Stokeslet): the columns hold C·q^D values, component
# major, the stacks end in one row of ω per component, and the permutations of the
# pairs carry signs (`NearTables`).
#
# A degree (`BoxCode(…; degree=n)`): every stage above works on the leaves' Chebyshev
# coefficients of total degree ≤ n, as the host's does, the rows being that many per
# component, through the box code's own operators (its tables, S2M and L2T are on the
# coefficients) and the same signed permutations; the densities are projected on the way
# in (A) and the potentials evaluated on the way out (V), a GEMM each, so values at the
# nodes go in and come out as for the tensor basis. The tables' second term, the constant
# times ωᵀf, falls on the first coefficient of each component alone: the constant's.
#
# Measured on Metal (docs/boxcode.md): the near field of 4·10⁶ nodes takes 6 ms; the
# plan's passes take the rest, and are bound by their number of launches (hence the
# translations of all levels as one list, `merge_levels`).
#
# On KernelAbstractions' CPU backend the near field runs by threads instead (`NearByThreads`,
# below): the same lists and tables, each thread gathering a block of a list's items in cache
# and multiplying them on one BLAS thread, no colleague slot padded, and each target's
# products summed into its column once. The kernels stay for the GPUs (`near_kernels`).

"""
    DeviceBoxCode(bc::BoxCode, to=identity; eltype, chunk=32768, merge_levels=true, near_chunk, compress=false, cut=0,
                  pairs=true, host_near=false, near_kernels=false)

The data of `bc` on a device (`to` moves arrays: `MtlArray`, `CuArray`; `identity`
runs on KernelAbstractions' CPU backend): a `DevicePlan` of its tree and method (a
kernel-independent one, or the black box, whose translations are then the particle
FMM's compressed ones), the leaf operators, the near tables and their lists, and
the buffers of one application, so one per concurrent application. `eltype` is the
element type of the densities and potentials (the operators' by default; complex
needs the device's GEMM to be, as for `DevicePlan`; a lower float precision than the
plan's, as `Float32` for a `Float64` plan on Metal, which has no `Float64`, puts the
operators and tables in it, and its rounding then bounds the accuracy: in `Float32`
a few `1e-6` of `scale` with the Laplace kernels and `1e-5` with `Stokeslet3D`),
`chunk` and `merge_levels`
the plan's (the default chunk is the fastest measured for the short expansions of
two dimensions), and `near_chunk` the leaves per GEMM of the near field's kernels (by default
about 4·10⁶ gathered values). On KernelAbstractions' CPU backend the near field runs by
threads (`NearByThreads`: each thread a block of a list's items, gathered in cache and
multiplied on one BLAS thread, no colleague slot padded, each target's products summed
once), but under Accelerate and with `near_kernels=true`, which runs the GPUs' kernels
there (for their tests). `compress`: the cube method's translations compressed
as the particle FMM's (sibling groups and lists by offset) in place of the parent
pairs, and `cut` their relative cutoff (0: the method's default, far below a box
code's tolerance; the black box's is its own `tol`). `pairs`: the compressed translations (the black box's, or the
cube's with `compress`) by pairs of parents, each pair of colleagues translating all their children at once, where
their slots have 16 pairs each on average (`_BB_PAIR_MIN`) and their operators fit; else, and with `pairs=false`,
by sibling groups and lists. `host_near`: on KernelAbstractions' CPU backend, the host box code's near field
(`_near!`: each Julia thread its own target leaves, in blocks of 32 to 256 columns that stay in cache, the symmetry
classes' tables, BLAS on one thread) in place of the device's, on the same densities; for an element type of the
host's tables only (`Float64`), and without building the device's near tables and buffers. The near field by
threads has since taken 0.7–1.5 times its time on a Genoa and an Icelake node, and the application with it 0.86–1.18
times the time with `host_near` (`docs/boxcode.md`, "On the CPU backend"). `DeviceBoxCode(plan)` builds the box code of a `plan_boxcode` for a
device, on its device and in its element type.

    volume_potential!(u, dbc, fv)

`u` and `fv` are device matrices of `eltype`, `order^D × nleaves`, as on the host
(with a degree too: values at the nodes in and out).
"""
struct DeviceBoxCode{PL,M,B,VI,MI,V,BL,H,NT}
    plan::PL
    nq::Int                               # rows per leaf: its nodes (with a degree its coefficients), for each component
    ncomp::Int
    nleaves::Int
    level_columns::Vector{UnitRange{Int}}
    F::M                                  # densities by node: the leaves'
    leaves::VI                            # the node of each leaf column
    S2M::Vector{M}; L2T::Vector{M}        # per level
    Fs::Vector{M}; Uf::Vector{M}          # per level: densities of the childless nodes, far potentials of the leaves
    same::B                               # (nq + ncomp) × nq × 3^D: the colleague tables, and ω, by slot
    same_src::MI                          # 3^D × nleaves: the node whose density each slot takes, or 0
    fine::Vector{B}                       # per class of slots with pairs: (nq + ncomp) × nq × 2^D, by child
    fine_tgt::Vector{VI}                  # per class: the leaf columns with pairs, increasing
    fine_first::Vector{VI}                # per class: the first pair of each of them, and the end
    fine_src::Vector{MI}                  # per class: 2^D × npairs, the children of the refined colleague, permuted
    fine_perm::Vector{VI}                 # per class: the node permutation of each pair, a column of `nodes`
    fine_chunks::Vector{Vector{NTuple{4,Int}}}    # per class: (first target, targets, first pair, pairs) of each GEMM
    coarse::Vector{M}                     # per class of slots with pairs: 2^D·(nq + ncomp) × nq, the children's tables stacked
    coarse_src::Vector{VI}                # per class: the leaf of each pair (by refined colleague)
    coarse_perm::Vector{VI}               # per class: the node permutation of each pair
    coarse_block::Vector{MI}              # per class: 2^D × npairs, the block of the stack that reaches each child
    coarse_tgt::Vector{MI}                # per class: 2^D × nruns, the leaf columns of each refined colleague's children
    coarse_first::Vector{VI}              # per class: the first pair of each refined colleague, and the end
    coarse_chunks::Vector{Vector{NTuple{4,Int}}}  # per class: (first colleague, colleagues, first pair, pairs) of each GEMM
    nodes::MI; invnodes::MI               # the permutations of a leaf's values and their inverses
    sgn::M; invsgn::M                     # their signs
    α::V; β::V                            # per leaf: w^p and C·log(w)
    near_chunk::Int
    X::Dict{Tuple{Int,Int},B}             # per (slots, chunk length): gathered densities, nq × length × slots
    Y::Dict{Tuple{Int,Int},B}             # per (slots, chunk length): products, (nq + ncomp) × length × slots (or 1,
                                          # `_near_concatenated`)
    Xc::Dict{Int,M}                       # per chunk length: the coarse pairs' gathered densities, nq × length
    Yc::Dict{Int,M}                       # per chunk length: their products, 2^D·(nq + ncomp) × length
    nv::Int                               # values per leaf: its nodes, for each component (the densities and potentials)
    co::Bool                              # a degree: the rows are coefficients
    A::M; V::M                            # with a degree: a component's values → its coefficients, and back (else 0 × 0)
    C::M                                  # with a degree: the leaves' coefficients, of the densities, then of the potentials
    blocks::BL                            # the translations by parent pairs (`BlockM2L`), or nothing: the plan's own
    runs::Dict{Any,Any}                   # the backend's replays of applications (`_run_application!`)
    host::H                               # `host_near`: (the host box code, a workspace on `F`), or nothing
    threads::NT                           # the near field by threads on the CPU backend (`NearByThreads`), or nothing
end

function DeviceBoxCode(bc::BoxCode{D,T}, to=identity; eltype::Type=operator_eltype(bc.fmm.method), chunk::Integer=32768,
                       merge_levels::Bool=true, near_chunk::Integer=_near_chunk(Val(D), _leaf_rows(bc), to),
                       block_m2l::Bool=true, compress::Bool=false, cut::Real=0, pairs::Bool=true,
                       host_near::Bool=false, near_kernels::Bool=false) where {D,T}
    near_chunk >= 1 || throw(ArgumentError("near_chunk must be positive"))
    cut >= 0 || throw(ArgumentError("cut must be nonnegative"))
    bc.fmm.method isa Union{AbstractKernelIndependent,BlackBox} ||
        throw(ArgumentError("the device box code is written for the kernel-independent methods and the black box"))
    f = bc.fmm
    tree = f.tree
    TO = eltype
    R = _device_real(TO, floattype(f.method.kernel))
    # the translations by parent pairs where they apply and their operators fit (`BlockM2L`, `_block_m2l_cap`: 512 MB
    # but on the CPU in Float64). The Stokeslet's at p = 8 in Float32 take 607 MB, so they are off: with the cap raised
    # they ran 1.4 times as fast as the plan's own translations (an RTX A6000, a uniform tree of level 5) but tripled
    # the far field's rounding, 9e-6 to 2.8e-5 of max|u|
    blocks = !compress && block_m2l && _block_m2l_applies(f.method, nlevels(tree), merge_levels) &&
             _block_m2l_fits(f.method, Val(D), TO, to)
    # where they do not apply, the class products, as calibrated (`plan_boxcode`'s wisdom). `compress`: the particle
    # FMM's compressed translations (sibling groups and lists by offset) for every pair instead. On the bench's plans
    # (an RTX A6000, Float32) they ran 0.72 to 1.08 times as fast as the parent pairs; the translations are 17 to 41%
    # of an application, and at p = 4 to 8 the compression's rank is close to the multipole's length
    plan = _device_plan(DeviceTree(tree, to, R), f.method, f.ops, [to(Int32.(f.s2m_nodes[l])) for l in 1:nlevels(tree)],
                        [to(Int32.(f.leaf_nodes[l])) for l in 1:nlevels(tree)], to; cache=f.cache, eltype=TO, real=R,
                        tol=cut, chunk=chunk, merge_levels=merge_levels, class_lists=!blocks, compress=compress,
                        block_m2l=block_m2l, pairs=pairs)
    blocks && (plan.merged || error("the translations by parent pairs need the levels' merged"))
    # a GEMM of parent pairs holds as many values as one of the plan's pairs would (a pair is 2^D multipoles)
    bm = blocks ? BlockM2L(tree, f.method, f.ops, Float64.(Array(plan.m2l_scale)), to, TO, R, max(1, chunk >> D)) : nothing
    L = nlevels(tree)
    nk = bc.ncomp
    nq = _leaf_rows(bc)
    co = bc.degree !== nothing
    nleaves = length(bc.leaves)
    nc = 1 << D
    ncol = 3^D
    M = typeof(plan.multipoles)
    mk(r, c) = fill!(similar(plan.multipoles, r, c), zero(TO))
    mk3(r, c, s) = fill!(similar(plan.multipoles, r, c, s), zero(TO))
    up(A) = to(Matrix{TO}(A))
    # a device array of s slices, each filled by f(S, k) on the host and uploaded in turn: the
    # tables stacked whole in the kernel's precision were several times the device's copy
    function up3(f, r, c, s)
        A = similar(plan.multipoles, r, c, s)
        S = Matrix{TO}(undef, r, c)
        for k in 1:s
            f(S, k)
            copyto!(A, (k - 1) * length(S) + 1, S, 1, length(S))
        end
        return A
    end
    nt = bc.tables
    if host_near
        get_backend(plan.multipoles) isa CPU && TO === Base.eltype(first(nt.reps)) ||
            throw(ArgumentError("host_near: on the CPU backend in the element type of the host's tables only"))
    end
    sc = _slot_classes(near_kernel(f.method), Val(D))
    ncl = length(sc.rep)
    # with the host's near field, none of the device's: its lists empty, its tables and buffers unbuilt
    (; same_src, ft, ff, fs, fp, cr) = _device_near_lists(tree, host_near ? bc.leaves[1:0] : bc.leaves, sc)
    ωr = kron(Matrix{T}(I, nk, nk), reshape(bc.ω, 1, :))        # a row of ω per component
    table!(S, t, ω) = (S[1:nq, :] .= expand_table(nt, t); S[nq+1:end, :] .= ω; S)     # [T̂ₜ; ω]
    same = host_near ? mk3(nq + nk, nq, 0) : up3((S, k) -> table!(S, k, ωr), nq + nk, nq, ncol)
    used = [cl for cl in 1:ncl if !isempty(ft[cl])]
    ωf = ωr ./ nc
    fine = [up3((S, j) -> table!(S, ncol + (j - 1) * ncol + sc.rep[cl], ωf), nq + nk, nq, nc) for cl in used]
    # the reversed pairs by refined colleague; the table of child j of the colleague at the
    # class's slot r of the leaf is that of the leaf at the opposite slot of the child's parent
    cused = [cl for cl in 1:ncl if !isempty(cr[cl])]
    ωc = ωr .* nc
    coarse = map(cused) do cl
        S = Matrix{TO}(undef, nc * (nq + nk), nq)
        for j in 1:nc
            o = (j - 1) * (nq + nk)
            table!(view(S, o+1:o+nq+nk, :), ncol * (1 + nc) + (j - 1) * ncol + ncol + 1 - sc.rep[cl], ωc)
        end
        to(S)
    end
    cfirst = [_runs(cr[cl]) for cl in cused]
    ctgt = [Int32[] for _ in cused]
    cblock = [Int32[] for _ in cused]
    for (ic, cl) in enumerate(cused), (q, (C, B, k)) in enumerate(cr[cl])
        if q == 1 || first(cr[cl][q-1]) != C
            append!(ctgt[ic], bc.leaf_column[tree.child_first[C]:tree.child_first[C]+nc-1])
        end
        for a in 1:nc
            push!(cblock[ic], findfirst(j -> sc.child[j, k] == a, 1:nc))
        end
    end
    # the GEMMs of a class: whole targets, at most `pair_chunk` pairs (a target has fewer than 3^D)
    pair_chunk = max(Int(near_chunk), ncol)
    chunks = [_cut(ff[cl], pair_chunk) for cl in used]
    cchunks = [_cut(f, pair_chunk) for f in cfirst]
    w = [width(tree, tree.level[i]) for i in bc.leaves]
    # the buffers of the chunks of each list: full chunks, and its padded remainder
    B = typeof(mk3(1, 1, 1))
    X = Dict{Tuple{Int,Int},B}()
    Y = Dict{Tuple{Int,Int},B}()
    # on the CPU backend the near field by threads (`NearByThreads`), but under Accelerate (whose matrix units the
    # threads would share, `_host_by_threads`) and with `near_kernels`: then none of the kernels' buffers
    by_threads = !host_near && !near_kernels && get_backend(plan.multipoles) isa CPU && _host_by_threads(:auto)
    kernels = !host_near && !by_threads
    lens = kernels ? [(ncol, _near_len(near_chunk, nleaves - a + 1)) for a in 1:near_chunk:nleaves] : Tuple{Int,Int}[]
    for ch in chunks, k in eachindex(ch)
        kernels && push!(lens, (nc, _fine_len(pair_chunk, ch, k)))
    end
    cat = _near_concatenated(get_backend(plan.multipoles), TO)  # the products of one slice (`_near_products!`)
    for (ns, len) in lens
        get!(() -> mk3(nq + nk, len, cat ? 1 : ns), Y, (ns, len))
        get!(() -> mk3(nq, len, ns), X, (ns, len))
    end
    Xc = Dict{Int,M}(); Yc = Dict{Int,M}()
    for ch in (kernels ? cchunks : empty(cchunks)), k in eachindex(ch)
        len = _fine_len(pair_chunk, ch, k)
        get!(() -> mk(nq, len), Xc, len)
        get!(() -> mk(nc * (nq + nk), len), Yc, len)
    end
    idx(v) = to(Int32.(v))
    Fn = mk(nq, nnodes(tree))
    host = host_near ? (bc, _host_near_workspace(bc, Fn)) : nothing
    # the lists as the struct holds them (`NearByThreads` reads them on the host: the CPU backend's arrays are its)
    lists = (same_src=to(same_src), fine_tgt=[idx(ft[cl]) for cl in used], fine_first=[idx(ff[cl]) for cl in used],
             fine_perm=[idx(fp[cl]) for cl in used], coarse_perm=[idx([sc.perm[k] for (_, _, k) in cr[cl]]) for cl in cused],
             coarse_block=[to(reshape(b, nc, :)) for b in cblock], coarse_tgt=[to(reshape(t, nc, :)) for t in ctgt],
             coarse_first=[to(f) for f in cfirst])
    threads = by_threads ? NearByThreads{TO}(nq, nk, fine, lists, Val(D)) : nothing
    return DeviceBoxCode{typeof(plan),M,B,typeof(idx(Int[])),typeof(to(same_src)),typeof(to(R[])),typeof(bm),typeof(host),
                         typeof(threads)}(
        plan, nq, nk, nleaves, bc.level_columns, Fn, idx(bc.leaves),
        [l >= 3 ? up(bc.S2M[l]) : mk(1, 1) for l in 1:L],   # the pseudo-inverse folded in (`_fold_s2m`)
        [l >= 3 ? up(plan.pinv ? _fold_l2t(f.ops[l].extra, bc.L2T[l]) : bc.L2T[l]) : mk(1, 1) for l in 1:L],
        [mk(nq, size(plan.pM[l], 2)) for l in 1:L], [mk(nq, size(plan.pLq[l], 2)) for l in 1:L],
        same, lists.same_src, fine, lists.fine_tgt, lists.fine_first,
        [to(reshape(fs[cl], nc, :)) for cl in used], lists.fine_perm, chunks,
        coarse, [idx([B for (_, B, _) in cr[cl]]) for cl in cused], lists.coarse_perm,
        lists.coarse_block, lists.coarse_tgt, lists.coarse_first, cchunks,
        to(Int32.(nt.nodes)), to(Int32.(nt.invnodes)), up(nt.sgn), up(nt.invsgn),
        to(R.(w .^ bc.wpow)), to(R.(bc.clog .* log.(w))), Int(near_chunk), X, Y, Xc, Yc,
        nk * length(bc.xhat), co, co ? up(_component_block(bc.A, nk)) : mk(0, 0), co ? up(_component_block(bc.V, nk)) : mk(0, 0),
        co ? mk(nq, nleaves) : mk(0, 0),
        bm, Dict{Any,Any}(), host, threads)
end
# The host's near field on the device box code's densities by node `F` (the CPU backend's arrays are the host's): a
# `BoxWorkspace` of the near field's buffers alone, the host's for its threads (`_near_threads!`) and for its pieces
# (one thread, or Accelerate), sharing `F`
function _host_near_workspace(bc::BoxCode, F::Matrix{S}) where {S}
    nq = size(F, 1)
    longest = maximum(nl -> length(nl.tgt), bc.near; init=1)
    ncols = _box_chunk(nq, nq, longest)
    nth = Threads.nthreads()
    tcols = nth > 1 ? _near_thread_columns(bc, nth) : [1, length(bc.leaves) + 1]
    nbt = _near_thread_chunk(nq)
    return BoxWorkspace{S,Nothing}(nothing, F, Matrix{S}(undef, nq, ncols), Matrix{S}(undef, nq, ncols), Matrix{S}(undef, 0, 0),
                                   Matrix{S}(undef, nq, nth > 1 ? 2nbt * nth : 0), nbt, tcols)
end
# the rows of a leaf in every stage: its values, or with a degree its coefficients (the host's `BoxWorkspace`)
_leaf_rows(bc::BoxCode) = bc.degree === nothing ? bc.ncomp * length(bc.xhat) : size(bc.A, 1)
# the leaves per GEMM of the near field by default, for a device of mover `to`: about `_near_values(to)` gathered
# values, 4·10⁶ but where a backend says otherwise
_near_chunk(::Val{D}, rows::Int, to=identity) where {D} = clamp(nextpow(2, _near_values(to) ÷ (3^D * rows)), 256, 1 << 15)
_near_values(to) = 1 << 22
# On the CPU (the mover `identity`) 3.4·10⁷ values (268 MB in Float64): there a chunk's GEMM reads the slots' tables
# (`_near_concatenated`) whole, 352 MB for the Stokeslet at q = 10, degree 12, so fewer chunks read them fewer times.
# On 16 cores of a Cascade Lake workstation "flow" went from 175 to 111 ms (512 leaves a chunk to 1024, its chunk
# now) and "many" from 267 to 239 (512 to 1024; 4096 now, the same). Twice this (8192 and 2048 leaves) took 4 to 8%
# off both on 64- and 96-core nodes but added 14% to "many" on the workstation (`ka_cpu_app.jl`, NEAR).
_near_values(::typeof(identity)) = 1 << 25

# The near lists of the leaves (`leaves`, by column) through the slot classes `sc`: a leaf colleague in
# the stack, a refined one as a pair of its slot's class, and that pair reversed (the leaf's density to
# the refined colleague's children). Per column and slot the leaf colleague, or 0 (`same_src`); per
# class the columns with pairs (`ft`), the first pair of each and the end (`ff`), the pairs' sources
# (the refined colleague's children, permuted, `fs`) and permutations (`fp`), and the reversed pairs
# (refined colleague, leaf, slot) by refined colleague (`cr`).
function _device_near_lists(tree::Tree{D}, leaves::AbstractVector{Int}, sc) where {D}
    nc = 1 << D
    ncol = 3^D
    ncl = length(sc.rep)
    same_src = zeros(Int32, ncol, length(leaves))
    ft = [Int32[] for _ in 1:ncl]
    ff = [Int32[1] for _ in 1:ncl]
    fs = [Int32[] for _ in 1:ncl]
    fp = [Int32[] for _ in 1:ncl]
    cr = [NTuple{3,Int}[] for _ in 1:ncl]
    for (c, B) in enumerate(leaves), k in 1:ncol
        C = tree.colleagues[k, B]
        C == 0 && continue
        if tree.leaf[C]
            same_src[k, c] = C
        else
            push!(cr[sc.class[k]], (C, B, k))
            cl = sc.class[k]
            if isempty(ft[cl]) || ft[cl][end] != c
                push!(ft[cl], c); push!(ff[cl], ff[cl][end])
            end
            ff[cl][end] += 1
            push!(fp[cl], sc.perm[k])
            for j in 1:nc
                push!(fs[cl], tree.child_first[C] + sc.child[j, k] - 1)
            end
        end
    end
    for v in cr
        sort!(v; by=first)
    end
    return (; same_src, ft, ff, fs, fp, cr)
end
# the first of each run of reversed pairs with one refined colleague, and the end
function _runs(v::Vector{NTuple{3,Int}})
    f = Int32[1]
    for q in 2:length(v)
        v[q][1] != v[q-1][1] && push!(f, q)
    end
    push!(f, length(v) + 1)
    return f
end
# (first run, runs, first pair, pairs) of each GEMM of the runs of `first` (run r's pairs
# first[r]:first[r+1]-1): whole runs, at most `pair_chunk` pairs
function _cut(first::AbstractVector{<:Integer}, pair_chunk::Int)
    ch = NTuple{4,Int}[]
    ta = 1
    while ta < length(first)
        tb = ta
        while tb + 1 < length(first) && first[tb+2] - first[ta] <= pair_chunk
            tb += 1
        end
        push!(ch, (ta, tb - ta + 1, Int(first[ta]), Int(first[tb+1] - first[ta])))
        ta = tb + 1
    end
    return ch
end
# the real numbers on the device: the plan's (`Tp`), or a lower float precision asked for by
# the element type (a dual or a complex of the plan's precision keeps it)
_device_real(::Type{TO}, ::Type{Tp}) where {TO,Tp} = (R = real(TO); R <: AbstractFloat && promote_type(R, Tp) == Tp ? R : Tp)

# The classes of the colleague slots for the pairs with a refined colleague: for a
# kernel with the symmetries of the tables (`covariant`) the slots of one class are
# the images g·o of one offset o (`rep`, a slot); `perm[k]` is such a g for slot k, an
# index into the group as the tables' `nodes` has it, and `child[j, k]` the child of
# the colleague at slot k that g takes child j of the colleague at `rep` to. Then, with
# π = nodes[:, perm[k]], table(k, child[j, k])[π[i], π[i′]] = table(rep, j)[i, i′].
# Without the symmetries every slot is its own class.
function _slot_classes(K, ::Val{D}) where {D}
    G = hyperoctahedral_group(Val(D))
    cols = colleague_offsets(Val(D))
    chs = child_offsets(Val(D))
    sym = covariant(K)
    id = findfirst(g -> g.perm == SVector{D,Int}(1:D) && all(==(1), g.sign), G)
    rep = Int[]
    class = zeros(Int, length(cols))
    perm = fill(id, length(cols))
    child = repeat(collect(1:length(chs)), 1, length(cols))
    for k in eachindex(cols)
        k == self_colleague_slot(Val(D)) && continue
        r = sym ? findfirst(==(canonical_offset(cols[k])), cols) : k
        cl = findfirst(==(r), rep)
        cl === nothing && (push!(rep, r); cl = length(rep))
        class[k] = cl
        sym || continue
        g = findfirst(g -> g(cols[r]) == cols[k], G)
        perm[k] = g
        for j in eachindex(chs)
            child[j, k] = findfirst(==((G[g](2 * chs[j] .- 1) .+ 1) .÷ 2), chs)
        end
    end
    return (rep=rep, class=class, perm=perm, child=child)
end
# The L2T with the pseudo-inverse of its level folded in, in the order of its L2L
# (docs/kifmm.md): the check matrix is projected on the singular vectors before the
# inverse singular values scale it, so nothing cancels. (The S2M comes folded from the
# box code.)
_fold_l2t(e, L2T) = e.pinv_scale .* (((L2T * e.P_down.V) .* e.P_down.invS') * e.P_down.Uh)
# the columns of the GEMM of a chunk with `n` entries left in its list (padded as the plan's buffers are)
_near_len(chunk::Int, n::Int) = min(chunk, _pad_cols(n))
# those of GEMM k of a class's pairs: full but for the last
_fine_len(chunk::Int, chunks::Vector{NTuple{4,Int}}, k::Int) = k < length(chunks) ? chunk : _near_len(chunk, chunks[k][4])

Base.show(io::IO, dbc::DeviceBoxCode) = print(io, "DeviceBoxCode(", dbc.nq, " values × ", dbc.nleaves, " leaves, ",
                                              nameof(typeof(dbc.F)), "{", eltype(dbc.F), "})")

# Y[:, :, k] = A[:, :, k]·X[:, :, k] for every k: a GEMM per slice, on whole-array views
# (a backend whose GEMM on views is slow, or that has a batched one, supplies a method)
function _batched_mul!(Y::AbstractArray{<:Any,3}, A::AbstractArray{<:Any,3}, X::AbstractArray{<:Any,3})
    _threaded_slices(Y, A, X) && return _batched_mul_threaded!(Y, A, X)
    for k in axes(Y, 3)
        mul!(view(Y, :, :, k), view(A, :, :, k), view(X, :, :, k))
    end
    return Y
end
# On the CPU the slices go over Julia threads, BLAS on one thread, where that keeps at least as many cores busy
# as BLAS's own threads would on one slice, taken as one per `_SLICE_FLOPS` of its products: a slice's GEMM is
# too small for BLAS's threads (the black box's lists, 316 slices of 107 × 107 × 96 at p = 6, took 24 ms in a
# loop of GEMMs on 24 BLAS threads of a 96-core Genoa node, 29 GFlop/s, and 1.3 ms over the Julia threads), but
# for a few large slices, which BLAS's threads serve (the box code's classes: 4 to 27 slices of up to tens of
# thousands of columns).
const _SLICE_FLOPS = 1 << 24
function _threaded_slices(Y, A, X)
    Threads.nthreads() > 1 && get_backend(Y) isa CPU && eltype(Y) <: LinearAlgebra.BlasFloat || return false
    ns = size(Y, 3)
    ns > 1 || return false
    f = 2 * size(A, 1) * size(A, 2) * size(X, 2)
    return ns >= min(Threads.nthreads(), _blas_threads(), cld(f, _SLICE_FLOPS))
end
function _batched_mul_threaded!(Y, A, X)
    nblas = _blas_hold()
    try
        @_threads for k in axes(Y, 3)
            mul!(view(Y, :, :, k), view(A, :, :, k), view(X, :, :, k))
        end
    finally
        _blas_release(nblas)
    end
    return Y
end

# Whether the near field's slots (the colleagues' stack, a refined colleague's children) go into one product per
# chunk: the densities of a column's slots gathered one after another (`cat` of the gathers), the tables side by
# side, a GEMM summing over the slots, and products of one slice for the scatter. Else a product per slot
# (`_batched_mul!`) and the scatter sums the slots. One product writes a column's products once, where the slots
# write them once per slot, and the scatter reads them so: on the CPU the colleagues' stack (gather, products and
# scatter) took 1.1 to 1.4 times less (16 cores of a Cascade Lake workstation, Float64, 512 leaves a chunk: "many"
# 371 → 267 ms, "flow" 196 → 175), and 1.5 to 1.8 with the CPU's longer chunks (`_near_values`: 239 and 111); CUDA
# takes it too (its extension). In Float64 only: in Float32 a GEMM's sum over the stack, 3^D·nq terms, rounds at up to
# 15 times a slot's (cuBLAS, above), and Metal's GEMM sums its inner dimension a term at a time, so the slots stay
# there in any precision (`_batched_mul!`).
_near_concatenated(backend, ::Type) = false
_near_concatenated(::CPU, ::Type{Float64}) = true
# the products of a chunk of the near field: per slot (Y of the slots' size), or of the slots concatenated (Y of one)
function _near_products!(Y, A, X, cat::Bool)
    cat || return _batched_mul!(Y, A, X)
    r, len = size(Y, 1), size(Y, 2)
    _gemm!(reshape(Y, r, len), reshape(A, r, :), reshape(X, :, len))
    return Y
end

# The near field's kernels run a workgroup per column, its work-items striding down the
# column's rows, so that no work-item divides: the GPUs have no integer division, and a
# 64-bit one is a long sequence (the tuple index of a 3-D range, which divides to split
# the work-item's number, made the colleagues' gather up to 5 times slower on Metal). A
# workgroup's number is split in Int32, bounded as it is by the columns of a chunk; the
# addresses are Int64.

# X[j, c, k] = F[j, src[k, a+c−1]]: the densities of the sources of entry a+c−1, by
# slot k; zero for a missing source and for the padding columns c > n. A workgroup per
# column (c, k) of X. `cat` (`_near_concatenated`): the slots of a column one after
# another instead, X[j + (k − 1)·nq + (c − 1)·nq·slots], the rows of one product, the
# workgroups in that order (consecutive ones write consecutive blocks).
@kernel function _stack_gather!(X, @Const(F), @Const(src), a::Int32, n::Int32, cat::Bool)
    g = @index(Group, Linear) % Int32 - Int32(1)          # c − 1 + (k − 1)·len; cat: k − 1 + (c − 1)·slots
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        nq = size(X, 1)
        len = (cat ? size(src, 1) : size(X, 2)) % Int32
        c = cat ? g ÷ len + Int32(1) : g % len + Int32(1)
        k = cat ? g % len + Int32(1) : g ÷ len + Int32(1)
        s = c <= n ? Int(src[k, a+c-Int32(1)]) : 0
        o = Int(g) * nq
        j = l
        while j <= nq
            X[o+j] = s != 0 ? F[j, s] : zero(eltype(X))
            j += gs
        end
    end
end
# X[i, c, j] = sgn[i, perm[p]]·F[nodes[i, perm[p]], src[j, p]] for the pair p = a+c−1: the
# densities of the refined colleague's children, in the order and through the signed
# permutation of the pair; zero for the padding columns c > n. A workgroup per column
# (c, j) of X. `cat`: the children of a column one after another, as `_stack_gather!`.
@kernel function _pair_gather!(X, @Const(F), @Const(src), @Const(perm), @Const(nodes), @Const(sgn), a::Int32, n::Int32, cat::Bool)
    g = @index(Group, Linear) % Int32 - Int32(1)          # c − 1 + (j − 1)·len; cat: j − 1 + (c − 1)·children
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        nq = size(X, 1)
        len = (cat ? size(src, 1) : size(X, 2)) % Int32
        c = cat ? g ÷ len + Int32(1) : g % len + Int32(1)
        j = cat ? g % len + Int32(1) : g ÷ len + Int32(1)
        o = Int(g) * nq
        i = l
        if c <= n
            p = Int(a) + Int(c) - 1
            h = Int(perm[p])
            s = Int(src[j, p])
            while i <= nq
                X[o+i] = sgn[i, h] * F[nodes[i, h], s]
                i += gs
            end
        else
            while i <= nq
                X[o+i] = zero(eltype(X))
                i += gs
            end
        end
    end
end
# u[i, t] += α[t]·Σ_p s·Σ_j (Y[k, p−pa+1, j] + β[t]·Y[nq+a, p−pa+1, j]), k = invnodes[i, perm[p]] of
# component a and s = invsgn[i, perm[p]], over the children j and the pairs p of the leaf
# t = tgt[ta+c−1], which are first[ta+c−1]:first[ta+c]−1. A work-item owns its entries of u.
# `nn`: the rows of a leaf per component; `co`: they are coefficients, and the β term
# falls on the first of each component alone. A workgroup per leaf t, its work-items along
# each component's rows in turn; with `nrb` > 1 (`_split_rows`), `nrb` workgroups per leaf,
# each taking every `nrb`-th stretch of a component's rows.
@kernel function _pair_scatter!(u, @Const(Y), @Const(tgt), @Const(first), @Const(perm), @Const(invnodes), @Const(invsgn),
                                @Const(α), @Const(β), ta::Int32, pa::Int32, nn::Int32, co::Bool, nrb::Int32)
    g = @index(Group, Linear) % Int32 - Int32(1)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        cq = g ÷ nrb
        rb = g - cq * nrb
        nq = size(u, 1)
        nc = (nq % Int32) ÷ nn                            # the components
        c = Int(ta) + Int(cq)
        t = Int(tgt[c])
        αt = α[t]
        βt = β[t]
        p0 = Int(first[c])
        p1 = Int(first[c+1]) - 1
        for m in 1:Int(nc)
            o = (m - 1) * Int(nn)
            jj = Int(rb) * gs + l
            while jj <= nn
                i = o + jj
                b = co && jj != 1 ? zero(βt) : βt
                acc = zero(eltype(u))
                for p in p0:p1
                    col = p - Int(pa) + 1
                    k = Int(invnodes[i, perm[p]])
                    r = nc == 1 ? nq + 1 : nq + Int(((k - 1) % Int32) ÷ nn) + 1
                    y = zero(eltype(u))
                    for j in axes(Y, 3)
                        y += Y[k, col, j] + b * Y[r, col, j]
                    end
                    acc += invsgn[i, perm[p]] * y
                end
                u[i, t] += αt * acc
                jj += Int(nrb) * gs
            end
        end
    end
end
# u[i, t] += α[t]·Σ_k (Y[i, c, k] + β[t]·Y[nq+a, c, k]) for the leaf t = a+c−1 of column c and
# the component a of row i, over the slots k. `nn`, `co`: as `_pair_scatter!`. A workgroup per
# column c, its work-items along each component's rows in turn; `nrb`: as `_pair_scatter!`.
@kernel function _near_scatter_range!(u, @Const(Y), @Const(α), @Const(β), a::Int32, nn::Int32, co::Bool, nrb::Int32)
    g = @index(Group, Linear) % Int32 - Int32(1)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        c0 = g ÷ nrb
        rb = g - c0 * nrb
        c = Int(c0) + 1
        nq = size(u, 1)
        t = Int(a) + c - 1
        αt = α[t]
        βt = β[t]
        for m in 1:Int((nq % Int32) ÷ nn)                 # the components
            r = nq + m
            o = (m - 1) * Int(nn)
            j = Int(rb) * gs + l
            while j <= nn
                i = o + j
                b = co && j != 1 ? zero(βt) : βt
                y = zero(eltype(u))
                for k in axes(Y, 3)
                    y += Y[i, c, k] + b * Y[r, c, k]
                end
                u[i, t] += αt * y
                j += Int(nrb) * gs
            end
        end
    end
end
# X[i, c] = sgn[i, perm[p]]·F[nodes[i, perm[p]], src[p]] for the reversed pair p = a+c−1: the leaf's
# density through the pair's signed permutation; zero for the padding columns c > n. A workgroup
# per column c of X.
@kernel function _coarse_gather!(X, @Const(F), @Const(src), @Const(perm), @Const(nodes), @Const(sgn), a::Int32, n::Int32)
    c = @index(Group, Linear)
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        nq = size(X, 1)
        o = (c - 1) * nq
        i = l
        if c <= n
            p = Int(a) + c - 1
            h = Int(perm[p])
            s = Int(src[p])
            while i <= nq
                X[o+i] = sgn[i, h] * F[nodes[i, h], s]
                i += gs
            end
        else
            while i <= nq
                X[o+i] = zero(eltype(X))
                i += gs
            end
        end
    end
end
# u[i, t] += α[t]·Σ_p s·(Y[o+k, p−pa+1] + β[t]·Y[o+nq+a, p−pa+1]) for the leaf t = tgt[b, r], child b of the
# refined colleague of run r = ra+r0−1, over the run's pairs p: o = (block[b, p] − 1)·(nq + ncomp) the block of
# the stack that reaches child b, k = invnodes[i, perm[p]] of component a and s = invsgn[i, perm[p]]. A
# work-item owns its entries of u. `nn`, `co`: as `_pair_scatter!`. A workgroup per leaf (b, r0), its
# work-items along each component's rows in turn.
@kernel function _coarse_scatter!(u, @Const(Y), @Const(tgt), @Const(first), @Const(block), @Const(perm), @Const(invnodes),
                                  @Const(invsgn), @Const(α), @Const(β), ra::Int32, pa::Int32, nn::Int32, co::Bool)
    g = @index(Group, Linear) % Int32 - Int32(1)          # b − 1 + (r0 − 1)·2^D
    l = @index(Local, Linear)
    gs = @groupsize()[1]
    @inbounds begin
        nq = size(u, 1)
        nc = (nq % Int32) ÷ nn                            # the components
        nb = size(tgt, 1) % Int32
        rb = Int((size(Y, 1) % Int32) ÷ nb)
        b = Int(g % nb) + 1
        r = Int(ra) + Int(g ÷ nb)
        t = Int(tgt[b, r])
        αt = α[t]
        βt = β[t]
        p0 = Int(first[r])
        p1 = Int(first[r+1]) - 1
        for m in 1:Int(nc)
            o0 = (m - 1) * Int(nn)
            jj = l
            while jj <= nn
                i = o0 + jj
                bt = co && jj != 1 ? zero(βt) : βt
                acc = zero(eltype(u))
                for p in p0:p1
                    col = p - Int(pa) + 1
                    o = (Int(block[b, p]) - 1) * rb
                    k = Int(invnodes[i, perm[p]])
                    w = nc == 1 ? nq + 1 : nq + Int(((k - 1) % Int32) ÷ nn) + 1
                    acc += invsgn[i, perm[p]] * (Y[o+k, col] + bt * Y[o+w, col])
                end
                u[i, t] += αt * acc
                jj += gs
            end
        end
    end
end

# ---- the near field by threads, on KernelAbstractions' CPU backend ----
#
# The kernels above have a GPU's shape: a chunk of thousands of leaves gathered into one buffer, one GEMM, a scatter.
# On a CPU that buffer is hundreds of MB, written to memory and read back, and the colleagues' stack is padded with
# zeros wherever a colleague is missing or refined (a quarter to a third of its products on the bench's trees). By
# threads instead, over the lists (a colleague slot; a class of pairs with a refined colleague's children; a class
# of the reversed pairs):
#   1. tasks over the Julia threads, each a block of a list's items, in the lists' order (consecutive tasks, which
#      ThreadTeams' pool gives one thread, share a table): the task gathers its items' densities into its thread's
#      buffer, which stays in cache, and one BLAS call (BLAS on one thread) writes their products into Y. A slot's
#      list holds only its colleagues that are leaves, so nothing is padded;
#   2. a task per block of target leaves: each leaf's products summed, through the pairs' inverse permutations, into
#      its column of u, which no other task writes.
# Y holds every product of an application where it fits `_near_round_values`; else the items of every list are cut
# into rounds, each a fraction of every list (all kinds of task in each), and the rounds run in a pipeline on two Ys:
# one loop of the threads makes round r's products and sums round r - 1's, the two interleaved so that every thread
# takes both. On 94 threads of a Genoa node, "many" (15,800 leaves, 1.2 GB of products in Float64) took 50.6 ms in
# one round, 56.8 in three and 61.6 in five; the rounds one after the other, in loops of their own, 65.5 and 82.5
# (each loop ends with threads idle, and a round of one kind of list loads the memory more than a mix does).
# The same tables, permutations and sums as the kernels': the potentials agree with theirs to rounding.
struct NearByThreads{T}
    nb::Int                                  # the colleagues of a task; a task of pairs takes nb ÷ 2^D of them
    tasks::Vector{Vector{NTuple{5,Int}}}     # per round: (list kind, slot or class, first item, items, first column of Y)
    src::Vector{Vector{Int32}}               # per colleague slot: the source node of each item, in the targets' order
    fine::Vector{Matrix{T}}                  # per class of pairs: its tables side by side, (nq + ncomp) × 2^D·nq
    tfirst::Vector{Vector{Int}}              # per round, per target leaf column: its products, tfirst[r][t]:tfirst[r][t+1]-1
    tcol::Vector{Int32}                      # a product's column of Y in its round
    tperm::Vector{Int32}                     # its pair's permutation (a column of `nodes`), 0 for a colleague
    Y::Vector{Matrix{T}}                     # the products of a round, (nq + ncomp) × its columns; two with several rounds
    Xs::Vector{Matrix{T}}                    # per thread: a task's densities of colleagues or reversed pairs, nq × nb
    Xf::Vector{Matrix{T}}                    # per thread: those of its pairs' children, 2^D·nq × nb ÷ 2^D
end
const _NEAR_SAME, _NEAR_FINE, _NEAR_COARSE = 1, 2, 3
# A task's colleagues: about 2^18 values gathered, at least 128 so that a task reuses its table (the Stokeslet's at
# q = 10, degree 12, 13 MB: "flow" 49 ms at 64 a task, 34 at 128, 36 at 256 on the Genoa node), at most 256.
const _NEAR_TASK_VALUES = 1 << 18
_near_task_items(nq::Int) = clamp(prevpow(2, max(1, _NEAR_TASK_VALUES ÷ nq)), 128, 256)
# The products of a round, in values: 1/256 of the machine's memory in the element type (two Ys with several rounds,
# under 1% of it), at least 2^25 values; `_NEAR_ROUND_VALUES[]` in place of that where positive (the tests)
const _NEAR_ROUND_VALUES = Ref(0)
_near_round_values(::Type{T}) where {T} =
    _NEAR_ROUND_VALUES[] > 0 ? _NEAR_ROUND_VALUES[] : max(1 << 25, Int(Sys.total_memory() ÷ (256 * sizeof(T))))
# `l`: the near lists as the device box code has them (on the CPU backend, host arrays)
function NearByThreads{T}(nq::Int, nk::Int, fine, l, ::Val{D}) where {T,D}
    nc = 1 << D
    rq = nq + nk
    n = size(l.same_src, 2)
    nb = _near_task_items(nq)
    np = max(1, nb ÷ nc)
    # the lists: (kind, slot or class, items, columns of Y an item); a slot's items its colleagues that are leaves, in
    # the order of their targets
    stgt = [Int32[c for c in 1:n if l.same_src[k, c] != 0] for k in axes(l.same_src, 1)]
    src = [Int32[l.same_src[k, c] for c in stgt[k]] for k in eachindex(stgt)]
    lists = NTuple{4,Int}[]
    for k in eachindex(stgt)
        isempty(stgt[k]) || push!(lists, (_NEAR_SAME, k, length(stgt[k]), 1))
    end
    for cl in eachindex(l.fine_first)
        push!(lists, (_NEAR_FINE, cl, Int(l.fine_first[cl][end]) - 1, 1))
    end
    for cl in eachindex(l.coarse_first)
        push!(lists, (_NEAR_COARSE, cl, Int(l.coarse_first[cl][end]) - 1, nc))
    end
    # f(target leaf column, column of Y from the first item's, permutation) for the items a:b of a list: a reversed
    # pair reaches its refined colleague's children, child j through block coarse_block[j, p] of its products
    function contribs(f, kind, id, a, b)
        if kind == _NEAR_SAME
            for i in a:b
                f(Int(stgt[id][i]), i - a, 0)
            end
        elseif kind == _NEAR_FINE
            ft, ff, fp = l.fine_tgt[id], l.fine_first[id], l.fine_perm[id]
            q = searchsortedlast(ff, a)
            for p in a:b
                while ff[q+1] <= p
                    q += 1
                end
                f(Int(ft[q]), p - a, Int(fp[p]))
            end
        else
            cf, ct, cb, cp = l.coarse_first[id], l.coarse_tgt[id], l.coarse_block[id], l.coarse_perm[id]
            r = searchsortedlast(cf, a)
            for p in a:b
                while cf[r+1] <= p
                    r += 1
                end
                for j in 1:nc
                    f(Int(ct[j, r]), nc * (p - a) + Int(cb[j, p]) - 1, Int(cp[p]))
                end
            end
        end
    end
    # the rounds: round r takes the items (r-1)·ni÷R+1 : r·ni÷R of every list
    R = max(1, cld(sum(ni * w for (_, _, ni, w) in lists; init=0), max(nc, _near_round_values(T) ÷ rq)))
    tasks = [NTuple{5,Int}[] for _ in 1:R]
    contrib = [[Tuple{Int32,Int32}[] for _ in 1:n] for _ in 1:R]
    ncols = 0
    for r in 1:R
        y = 0
        c = contrib[r]
        for (kind, id, ni, w) in lists
            a, b = (r - 1) * ni ÷ R + 1, r * ni ÷ R
            a > b && continue
            blk = kind == _NEAR_SAME ? nb : np
            for s in a:blk:b
                push!(tasks[r], (kind, id, s, min(blk, b - s + 1), y + w * (s - a) + 1))
            end
            contribs((t, o, h) -> push!(c[t], (Int32(y + o + 1), Int32(h))), kind, id, a, b)
            y += w * (b - a + 1)
        end
        ncols = max(ncols, y)
    end
    tfirst = Vector{Int}[]
    off = 0
    for c in contrib
        push!(tfirst, off .+ cumsum([1; length.(c)]))
        off += sum(length, c)
    end
    nth = Threads.maxthreadid()
    return NearByThreads{T}(nb, tasks, src, [reshape(A, rq, :) for A in fine], tfirst,
                            Int32[first(x) for c in contrib for v in c for x in v],
                            Int32[last(x) for c in contrib for v in c for x in v],
                            [Matrix{T}(undef, rq, ncols) for _ in 1:min(R, 2)], [Matrix{T}(undef, nq, nb) for _ in 1:nth],
                            [Matrix{T}(undef, nc * nq, np) for _ in 1:nth])
end
function _near_by_threads!(u, dbc::DeviceBoxCode, nt::NearByThreads)
    R = length(nt.tasks)
    nblas = _blas_hold()
    try
        for r in 1:R+1                         # round r's products, round r - 1's sums
            Ya = nt.Y[mod1(r, length(nt.Y))]
            Yb = nt.Y[mod1(r - 1, length(nt.Y))]
            tasks = r <= R ? nt.tasks[r] : NTuple{5,Int}[]
            tf = r > 1 ? nt.tfirst[r-1] : nothing
            _near_round!(u, dbc, nt, tasks, Ya, tf, Yb)
        end
    finally
        _blas_release(nblas)
    end
    return u
end
# one loop of the threads: the tasks of a round (odd iterations) and the sums of the previous one (`tf`; even
# iterations, blocks of target leaves), interleaved: ThreadTeams' pool gives each thread a range of the iterations
function _near_round!(u, dbc::DeviceBoxCode, nt::NearByThreads, tasks, Ya, tf, Yb)
    n1 = length(tasks)
    nl = dbc.nleaves
    nblk = tf === nothing ? 0 : clamp(max(n1, 4 * Threads.nthreads()), 1, max(1, nl))
    @_threads for i in 1:2*max(n1, nblk)
        k = (i + 1) >> 1
        if isodd(i)
            k <= n1 && _near_task!(Ya, dbc, nt, tasks[k])
        elseif k <= nblk
            for t in ((k-1)*nl÷nblk+1):(k*nl÷nblk)
                _near_target!(u, Yb, dbc, nt, tf, t)
            end
        end
    end
    return u
end
# a task: its items' densities gathered into the thread's buffer, their products into Y (a buffer is its thread's
# alone: a task does not yield, so it ends on the thread it started on)
function _near_task!(Y, dbc::DeviceBoxCode, nt::NearByThreads{T}, (kind, l, a, m, y)::NTuple{5,Int}) where {T}
    nq = dbc.nq
    F = dbc.F
    id = Threads.threadid()
    if kind == _NEAR_SAME
        X = nt.Xs[id]
        src = nt.src[l]
        @inbounds for j in 1:m
            s = Int(src[a+j-1])
            @simd for i in 1:nq
                X[i, j] = F[i, s]
            end
        end
        mul!(view(Y, :, y:y+m-1), view(dbc.same, :, :, l), view(X, :, 1:m))
    elseif kind == _NEAR_FINE
        X = nt.Xf[id]
        src, perm, nodes, sgn = dbc.fine_src[l], dbc.fine_perm[l], dbc.nodes, dbc.sgn
        nc = size(src, 1)
        @inbounds for j in 1:m
            p = a + j - 1
            h = Int(perm[p])
            for c in 1:nc
                s = Int(src[c, p])
                o = (c - 1) * nq
                @simd for i in 1:nq
                    X[o+i, j] = sgn[i, h] * F[nodes[i, h], s]
                end
            end
        end
        Yt = view(Y, :, y:y+m-1)
        if _near_concatenated(CPU(), T)           # one sum over the children (as the kernels: `_near_concatenated`)
            mul!(Yt, nt.fine[l], view(X, :, 1:m))
        else                                      # a sum per child, added
            for c in 1:nc
                mul!(Yt, view(dbc.fine[l], :, :, c), view(X, (c-1)*nq+1:c*nq, 1:m), true, c > 1)
            end
        end
    else
        X = nt.Xs[id]
        src, perm, nodes, sgn = dbc.coarse_src[l], dbc.coarse_perm[l], dbc.nodes, dbc.sgn
        @inbounds for j in 1:m
            p = a + j - 1
            h = Int(perm[p])
            s = Int(src[p])
            @simd for i in 1:nq
                X[i, j] = sgn[i, h] * F[nodes[i, h], s]
            end
        end
        A = dbc.coarse[l]                         # 2^D blocks of (nq + ncomp) rows: a pair's products, 2^D columns of Y
        mul!(reshape(view(Y, :, y:y+(size(A, 1)÷size(Y, 1))*m-1), size(A, 1), m), A, view(X, :, 1:m))
    end
    return nothing
end
# u[i, t] += α[t]·Σ s·(Y[k, j] + β[t]·Y[nq+a, j]) over the products j of the leaf t in the round (`tf`), k = invnodes[i, h]
# and s = invsgn[i, h] through its pair's permutation h (k = i, s = 1 for a colleague), a the component of row k;
# with a degree the β term falls on the first coefficient of each component alone (as `_pair_scatter!`)
function _near_target!(u, Y, dbc::DeviceBoxCode, nt::NearByThreads, tf::Vector{Int}, t::Int)
    nq, nk, co = dbc.nq, dbc.ncomp, dbc.co
    nn = nq ÷ nk
    invnodes, invsgn = dbc.invnodes, dbc.invsgn
    αt, βt = dbc.α[t], dbc.β[t]
    b1 = co ? zero(βt) : βt                      # the β of a component's rows after its first
    @inbounds for q in tf[t]:tf[t+1]-1
        j = Int(nt.tcol[q])
        h = Int(nt.tperm[q])
        if h == 0
            for a in 1:nk
                o = (a - 1) * nn
                w = Y[nq+a, j]
                u[o+1, t] += αt * (Y[o+1, j] + βt * w)
                @simd for i in o+2:o+nn
                    u[i, t] += αt * (Y[i, j] + b1 * w)
                end
            end
        else
            for i in 1:nq
                k = Int(invnodes[i, h])
                w = nk == 1 ? nq + 1 : nq + (k - 1) ÷ nn + 1
                b = (i - 1) % nn == 0 ? βt : b1
                u[i, t] += αt * invsgn[i, h] * (Y[k, j] + b * Y[w, j])
            end
        end
    end
    return u
end

# the GEMM outputs of the box code, zeroed like the plan's (`_zero_gemm_outputs!`)
function _zero_gemm_outputs!(dbc::DeviceBoxCode)
    _gemm_reads_output(dbc.F) || return dbc
    for l in eachindex(dbc.Uf)
        isempty(dbc.level_columns[l]) || fill!(dbc.Uf[l], zero(eltype(dbc.Uf[l])))
    end
    for A in Iterators.flatten((values(dbc.Y), values(dbc.Yc)))
        fill!(A, zero(eltype(A)))
    end
    fill!(dbc.C, zero(eltype(dbc.C)))
    dbc.blocks === nothing || _zero_gemm_outputs!(dbc.blocks)
    return dbc
end

function _device_volume_densities!(dbc::DeviceBoxCode, fv, backend)
    nq = dbc.nq
    tl, gs, nr = _column_tiles(nq, dbc.nleaves, _tile_per(backend))
    _scatter_cols!(backend, gs)(dbc.F, fv, dbc.leaves, one(eltype(dbc.F)), tl; ndrange=nr)
    return dbc
end
# the leaf step of the plan's upward pass
function _device_volume_s2m!(dbc::DeviceBoxCode, l::Int, backend)
    plan = dbc.plan
    tl, gs, nr = _column_tiles(dbc.nq, length(plan.s2m_nodes[l]), _tile_per(backend))
    _gather_cols!(backend, gs)(dbc.Fs[l], dbc.F, plan.s2m_nodes[l], tl; ndrange=nr)
    _gemm_reads_output(plan.Mup[l]) && fill!(plan.Mup[l], zero(eltype(plan.Mup[l])))
    _gemm!(plan.Mup[l], dbc.S2M[l], dbc.Fs[l])
    return plan
end
function _device_volume_far!(u, dbc::DeviceBoxCode, backend)
    plan = dbc.plan
    nq = dbc.nq
    _zero!(u)                                # the leaves of levels 1 and 2 have no far field
    for l in 3:plan.nlevels
        cols = dbc.level_columns[l]
        isempty(cols) && continue
        _copy_range!(backend, 256)(u, dbc.Uf[l], (first(cols) - 1) * nq, 0; ndrange=nq * length(cols))
    end
    return u
end
function _device_volume_near!(u, dbc::DeviceBoxCode, backend)
    dbc.host === nothing || return _near!(u, dbc.host...)
    dbc.threads === nothing || return _near_by_threads!(u, dbc, dbc.threads)
    nq = dbc.nq
    nn = Int32(nq ÷ dbc.ncomp)
    ch = dbc.near_chunk
    ncol = size(dbc.same_src, 1)
    gv = min(nq, 256)                            # the work-items of a workgroup: along a column of X
    gu = min(Int(nn), 256)                       # along a component's rows of u
    nrb = _split_rows(backend) ? cld(Int(nn), gu) : 1     # workgroups along them (`_split_rows`)
    cat = _near_concatenated(backend, eltype(dbc.F))
    for a in 1:ch:dbc.nleaves
        n = min(ch, dbc.nleaves - a + 1)
        len = _near_len(ch, dbc.nleaves - a + 1)
        X, Y = dbc.X[(ncol, len)], dbc.Y[(ncol, len)]
        _stack_gather!(backend, gv)(X, dbc.F, dbc.same_src, Int32(a), Int32(n), cat; ndrange=gv * size(X, 2) * size(X, 3))
        _near_products!(Y, dbc.same, X, cat)
        _near_scatter_range!(backend, gu)(u, Y, dbc.α, dbc.β, Int32(a), nn, dbc.co, Int32(nrb); ndrange=gu * nrb * n)
    end
    pch = max(ch, ncol)
    for cl in eachindex(dbc.fine)
        src, perm, chunks = dbc.fine_src[cl], dbc.fine_perm[cl], dbc.fine_chunks[cl]
        for (k, (ta, ntg, pa, np)) in enumerate(chunks)
            len = _fine_len(pch, chunks, k)
            X, Y = dbc.X[(size(src, 1), len)], dbc.Y[(size(src, 1), len)]
            _pair_gather!(backend, gv)(X, dbc.F, src, perm, dbc.nodes, dbc.sgn, Int32(pa), Int32(np), cat;
                                       ndrange=gv * size(X, 2) * size(X, 3))
            _near_products!(Y, dbc.fine[cl], X, cat)
            _pair_scatter!(backend, gu)(u, Y, dbc.fine_tgt[cl], dbc.fine_first[cl], perm, dbc.invnodes, dbc.invsgn, dbc.α,
                                        dbc.β, Int32(ta), Int32(pa), nn, dbc.co, Int32(nrb); ndrange=gu * nrb * ntg)
        end
    end
    for cl in eachindex(dbc.coarse)
        src, perm, chunks = dbc.coarse_src[cl], dbc.coarse_perm[cl], dbc.coarse_chunks[cl]
        for (k, (ra, nr, pa, np)) in enumerate(chunks)
            len = _fine_len(pch, chunks, k)
            X, Y = dbc.Xc[len], dbc.Yc[len]
            _coarse_gather!(backend, gv)(X, dbc.F, src, perm, dbc.nodes, dbc.sgn, Int32(pa), Int32(np); ndrange=gv * size(X, 2))
            _gemm!(Y, dbc.coarse[cl], X)
            _coarse_scatter!(backend, gu)(u, Y, dbc.coarse_tgt[cl], dbc.coarse_first[cl], dbc.coarse_block[cl], perm,
                                          dbc.invnodes, dbc.invsgn, dbc.α, dbc.β, Int32(ra), Int32(pa), nn, dbc.co;
                                          ndrange=gu * size(dbc.coarse_tgt[cl], 1) * nr)
        end
    end
    return u
end

function volume_potential!(u::AbstractMatrix, dbc::DeviceBoxCode, fv::AbstractMatrix)
    sz = (dbc.nv, dbc.nleaves)
    size(u) == sz == size(fv) || throw(DimensionMismatch("expected $(sz[1]) × $(sz[2]) densities and potentials"))
    eltype(u) == eltype(dbc.F) == eltype(fv) ||
        throw(ArgumentError("the densities and potentials of this DeviceBoxCode are $(eltype(dbc.F))"))
    backend = get_backend(dbc.F)
    # On the CPU backend BLAS on one thread for the whole application, as the host box code's (`_threads_ok`): the
    # large products go over Julia threads (`_split_gemm!`), the small ones on the calling thread, and BLAS's own
    # threads never wake to compete with the Julia and POCL threads (Genoa, 96 cores: "two" at tol 1e-5 31.7 → 23.4
    # ms, the median of 21 applications, "many" 180 → 154)
    @_blas_scope begin
        nblas = backend isa CPU && Threads.nthreads() > 1 && _host_by_threads(:auto) ? _blas_hold() : 1
        try
            _run_application!(() -> _volume_stages!(u, dbc, fv, backend), backend, dbc.runs, (u, fv))
            synchronize(backend)
        finally
            _blas_release(nblas)
        end
    end
    return u
end
# the launches of one application, without waiting for the device
function _volume_stages!(u, dbc::DeviceBoxCode, fv, backend)
    _zero_gemm_outputs!(dbc)
    U = dbc.co ? dbc.C : u                       # the potentials as every stage has them: values, or coefficients
    dbc.co && _to_coefficients!(U, dbc, fv)      # the densities' coefficients
    _device_volume_densities!(dbc, dbc.co ? U : fv, backend)
    _device_volume_passes!(dbc; sync=false)
    _device_volume_far!(U, dbc, backend)
    _device_volume_near!(U, dbc, backend)
    if dbc.co
        _gemm_reads_output(u) && fill!(u, zero(eltype(u)))    # Metal's GEMM reads its output, at β = 0
        _to_values!(u, dbc, U)
    end
    return u
end
# With a degree, the leaves' values → their coefficients and back: the box code's A and V are I_C ⊗ A₁ and I_C ⊗ V₁
# for C components, so a product of A₁ (V₁) with the columns of each component, the columns reshaped (component
# major, so a component's rows of a leaf are a column of the reshape): a third of the work at C = 3
_component_block(A::AbstractMatrix, C::Int) = A[1:size(A, 1)÷C, 1:size(A, 2)÷C]
_to_coefficients!(C, d::DeviceBoxCode, fv) = (_gemm!(reshape(C, size(d.A, 1), :), d.A, reshape(fv, size(d.A, 2), :)); C)
_to_values!(u, d::DeviceBoxCode, C) = (_gemm!(reshape(u, size(d.V, 1), :), d.V, reshape(C, size(d.V, 2), :)); u)
# the plan's passes with the box code's leaf steps, and its translations by parent pairs where it has them
function _device_volume_passes!(dbc::DeviceBoxCode; sync::Bool=true)
    bm = dbc.blocks
    m2l! = bm === nothing ? nothing : (be -> _block_m2l!(bm, dbc.plan, be))
    return _device_passes!(dbc.plan, (l, be) -> _device_volume_s2m!(dbc, l, be),
                           (l, be) -> _gemm!(dbc.Uf[l], dbc.L2T[l], dbc.plan.pLq[l]); sync=sync, m2l! = m2l!)
end
# Runs `stages()`, the launches of an application whose arrays are `args` (they and the
# application's own buffers are all it touches), keeping in `runs` what a backend needs to
# replay them; here directly. The CUDA extension captures them in a graph the second time
# it sees the same arrays, and launches that graph from then on: one launch in place of a
# few hundred to a few thousand.
_run_application!(stages, backend, runs::Dict{Any,Any}, args::Tuple) = (stages(); nothing)
