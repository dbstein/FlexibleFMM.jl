# Evaluation: for a target in real leaf B, the output is the local expansion of B
# at the target plus the direct sum over the sources of B's colleagues. Targets are
# located, bucketed by leaf (so consecutive targets share expansions and source
# ranges) and processed in contiguous chunks of whole leaves, four targets of a leaf
# at a time. The output type (`Potential()`, `Gradient()`) selects the `l2t` and
# near-field bodies.

# The excluded source is masked rather than skipped: a branch-free body vectorises
# (1.5× for Laplace, 1.3× for Stokes measured); its value is computed at r = 0 and
# discarded, never summed.
# the sums accumulate through `_accumulate` (kernels.jl): reassociation allowed, so
# that the loop vectorises across the sources
@inline function _direct_range(K, xs, τ, x, r::UnitRange{Int}, skip::Int, acc, out)
    if masks_self(K)
        @inbounds @simd for j in r
            v = target_field(K, xs[j], x, τ[j], out)
            acc = _accumulate(acc, ifelse(j == skip, zero(v), v))
        end
    else                                            # a kernel that throws at r = 0: skip
        @inbounds for j in r
            j == skip && continue
            acc = _accumulate(acc, target_field(K, xs[j], x, τ[j], out))
        end
    end
    return acc
end

"""
    evaluate_target(fmm, state, x, i, skip, out=Potential())

Output `out` at `x`, located in leaf `i`; the source with tree index `skip` is
excluded (0 for none).
"""
@inline evaluate_target(f::FMM{D}, state::FMMState, x::SVector{D}, i::Int, skip::Int, out=Potential()) where {D} =
    evaluate_target(f, state, x, i, 1, skip, out)
# the target is source `skip` of group `sg` (0 for none): that term is excluded in
# that group's sum only
@inline function evaluate_target(f::FMM{D}, state::FMMState, x::SVector{D}, i::Int, sg::Int, skip::Int, out) where {D}
    tree = f.tree
    m = f.method
    K = near_kernel(m)
    l = tree.level[i]
    u = l2t(m, f.ops[l], view(state.locals, :, i), x - center(tree, i), out)
    @inbounds for k in colleague_slots(tree)
        c = tree.colleagues[k, i]
        c == 0 && continue
        u = _near_groups(K, state.sources, state.τ, tree.gpoints, c, x, sg, skip, u, out, 1)
    end
    return u
end
# the groups' sums over one colleague, a recursion over the tuple of densities
@inline function _near_groups(K, sources, τ::Tuple, gpoints, c, x, sg, skip, u, out, g::Int)
    τg = first(τ)
    if τg !== nothing
        u = _direct_range(K, sources[g], τg, x, gpoints[g][c], g == sg ? skip : 0, u, out)
    end
    return _near_groups(K, sources, Base.tail(τ), gpoints, c, x, sg, skip, u, out, g + 1)
end
@inline _near_groups(K, sources, ::Tuple{}, gpoints, c, x, sg, skip, u, out, g::Int) = u

# Four targets of one leaf at once (the device's evaluation by leaves): a colleague's
# sources are read once for the four, and the loop's tail and its horizontal sums are
# shared. A target's sum runs over the same sources as in `evaluate_target`, which the
# vectorised loop associates differently: the two agree to rounding. Only where the
# near field's value is a real number: on an M3 Max (12 threads) the bench's 3D Laplace
# potential evaluates 1.3 to 1.4 times faster, while the 3D Laplace gradient and the
# Stokeslet's velocity (12 sums in flight) were 1.4 times slower, and Helmholtz (complex)
# and the 2D kernels (whose logarithm does not vectorise) as fast. The others, and a
# kernel that throws at r = 0, take the targets one at a time, as `evaluate_target`.
# `skip`: each target's excluded source (0 for none).
@inline _four_at_once(K, xs, τ, x, out) =
    masks_self(K) && Base.promote_op(target_field, typeof(K), eltype(xs), typeof(x), eltype(τ), typeof(out)) <: Real
@inline function _direct_range4(K, xs, τ, x::NTuple{4}, r::UnitRange{Int}, skip::NTuple{4,Int}, acc::NTuple{4}, out)
    _four_at_once(K, xs, τ, x[1], out) || return map((xa, s, a) -> _direct_range(K, xs, τ, xa, r, s, a, out), x, skip, acc)
    x1, x2, x3, x4 = x
    s1, s2, s3, s4 = skip
    a1, a2, a3, a4 = acc
    @inbounds @simd for j in r
        y = xs[j]
        t = τ[j]
        v1 = target_field(K, y, x1, t, out)
        v2 = target_field(K, y, x2, t, out)
        v3 = target_field(K, y, x3, t, out)
        v4 = target_field(K, y, x4, t, out)
        a1 = _accumulate(a1, ifelse(j == s1, zero(v1), v1))
        a2 = _accumulate(a2, ifelse(j == s2, zero(v2), v2))
        a3 = _accumulate(a3, ifelse(j == s3, zero(v3), v3))
        a4 = _accumulate(a4, ifelse(j == s4, zero(v4), v4))
    end
    return (a1, a2, a3, a4)
end
# `evaluate_target` for the four targets `x` of leaf i together; `skip`: each one's
# excluded source of group sg (0 for none)
@inline function _evaluate_targets4(f::FMM{D}, state::FMMState, x::NTuple{4,SVector{D}}, i::Int, sg::Int,
                                    skip::NTuple{4,Int}, out) where {D}
    tree = f.tree
    m = f.method
    K = near_kernel(m)
    l = tree.level[i]
    L = view(state.locals, :, i)
    c = center(tree, i)
    u = map(xa -> l2t(m, f.ops[l], L, xa - c, out), x)
    @inbounds for k in colleague_slots(tree)
        n = tree.colleagues[k, i]
        n == 0 && continue
        u = _near_groups4(K, state.sources, state.τ, tree.gpoints, n, x, sg, skip, u, out, 1)
    end
    return u
end
@inline function _near_groups4(K, sources, τ::Tuple, gpoints, c, x, sg, skip, u, out, g::Int)
    τg = first(τ)
    if τg !== nothing
        u = _direct_range4(K, sources[g], τg, x, gpoints[g][c], g == sg ? skip : (0, 0, 0, 0), u, out)
    end
    return _near_groups4(K, sources, Base.tail(τ), gpoints, c, x, sg, skip, u, out, g + 1)
end
@inline _near_groups4(K, sources, ::Tuple{}, gpoints, c, x, sg, skip, u, out, g::Int) = u

# a chunk r of the targets 1:n in the order `ord` (target ord[q] in leaf nodes[ord[q]]),
# each end moved forward to a change of leaf: a leaf's targets lie in the chunk in which
# they begin
function _leaf_aligned(r::UnitRange{Int}, nodes::AbstractVector{Int}, ord::AbstractVector{Int})
    n = length(ord)
    a, b = first(r), last(r)
    @inbounds while 1 < a <= n && nodes[ord[a]] == nodes[ord[a-1]]
        a += 1
    end
    @inbounds while 1 <= b < n && nodes[ord[b+1]] == nodes[ord[b]]
        b += 1
    end
    return a:b
end
# The targets ord[q], q ∈ r (whole leaves), each at ts[j] in leaf nodes[j], its output
# into out[oidx[j]]: four of a leaf at a time from the leaf's first, the last one to three
# alone, so that a result does not depend on how the targets are chunked. `self`: target
# j is source j of group sg, excluded from its own sum.
function _evaluate_runs!(out, f::FMM, state::FMMState, ts, nodes, ord, oidx, r::UnitRange{Int}, sg::Int, self::Bool, output)
    q = first(r)
    @inbounds while q <= last(r)
        i = nodes[ord[q]]
        e = q
        while e < last(r) && nodes[ord[e+1]] == i
            e += 1
        end
        while q + 3 <= e
            j = (ord[q], ord[q+1], ord[q+2], ord[q+3])
            u = _evaluate_targets4(f, state, map(k -> ts[k], j), i, sg, self ? j : (0, 0, 0, 0), output)
            out[oidx[j[1]]] = u[1]
            out[oidx[j[2]]] = u[2]
            out[oidx[j[3]]] = u[3]
            out[oidx[j[4]]] = u[4]
            q += 4
        end
        while q <= e
            j = ord[q]
            out[oidx[j]] = evaluate_target(f, state, ts[j], i, sg, self ? j : 0, output)
            q += 1
        end
    end
    return out
end

function _output_eltype(f::FMM{D}, state::FMMState, ::Type{Tt}, out) where {D,Tt}
    K = near_kernel(f.method)
    P = eltype(state.sources[1])
    Tnear = mapreduce(τ -> τ === nothing ? Union{} : Base.promote_op(target_field, typeof(K), P, SVector{D,Tt}, eltype(τ), typeof(out)),
                      promote_type, state.τ)        # a target-only group adds nothing (Bool would promote an SVector to Any)
    Tfar = Base.promote_op(l2t, typeof(f.method), eltype(f.ops), typeof(view(state.locals, :, 1)),
                           SVector{D,Tt}, typeof(out))
    return promote_type(Tnear, Tfar)
end

"""
    evaluate!(out, fmm, state, targets; output=Potential())

`out[j]` = `output` at `targets[j]` (a vector of `SVector{2}` or a `2 × N` matrix).
Targets must lie in the root box.
"""
function _check_output(f::FMM, output)
    supports_output(f.method, output) ||
        throw(ArgumentError("output $(typeof(output)) is not available with $(typeof(f.method).name.name)"))
end

function evaluate!(out::AbstractVector, f::FMM{D}, state::FMMState, targets; output=Potential()) where {D}
    _check_output(f, output)
    ts = as_svectors(Val(D), targets)
    nt = length(ts)
    length(out) == nt || throw(DimensionMismatch("out and targets differ in length"))
    nodes = locate(f.tree, ts)
    order, _ = bucket_by_node(nodes, nnodes(f.tree))
    chunks = _chunks(nt, 8 * Threads.nthreads())
    Threads.@threads :dynamic for ch in chunks
        _evaluate_runs!(out, f, state, ts, nodes, order, Base.OneTo(nt), _leaf_aligned(ch, nodes, order), 0, false, output)
    end
    return out
end

function evaluate(f::FMM{D}, state::FMMState, targets; output=Potential()) where {D}
    ts = as_svectors(Val(D), targets)
    out = Vector{_output_eltype(f, state, eltype(eltype(ts)), output)}(undef, length(ts))
    return evaluate!(out, f, state, ts; output=output)
end

"""
    evaluate_at_sources!(out, fmm, state, g=1; output=Potential())

`out[i]` = `output` at point `i` of group `g` (in the group's original order) from
all other sources of all groups; with several groups, one call per group, each
with its own output.
"""
function evaluate_at_sources!(out::AbstractVector, f::FMM, state::FMMState, g::Int=1; output=Potential())
    _check_output(f, output)
    tree = f.tree
    1 <= g <= ngroups(tree) || throw(ArgumentError("group $g of $(ngroups(tree))"))
    n = tree.group_sizes[g]
    length(out) == n || throw(DimensionMismatch("expected $n outputs for group $g"))
    gperm = tree.gperm[g]
    gnode = tree.gpoint_node[g]
    xs = state.sources[g]
    chunks = _chunks(n, 8 * Threads.nthreads())
    Threads.@threads :dynamic for ch in chunks
        _evaluate_runs!(out, f, state, xs, gnode, Base.OneTo(n), gperm, _leaf_aligned(ch, gnode, Base.OneTo(n)), g, true, output)
    end
    return out
end

function evaluate_at_sources(f::FMM, state::FMMState, g::Int=1; output=Potential())
    out = Vector{_output_eltype(f, state, eltype(eltype(state.sources[g])), output)}(undef, f.tree.group_sizes[g])
    return evaluate_at_sources!(out, f, state, g; output=output)
end
