# Brute-force checks of the tree and of its interaction lists, shared by the tree, coverage,
# 3D, device-tree and box-code tests. Each property is checked over every node, pair or
# point, and its violations are counted: one `@test` per helper call reports every violated
# property with its count (`bad == Dict()`), instead of one result per node.
using FlexibleFMM: Tree, nlevels, nnodes, npoints, center, width, has_children, children,
    locate, child_slot, child_offsets, colleague_offsets, self_colleague_slot, npairs,
    pair_range, far_offsets, morton_key

_fail!(bad, name, ok::Bool) = (ok || (bad[name] = get(bad, name, 0) + 1); nothing)

# Every structural invariant of the ghost-cell tree.
function check_tree_invariants(tree, original)
    D = length(eltype(original))
    NC = 1 << D
    N = length(original)
    n = nnodes(tree)
    L = nlevels(tree)
    bad = Dict{Symbol,Int}()
    _fail!(bad, :npoints, npoints(tree) == N)
    _fail!(bad, :perm, sort(tree.perm) == 1:N)
    sp = original[tree.perm]
    _fail!(bad, :level_ranges, vcat(tree.level_range...) == 1:n && all(!isempty, tree.level_range))
    _fail!(bad, :levels, all(tree.level[i] == l for l in 1:L for i in tree.level_range[l]))
    _fail!(bad, :root, tree.points[1] == 1:N && tree.parent[1] == 0 && tree.cell[1] == zero(SVector{D,Int}))
    offs = child_offsets(Val(D))
    for i in 1:n
        l = tree.level[i]
        w = width(tree, l)
        _fail!(bad, :cell_range, all(0 .<= tree.cell[i] .< 2^(l - 1)))
        # single-rounding edges, bitwise consistent with the centers the builder splits on
        blo = tree.origin + SVector{D,Float64}(tree.cell[i]) * w
        bhi = tree.origin + SVector{D,Float64}(tree.cell[i] .+ 1) * w
        _fail!(bad, :points_in_box, all(all(blo .<= sp[j] .<= bhi) for j in tree.points[i]))
        _fail!(bad, :has_source, tree.has_source[i] == !isempty(tree.points[i]))
        _fail!(bad, :ghost_leaf, !(tree.ghost[i] && tree.leaf[i]))
        if has_children(tree, i)
            ch = children(tree, i)
            _fail!(bad, :child_parent, all(tree.parent[c] == i for c in ch))
            _fail!(bad, :child_level, all(tree.level[c] == l + 1 for c in ch))
            _fail!(bad, :child_cells, [tree.cell[c] for c in ch] == [2tree.cell[i] + o for o in offs])
            _fail!(bad, :child_points, first(tree.points[first(ch)]) == first(tree.points[i]) &&
                                       last(tree.points[last(ch)]) == last(tree.points[i]) &&
                                       all(last(tree.points[ch[k]]) + 1 == first(tree.points[ch[k+1]]) for k in 1:NC-1))
            c = center(tree, i)
            _fail!(bad, :child_slot, all(child_slot(sp[j], c) == k for k in 1:NC for j in tree.points[ch[k]]))
            _fail!(bad, :ghost_with_children, !tree.ghost[i])
            if tree.leaf[i]
                _fail!(bad, :leaf_children_ghosts, tree.xlist[i] && all(tree.ghost[c] for c in ch))
            else
                _fail!(bad, :nonleaf_children_real, all(!tree.ghost[c] for c in ch))
            end
        else
            _fail!(bad, :childless_xlist, !tree.xlist[i])
            _fail!(bad, :childless_leaf_or_ghost, tree.leaf[i] || tree.ghost[i])
        end
    end
    # sibling groups
    _fail!(bad, :group_parent_root, isempty(tree.group_parent[1]))
    for l in 2:L
        r = tree.level_range[l]
        _fail!(bad, :level_size, length(r) % NC == 0)
        gp = tree.group_parent[l]
        _fail!(bad, :group_count, length(gp) == length(r) ÷ NC)
        for (g, p) in enumerate(gp)
            f = first(r) + (g - 1) * NC
            _fail!(bad, :group_parent, tree.child_first[p] == f && all(tree.parent[f+k] == p for k in 0:NC-1))
        end
    end
    # unique cells and brute-force colleagues
    coffs = colleague_offsets(Val(D))
    for l in 1:L
        r = tree.level_range[l]
        _fail!(bad, :unique_cells, allunique(tree.cell[r]))
        lookup = Dict(tree.cell[i] => i for i in r)
        for i in r
            _fail!(bad, :self_colleague, tree.colleagues[self_colleague_slot(Val(D)), i] == i)
            _fail!(bad, :colleagues, all(tree.colleagues[k, i] == get(lookup, tree.cell[i] + o, 0) for (k, o) in enumerate(coffs)))
        end
    end
    # real depths (ghost children do not count) and 2:1 balance on colleagues
    rdepth = zeros(Int, n)
    for l in L:-1:1, i in tree.level_range[l]
        if has_children(tree, i) && !tree.leaf[i]
            rdepth[i] = 1 + maximum(rdepth[c] for c in children(tree, i))
        end
    end
    for i in 1:n
        tree.leaf[i] || continue
        for j in view(tree.colleagues, :, i)
            (j == 0 || tree.ghost[j]) && continue
            _fail!(bad, :balance_colleagues, abs(rdepth[i] - rdepth[j]) <= 1)
        end
    end
    # adjacency balance between real leaves, on the finest lattice
    leaves = findall(tree.leaf)
    scale(i) = 2^(L - tree.level[i])
    for a in leaves, b in leaves
        a < b || continue
        loa = tree.cell[a] * scale(a); hia = loa .+ scale(a)
        lob = tree.cell[b] * scale(b); hib = lob .+ scale(b)
        if all(loa .<= hib) && all(lob .<= hia)
            _fail!(bad, :balance_adjacent, abs(tree.level[a] - tree.level[b]) <= 1)
        end
    end
    # ghost invariants
    for i in 1:n
        if !tree.leaf[i] && !tree.ghost[i]
            _fail!(bad, :refined_colleagues, all(j == 0 || (!tree.ghost[j] && has_children(tree, j)) for j in view(tree.colleagues, :, i)))
        end
        if tree.leaf[i]
            nonleaf_colleague = any(j != 0 && !tree.leaf[j] && !tree.ghost[j] for j in view(tree.colleagues, :, i))
            _fail!(bad, :xlist, tree.xlist[i] == nonleaf_colleague)
        end
    end
    # point_node and the locator agree with the builder, and with brute-force containment
    for j in 1:N
        p = tree.point_node[j]
        _fail!(bad, :point_node, tree.leaf[p] && j in tree.points[p] && locate(tree, sp[j]) == p)
    end
    ip = invperm(tree.perm)
    _fail!(bad, :locate_original, all(locate(tree, original[q]) == tree.point_node[ip[q]] for q in 1:N))
    @test bad == Dict{Symbol,Int}()
    return nothing
end

# The kernel-free correctness invariant of the FMM structure: every (source terminal,
# target leaf) pair is covered exactly once, either by the near field, by a source that
# is a leaf colleague of the target's parent (a tree without ghosts), or by exactly one
# V-list interaction between an ancestor-or-self of each.
function ancestors_or_self(tree, i)
    out = Int[]
    while i != 0
        push!(out, i)
        i = tree.parent[i]
    end
    return out
end

# V(y): children of the colleagues of parent(y) that are not colleagues of y.
function vlist(tree, y)
    p = tree.parent[y]
    p == 0 && return Set{Int}()
    cols = Set(j for j in view(tree.colleagues, :, y) if j != 0)
    S = Set{Int}()
    for c in view(tree.colleagues, :, p)
        (c == 0 || !has_children(tree, c)) && continue
        for s in children(tree, c)
            s in cols || push!(S, s)
        end
    end
    return S
end

function check_coverage(tree)
    n = nnodes(tree)
    bad = Dict{Symbol,Int}()
    terminals = [i for i in 1:n if !has_children(tree, i) && tree.has_source[i]]
    leaves = findall(tree.leaf)
    vl = [vlist(tree, y) for y in 1:n]
    anc = [ancestors_or_self(tree, i) for i in 1:n]
    ncoarse = 0
    for T in terminals, B in leaves
        near = any(C != 0 && C in anc[T] for C in view(tree.colleagues, :, B))
        # a leaf colleague of B's parent, of twice B's width: the box code's coarse tables, with no ghosts in the tree
        p = tree.parent[B]
        coarse = p != 0 && T != p && tree.leaf[T] && T in view(tree.colleagues, :, p)
        cnt = count(X in vl[Y] for X in anc[T], Y in anc[B])
        ncoarse += coarse
        _fail!(bad, :covered_once, near + coarse + cnt == 1)
    end
    # with the ghosts every leaf with a refined colleague has children, and no pair is coarse
    any(tree.ghost) && _fail!(bad, :coarse_with_ghosts, ncoarse == 0)
    # the interaction lists are exactly V restricted to sourced sources and non-ghost targets
    pairs = Set{Tuple{Int,Int}}()
    total = 0
    for il in tree.ilists
        for (t, s) in zip(il.tgt, il.src)
            push!(pairs, (t, s))
        end
        total += npairs(il)
    end
    _fail!(bad, :pairs_unique, length(pairs) == total)
    expected = Set((y, x) for y in 1:n if !tree.ghost[y] for x in vl[y] if tree.has_source[x])
    _fail!(bad, :pairs_are_v, pairs == expected)
    # offsets and levels are consistent with the CSR layout
    D = length(eltype(tree.cell))
    far = far_offsets(Val(D))
    for (l, il) in enumerate(tree.ilists)
        _fail!(bad, :offset_ptr, length(il.offset_ptr) == length(far) + 1)
        for f in eachindex(far), q in pair_range(il, f)
            t, s = il.tgt[q], il.src[q]
            _fail!(bad, :pair_level_offset, tree.level[t] == l && tree.level[s] == l && tree.cell[s] - tree.cell[t] == far[f])
        end
        # a target appears at most once per offset
        for f in eachindex(far)
            _fail!(bad, :target_once_per_offset, allunique(view(il.tgt, pair_range(il, f))))
        end
    end
    _fail!(bad, :no_pairs_levels_1_2, all(npairs(tree.ilists[l]) == 0 for l in 1:min(2, length(tree.ilists))))
    # the by-target grouping lists the same pairs, each target once, in Morton order
    pairs_t = Set((il.torder[q], il.tsrc[k]) for il in tree.ilists for q in eachindex(il.torder) for k in il.tptr[q]:il.tptr[q+1]-1)
    _fail!(bad, :by_target_pairs, pairs_t == pairs)
    _fail!(bad, :by_target_count, sum(length(il.tsrc) for il in tree.ilists) == total)
    for (l, il) in enumerate(tree.ilists)
        _fail!(bad, :by_target_unique, allunique(il.torder))
        _fail!(bad, :by_target_offsets, all(tree.cell[il.tsrc[k]] - tree.cell[il.torder[q]] == far[il.tfar[k]]
                                            for q in eachindex(il.torder) for k in il.tptr[q]:il.tptr[q+1]-1))
        _fail!(bad, :by_target_morton, issorted(morton_key.(tree.cell[il.torder], min(l - 1, 64 ÷ D))))
    end
    @test bad == Dict{Symbol,Int}()
    return nothing
end
