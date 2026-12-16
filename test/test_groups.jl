# Groups of sources with different density types in one FMM: the per-group tree
# tables, and four heterogeneous groups (a double layer, stokeslets with doublets,
# stokeslets, and targets only) against direct sums, on the host (R17, Stokes
# harmonics). The host group code is the same for every method and dimension
# (test_fmm_laplace.jl runs it in 2D with the black box). The same groups through the
# device passes (V17) are in test/extended/device_groups.jl.
using FlexibleFMM: ngroups, nlevels, locate

rng = Xoshiro(51)

# every property of the per-group tables over every group and node; one result per call
function check_group_tables(t::Tree, groups)
    G = length(groups)
    nc = 1 << length(t.origin)
    bad = Dict{Symbol,Int}()
    _fail!(bad, :sizes, ngroups(t) == G && t.group_sizes == length.(collect(groups)))
    childless = [i for i in eachindex(t.points) if t.child_first[i] == 0]
    for g in 1:G
        n = t.group_sizes[g]
        _fail!(bad, :gperm, sort(t.gperm[g]) == 1:n)                               # a permutation of the group
        # childless ranges partition the group, in sorted order; children partition their parent in slot order
        rs = sort([t.gpoints[g][i] for i in childless if !isempty(t.gpoints[g][i])]; by=first)   # childless nodes span levels
        _fail!(bad, :childless_partition, sum(length, rs; init=0) == n && first(rs[1]) == 1 &&
                                          all(first(rs[k+1]) == last(rs[k]) + 1 for k in 1:length(rs)-1))
        for i in eachindex(t.points)
            cf = t.child_first[i]
            cf == 0 && continue
            cr = [t.gpoints[g][c] for c in cf:cf+nc-1]
            nonempty = filter(!isempty, cr)
            _fail!(bad, :children_partition, sum(length, cr) == length(t.gpoints[g][i]) && (isempty(nonempty) ||
                   first(nonempty[1]) == first(t.gpoints[g][i]) && last(nonempty[end]) == last(t.gpoints[g][i])))
        end
        # the group-local sorted points are the group's points in the tree's sorted order
        pts = groups[g]
        _fail!(bad, :gpoint_node, all(t.gpoint_node[g][k] == locate(t, [pts[t.gperm[g][k]]])[1] for k in 1:n))
        # and the global view agrees: node i's group-g points are those of points[i] belonging to the group
        off = sum(t.group_sizes[1:g-1]; init=0)
        _fail!(bad, :global_view, all(count(j -> off < t.perm[j] <= off + n, t.points[i]) == length(t.gpoints[g][i])
                                      for i in eachindex(t.points)))
    end
    @test bad == Dict{Symbol,Int}()
    return nothing
end

@testset "per-group tree tables, $(name)" for (name, groups, ppl) in (
        ("two 2D groups", (uniform_points(rng, 600), [0.5 .* p for p in uniform_points(rng, 400)]), 10),
        ("three 3D groups", (sphere_points(rng, 800), helix_points(rng, 600), clustered_points3(rng, 300)), 10),
        ("a one-point group", (sphere_points(rng, 400), [P3(0.3, 0.3, 0.3)]), 5))
    box = (zero(eltype(groups[1])), 1.0)
    t = Tree(groups; ppl=ppl, bbox=box)
    @test nlevels(t) >= 4
    check_group_tables(t, groups)
    @test Tree(vcat(groups...); ppl=ppl, bbox=box).perm == t.perm   # the same tree
    t1 = Tree((groups[1],); ppl=ppl, bbox=box)
    @test t1.gpoints[1] == t1.points && t1.gperm[1] == t1.perm && t1.gpoint_node[1] == t1.point_node
end

# The four groups and their densities, and the exact sums at up to 100 points of each
# group (each point's own source excluded) and at 200 external targets
const KG = Stokeslet3D()
const BOXG = (P3(0, 0, 0), 1.0)
groupsG = (sphere_points(rng, 600), helix_points(rng, 500), clustered_points3(rng, 200), uniform_points3(rng, 100))
τsG = ([Stresslet(randn(rng, P3), normalize(randn(rng, P3))) for _ in 1:600],      # a double layer
       [(randn(rng, P3), Doublet(randn(rng, P3))) for _ in 1:500],                  # stokeslets and doublets
       [randn(rng, P3) for _ in 1:200],                                            # stokeslets
       nothing)                                                                    # targets only
function groups_direct(x, gx, ix; output=Potential())                              # at x, point ix of group gx (0: none)
    return sum(sum(FlexibleFMM.target_field(KG, groupsG[g][k], x, τsG[g][k], output) for k in eachindex(groupsG[g]) if !(g == gx && k == ix))
               for g in 1:3)
end
refG = [[groups_direct(groupsG[g][i], g, i) for i in 1:min(100, length(groupsG[g]))] for g in 1:4]
prefG = [groups_direct(groupsG[3][i], 3, i; output=Pressure()) for i in 1:100]
tgG = uniform_points3(rng, 200)
reftG = [groups_direct(x, 0, 0) for x in tgG]

mG = StokesHarmonics(KG; p=8)
cacheG = OperatorCache(mG)

@testset "mixed groups, Stokes harmonics, host (R17)" begin
    f = FMM(mG, groupsG; ppl=20, bbox=BOXG, cache=cacheG)
    st = build_expansions(f, groupsG, τsG)
    @test ngroups(f.tree) == 4 && ngroups(st) == 4 && nlevels(f) >= 4
    e = 0.0
    for g in 1:4
        u = evaluate_at_sources(f, st, g)
        @test eltype(u) === P3                                                    # concrete with a target-only group
        e = max(e, mrd(u[1:length(refG[g])], refG[g]))
    end
    # the pressure at the mobile-object-like group, and external targets
    ep = mrd(evaluate_at_sources(f, st, 3; output=Pressure())[1:100], prefG)
    et = mrd(evaluate(f, st, tgG), reftG)
    @test e < 5.8e-4 && et < 1.2e-3 && ep < 1.3e-2                        # measured 5.8e-5, 1.2e-4, 1.3e-3
    # the one-group forms are the G = 1 case, bitwise
    f1 = FMM(mG, groupsG[3]; ppl=20, bbox=BOXG, cache=cacheG)
    st1 = build_expansions(f1, groupsG[3], τsG[3])
    st1t = build_expansions(f1, (groupsG[3],), (τsG[3],))
    @test st1.multipoles == st1t.multipoles && st1.locals == st1t.locals
    @test evaluate_at_sources(f1, st1) == evaluate_at_sources(f1, st1t, 1)
    # a state reused for new densities, and the guard on a target-only group
    u1 = evaluate_at_sources(f, st, 1)
    build_expansions!(st, f, groupsG, τsG)
    @test evaluate_at_sources(f, st, 1) == u1
    @test_throws ArgumentError build_expansions!(st, f, groupsG, (τsG[1], τsG[2], τsG[3], τsG[3][1:100]))
end
