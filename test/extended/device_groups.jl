# Measured: 37 s first run in a fresh session after testutils.jl, 2.7 s second (12 threads).
# Groups of sources through the device passes on the CPU backend (V17), run when device code
# changes: the harmonic S2M of the Stokes harmonics and the surface S2M of the cube, whose
# recursions over the groups skip the target-only one, against the host's state to rounding and
# against direct sums; the device tree's group tables. Main-suite coverage: the host group
# pipeline in test_groups.jl (R17), and the device passes with one group in
# test_device_passes.jl and test_device_harmonics.jl.
include(joinpath(@__DIR__, "definitions.jl"))
include_definitions(joinpath(@__DIR__, "..", "test_groups.jl"))   # the groups, their densities, the direct sums
fG = FMM(mG, groupsG; ppl=20, bbox=BOXG, cache=cacheG)            # R17's host FMM and state
stG = build_expansions(fG, groupsG, τsG)

# The device passes against the host's state, to rounding, through the plan from the
# host tree (uploaded tables) and from the points (device tables)
@testset "groups through the device passes (CPU backend): Stokes harmonics (V17)" begin
    ucpu = [evaluate_at_sources(fG, stG, g) for g in 1:4]
    pcpu = evaluate_at_sources(fG, stG, 3; output=Pressure())
    plans = (DevicePlan(fG), DevicePlan(mG, groupsG; ppl=20, bbox=BOXG, cache=cacheG))
    e = 0.0
    for plan in plans
        @test ngroups(plan.dev) == 4
        outs = (similar(ucpu[1]), similar(ucpu[2]), similar(pcpu), similar(ucpu[4]))
        device_matvec!(outs, plan, (sources=groupsG, τ=τsG); outputs=(Potential(), Potential(), Pressure(), Potential()))
        e = max(e, mrd(outs[1], ucpu[1]), mrd(outs[2], ucpu[2]), mrd(outs[3], pcpu), mrd(outs[4], ucpu[4]))
        @test_throws ArgumentError device_matvec!(similar(ucpu[1]), plan, (sources=groupsG, τ=τsG))   # one vector for four groups
    end
    # inputs already in the host tree's order (what device_state gives) are valid for the plan
    # from that tree only (the device tree orders a leaf's points differently); an output left out
    outs2 = (similar(ucpu[1]), nothing, nothing, nothing)
    device_matvec!(outs2, plans[1], device_state(stG); sorted=true)
    e = max(e, mrd(outs2[1], ucpu[1]))
    @test e < 1e-14                                                        # measured 3.0e-16: rounding
    # the device tree's group tables equal the host's
    dt = device_tree(vcat(groupsG...); ppl=20, bbox=BOXG, group_sizes=collect(length.(groupsG)))
    t = Tree(dt)
    @test t.group_sizes == fG.tree.group_sizes && t.gpoints == fG.tree.gpoints
    @test all(sort(t.gperm[g]) == 1:length(groupsG[g]) for g in 1:4)
end

# The cube: the plan from the points alone (no host group pipeline), against the host's cube on the same groups to
# rounding, and against the exact sums within the method's accuracy at p = 5. That accuracy depends on the draw of the
# points: 8.7e-5 on test_groups.jl's draw, 1.9e-3 on this file's (its test sets draw first there), the host's alike.
@testset "groups through the device passes (CPU backend): Stokes cube (V17)" begin
    m = CubeKernelIndependent{3}(KG; p=5)
    plan = DevicePlan(m, groupsG; ppl=20, bbox=BOXG)
    @test ngroups(plan.dev) == 4 && length(plan.dev.far.ysoa) > 0
    outs = map(similar, groupsG)
    device_matvec!(outs, plan, (sources=groupsG, τ=τsG))
    fh = FMM(m, groupsG; ppl=20, bbox=BOXG)
    sth = build_expansions(fh, groupsG, τsG)
    @test maximum(mrd(outs[g], evaluate_at_sources(fh, sth, g)) for g in 1:4) < 4e-14   # measured 3.4e-15
    e = maximum(mrd(outs[g][1:length(refG[g])], refG[g]) for g in 1:4)
    @test e < 2e-2                                                         # measured 1.9e-3
end
