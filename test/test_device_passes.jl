# The expansion passes on the KernelAbstractions CPU backend against the CPU driver:
# multipoles, locals (the dense class translations against the spectral ones) and
# the self evaluation, for scalar and Stokes kernels in 3D and circles in 2D. In 3D
# the cube's translations compressed on shared bases (`compress`, the default; at these
# orders the compression keeps full rank, so the tolerances are the exact path's) or by
# class; in 2D the flag changes nothing.
rng = MersenneTwister(45)

@testset "device passes, $(name)$(compress ? "" : ", by class")" for (name, K, dens, m, tol) in (
        ("Laplace 3D", Laplace3D(), n -> randn(rng, n), CubeKernelIndependent{3}(Laplace3D(); p=6), 1e-11),
        ("Stokes 3D", Stokeslet3D(),
         n -> [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3))) for _ in 1:n],
         CubeKernelIndependent{3}(Stokeslet3D(); p=5), 1e-10),
        ("Yukawa 3D", Yukawa3D(2.0), n -> randn(rng, n), CubeKernelIndependent{3}(Yukawa3D(2.0); p=5), 1e-11),
        ("Helmholtz 3D (complex)", Helmholtz3D(2.0), n -> randn(rng, n), CubeKernelIndependent{3}(Helmholtz3D(2.0); p=5), 1e-10),
        ("Laplace 2D, circles", Laplace2D(), n -> randn(rng, n), KernelIndependent(Laplace2D(); nequiv=24), 1e-11),
        ("Laplace 2D, circles of 26 points (the axis reflections)", Laplace2D(), n -> randn(rng, n),
         KernelIndependent(Laplace2D(); nequiv=26), 1e-11),
        ("Laplace 2D, circles of 25 points (one reflection)", Laplace2D(), n -> randn(rng, n),
         KernelIndependent(Laplace2D(); nequiv=25), 1e-11),
        ("Yukawa 2D, circles", Yukawa2D(2.0), n -> randn(rng, n), KernelIndependent(Yukawa2D(2.0); nequiv=24), 1e-11)),
        compress in (true, false)
    D = FlexibleFMM.dimension(m)
    D == 2 && compress && continue
    N = 4000
    pts = D == 3 ? mixed_points3(rng, N) : mixed_points(rng, N)
    τ = dens(N)
    f = FMM(m, pts; ppl=30, bbox=(zero(eltype(pts)), 1.0))
    st = build_expansions(f, pts, τ)
    @test FlexibleFMM.nlevels(f) >= 5
    plan = DevicePlan(f; compress=compress)
    comp = plan.blocks isa FlexibleFMM.BBCompressedM2L
    @test comp == (compress && D == 3)
    ds = (sources=st.sources[1], τ=st.τ[1])
    device_build_expansions!(plan, ds; sorted=true)
    @test mrd(vec(plan.multipoles), vec(st.multipoles)) < tol
    @test mrd(vec(plan.plocals), vec(st.plocals)) < tol
    @test mrd(vec(plan.locals), vec(st.locals)) < 100tol     # the downward pseudo-inverse amplifies the dense-vs-spectral difference
    u = similar(evaluate_at_sources(f, st))
    device_matvec!(u, plan, ds; sorted=true)
    @test mrd(u, evaluate_at_sources(f, st)) < tol
    @test mrd(u, direct_self(K, pts, τ)) < 1e-4
    # the matvec skips the translations to the nodes without points (`elists`, which the
    # comparison of all locals above covers): the locals of the others as before, those
    # of the empty leaves marked
    hs = f.tree.has_source
    empty = [i for i in eachindex(hs) if f.tree.leaf[i] && !hs[i]]
    @test !isempty(empty) && (comp ? any(!isnothing, plan.blocks.elists) : sum(x -> length(x.src), plan.elists) > 0)
    @test mrd(vec(plan.locals[:, hs]), vec(st.locals[:, hs])) < 100tol
    @test all(isnan, plan.locals[1, empty])
    # with `empty_leaves`, all of them, and the same potentials
    u2 = similar(u)
    device_matvec!(u2, plan, ds; sorted=true, empty_leaves=true)
    @test mrd(vec(plan.locals), vec(st.locals)) < 100tol
    @test mrd(u2, u) < 1e-13
end

# The black box: its compressed translations (the groups and the offsets' lists, in
# batches), the exact ones by class, the tensor-product passes, against the CPU driver
odd3d(s, t) = (d = t - s; exp(-sum(abs2, d)) / sqrt(sum(abs2, d) + 0.01d[1]^2))
@testset "device passes, black box: $(name)" for (name, m, dens, dtol) in (
        ("Laplace 3D", BlackBox(Laplace3D(); p=5), n -> randn(rng, n), 2e-4),            # 4.7e-5 measured
        ("Laplace 3D, charges and dipoles, exact translations", BlackBox(Laplace3D(); p=5, tol=0),
         n -> [(randn(rng), Dipole(randn(rng, P3))) for _ in 1:n], 3e-4),                 # 9.7e-5 measured: the dipoles
        ("Stokes 3D: forces, rotlets, doublets", BlackBox(Stokeslet3D(); p=4),
         n -> [(randn(rng, P3), Rotlet(randn(rng, P3)), Doublet(randn(rng, P3))) for _ in 1:n], 2e-3),
        ("Stokes 3D: stresslets and pressure", BlackBox(Stokeslet3D(); p=4, stresslets=true, pressure=true),
         n -> [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Rotlet(randn(rng, P3)),
                Doublet(randn(rng, P3))) for _ in 1:n], 2e-3),
        ("Stokes 3D: stresslets only", BlackBox(Stokeslet3D(); p=4, stresslets=true),
         n -> [Stresslet(randn(rng, P3), normalize(randn(rng, P3))) for _ in 1:n], 2e-3),
        ("Yukawa 3D (operators by level)", BlackBox(Yukawa3D(2.0); p=4), n -> randn(rng, n), 1e-3),
        ("Helmholtz 3D (complex)", BlackBox(Helmholtz3D(2.0); p=4), n -> randn(rng, n), 1e-3),
        ("a kernel of no closed form", BlackBox{3}(odd3d; p=4), n -> randn(rng, n), 2e-3),
        ("Laplace 2D", BlackBox(Laplace2D(); p=8), n -> randn(rng, n), 1e-6),
        ("Stokes 2D", BlackBox(Stokeslet2D(); p=8), n -> [(randn(rng, P2), Rotlet(randn(rng)), Doublet(randn(rng, P2))) for _ in 1:n],
         1e-6),
        ("Stokes 2D: stresslets and pressure", BlackBox(Stokeslet2D(); p=8, stresslets=true, pressure=true),
         n -> [(randn(rng, P2), Stresslet(randn(rng, P2), normalize(randn(rng, P2))), Doublet(randn(rng, P2))) for _ in 1:n], 1e-6))
    D = FlexibleFMM.dimension(m)
    N = 4000
    pts = D == 3 ? mixed_points3(rng, N) : mixed_points(rng, N)
    τ = dens(N)
    f = FMM(m, pts; ppl=30, bbox=(zero(eltype(pts)), 1.0))
    st = build_expansions(f, pts, τ)
    plan = DevicePlan(f)
    b = plan.blocks
    comp = FlexibleFMM._bb_compressed(m)
    @test comp == (b isa FlexibleFMM.BBCompressedM2L)
    ds = (sources=st.sources[1], τ=st.τ[1])
    device_build_expansions!(plan, ds; sorted=true)
    @test mrd(vec(plan.multipoles), vec(st.multipoles)) < 1e-12
    @test mrd(vec(plan.locals), vec(st.locals)) < 1e-11
    uh = evaluate_at_sources(f, st)
    u = similar(uh)
    device_matvec!(u, plan, ds; sorted=true)
    @test mrd(u, uh) < 1e-12
    @test mrd(u, direct_self(m.kernel, pts, τ)) < dtol
    if FlexibleFMM.supports_output(m, Pressure())             # the pressure: the locals' last component
        ph = evaluate_at_sources(f, st; output=Pressure())
        pu = similar(ph)
        device_matvec!(pu, plan, ds; sorted=true, output=Pressure())
        @test mrd(pu, ph) < 1e-12
        @test mrd(pu, direct_self(m.kernel, pts, τ; output=Pressure())) < dtol
    end
    if comp
        # the lists of targets with points and without (the groups depend on the points' fill)
        @test any(!isnothing, b.lists) && any(!isnothing, b.elists)
        # in batches of a few columns per offset, and with every parent pair that has work a
        # group, a few groups a GEMM; and without the groups: the same
        u2 = similar(u)
        try
            FlexibleFMM._BB_LIST_ENTRIES[] = 5 * length(FlexibleFMM.far_offsets(Val(D))) * (size(b.Mt, 1) + size(b.Lt, 1))
            p2 = DevicePlan(f)
            @test all(li -> li === nothing || li.lb <= 5, p2.blocks.lists)
            @test any(li -> li !== nothing && length(li.kb) > 1, p2.blocks.lists)
            device_build_expansions!(p2, ds; sorted=true)
            @test mrd(vec(p2.locals), vec(st.locals)) < 1e-11
            device_matvec!(u2, p2, ds; sorted=true)
            @test mrd(u2, uh) < 1e-12
            FlexibleFMM._BB_GROUP_FILL[] = 1e-9
            FlexibleFMM._BB_GROUP_ENTRIES[] = 3 * size(b.Bg, 1)
            p2 = DevicePlan(f)
            @test any(!isempty, p2.blocks.groups) && p2.blocks.gcap <= 3
            device_build_expansions!(p2, ds; sorted=true)
            @test mrd(vec(p2.locals), vec(st.locals)) < 1e-11
            device_matvec!(u2, p2, ds; sorted=true)
            @test mrd(u2, uh) < 1e-12
        finally
            FlexibleFMM._BB_LIST_ENTRIES[] = 1 << 25
            FlexibleFMM._BB_GROUP_ENTRIES[] = 1 << 25
            FlexibleFMM._BB_GROUP_FILL[] = 0.4
        end
        p3 = DevicePlan(f; block_m2l=false)
        @test all(isempty, p3.blocks.groups)
        device_matvec!(u2, p3, ds; sorted=true)
        @test mrd(u2, uh) < 1e-12
    end
end

@testset "device passes with low-rank class operators, $(name)" for (name, K, dens, m, tol, errtol) in (
        ("Laplace 3D, tol 1e-8", Laplace3D(), n -> randn(rng, n), CubeKernelIndependent{3}(Laplace3D(); p=8), 1e-8, 1e-7),
        ("Stokes 3D, tol 1e-6", Stokeslet3D(),
         n -> [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Doublet(randn(rng, P3))) for _ in 1:n],
         CubeKernelIndependent{3}(Stokeslet3D(); p=8), 1e-6, 1e-5))
    N = 4000
    pts = uniform_points3(rng, N)
    τ = dens(N)
    f = FMM(m, pts; ppl=40, bbox=(P3(0, 0, 0), 1.0))
    st = build_expansions(f, pts, τ)
    plan = DevicePlan(f; tol=tol, compress=false)
    @test !isempty(plan.M2Lb[3]) && all(size(B, 1) < size(B, 2) ÷ 2 for B in plan.M2Lb[3])   # ranks well below n
    ds = (sources=st.sources[1], τ=st.τ[1])
    u = similar(evaluate_at_sources(f, st))
    device_matvec!(u, plan, ds; sorted=true)
    @test mrd(u, evaluate_at_sources(f, st)) < errtol       # the compression sits below the method's accuracy
    @test mrd(u, direct_self(K, pts, τ)) < 10errtol
    # compressed on shared bases, tol the cutoff: ranks below n, the same accuracy
    pc = DevicePlan(f; tol=tol)
    b = pc.blocks
    @test b isa FlexibleFMM.BBCompressedM2L && size(b.Mt, 1) < size(st.multipoles, 1) && size(b.Lt, 1) < size(st.plocals, 1)
    device_matvec!(u, pc, ds; sorted=true)
    @test mrd(u, evaluate_at_sources(f, st)) < errtol
end

@testset "review: covariance, per-level ranks, complex densities" begin
    using FlexibleFMM: covariant, M2LOperator
    @test covariant(Laplace3D()) && covariant(Stokeslet3D()) && covariant(Yukawa3D(2.0)) && covariant(Laplace2D())
    @test !covariant(LaplaceDipoleTest(0.8)) && !covariant((s, t) -> 1.0)
    rngr = MersenneTwister(77)
    # a translation-invariant kernel without rotational covariance takes one operator per offset
    K = LaplaceDipoleTest(0.8)
    pts = [rand(rngr, SVector{2,Float64}) for _ in 1:700]
    τ = randn(rngr, 700)
    f = FMM(SquareKernelIndependent(K; p=8), pts; ppl=30, bbox=(SVector(0.0, 0.0), 1.0))
    st = build_expansions(f, pts, τ)
    plan = DevicePlan(f)
    @test length(plan.M2Lc[3]) == 40
    out = zeros(700)
    device_matvec!(out, plan, (sources=st.sources[1], τ=st.τ[1]); sorted=true)
    @test mrd(out, evaluate_at_sources(f, st)) < 1e-10
    fc = FMM(SquareKernelIndependent(Laplace2D(); p=8), pts; ppl=30, bbox=(SVector(0.0, 0.0), 1.0))
    @test length(DevicePlan(fc).M2Lc[3]) == 7
    # circles: one operator per class of the elements that permute their points, per offset without the covariance
    for (n, ncl) in ((24, 7), (26, 12), (25, 22))
        @test length(DevicePlan(FMM(KernelIndependent(Laplace2D(); nequiv=n), pts; ppl=30, bbox=(SVector(0.0, 0.0), 1.0))).M2Lc[3]) == ncl
    end
    fk = FMM(KernelIndependent(K; nequiv=24), pts; ppl=30, bbox=(SVector(0.0, 0.0), 1.0))
    stk = build_expansions(fk, pts, τ)
    plank = DevicePlan(fk)
    @test length(plank.M2Lc[3]) == 40
    device_matvec!(out, plank, (sources=stk.sources[1], τ=stk.τ[1]); sorted=true)
    @test mrd(out, evaluate_at_sources(fk, stk)) < 1e-10
    # low-rank workspaces follow each level's ranks for a kernel built per width
    pts3 = uniform_points3(rngr, 3000)
    τ3 = randn(rngr, 3000)
    fy = FMM(CubeKernelIndependent{3}(Yukawa3D(20.0); p=4), pts3; ppl=30, bbox=(P3(0, 0, 0), 1.0))
    sty = build_expansions(fy, pts3, τ3)
    plany = DevicePlan(fy; tol=1e-5)
    outy = zeros(3000)
    device_matvec!(outy, plany, (sources=sty.sources[1], τ=sty.τ[1]); sorted=true)
    @test mrd(outy, evaluate_at_sources(fy, sty)) < 1e-4
    # complex densities with a real kernel: the plan's element type
    τc = randn(rngr, ComplexF64, 3000)
    fl = FMM(CubeKernelIndependent{3}(Laplace3D(); p=6), pts3; ppl=30, bbox=(P3(0, 0, 0), 1.0))
    stc = build_expansions(fl, pts3, τc)
    planc = DevicePlan(fl; eltype=ComplexF64)
    @test eltype(planc.multipoles) == ComplexF64
    outc = zeros(ComplexF64, 3000)
    device_matvec!(outc, planc, (sources=stc.sources[1], τ=stc.τ[1]); sorted=true)
    @test mrd(outc, evaluate_at_sources(fl, stc)) < 1e-10
    @test_throws ArgumentError DevicePlan(fl; eltype=Float32)
end

@testset "device locals of the real leaves only" begin
    rngl = MersenneTwister(92)
    pts = mixed_points3(rngl, 4000)
    τ = randn(rngl, 4000)
    f = FMM(CubeKernelIndependent{3}(Laplace3D(); p=6), pts; ppl=30, bbox=(P3(0, 0, 0), 1.0))
    st = build_expansions(f, pts, τ)
    plan = DevicePlan(f)
    ds = (sources=st.sources[1], τ=st.τ[1])
    device_build_expansions!(plan, ds; sorted=true)
    # the pseudo-inverse amplifies roundoff differences of the two paths (1e-10 relative
    # in the locals at this order); the fields agree
    out = zeros(4000)
    device_matvec!(out, plan, ds; sorted=true)
    @test mrd(out, evaluate_at_sources(f, st)) < 1e-10
    nonleaf = [i for i in 1:length(f.tree.leaf) if !f.tree.leaf[i]]
    @test all(i -> all(iszero, view(plan.locals, :, i)), nonleaf)
    # one column per real leaf, rounded up to the padding grid of the GEMM buffers
    @test all(l -> size(plan.Ldn[l], 2) == FlexibleFMM._pad_cols(max(1, length(f.leaf_nodes[l]))), 1:plan.nlevels)
end

@testset "the device-built lists equal the host's, and inputs in the original order" begin
    using FlexibleFMM: class_lists, far_offsets, pair_range, is_far_offset
    rng = MersenneTwister(31)
    pts = mixed_points3(rng, 20000)
    box = (P3(0, 0, 0), 1.0)
    for m in (CubeKernelIndependent{3}(Laplace3D(); p=4), SphericalHarmonics(Laplace3D(); p=6))
        f = FMM(m, pts; ppl=60, bbox=box)
        plan = DevicePlan(f; merge_levels=false, compress=false)     # the class lists (compressed ones have their own)
        @test !plan.merged
        tree = f.tree
        ops3 = f.ops[min(3, FlexibleFMM.nlevels(f))]
        sc = m isa SphericalHarmonics ? ops3.extra.sc :                 # the classes the plan uses
             FlexibleFMM.class_operators(m.kernel, ops3.extra.small, ops3.extra.embed, ops3.width, ops3.extra.p)[1]
        nclass = length(sc.reps)
        for l in 3:FlexibleFMM.nlevels(f)
            il = tree.ilists[l]
            li, le = plan.lists[l], plan.elists[l]
            lo = first(tree.level_range[l])
            # the (target, source, offset) triples
            host = sort!([(il.tgt[q], il.src[q], fi) for fi in eachindex(sc.class) for q in pair_range(il, fi)])
            # the pairs of the targets with points and of those without (empty leaves)
            triples(x) = [(lo + Int(x.rtgt[r]) - 1, Int(x.src[p]), Int(x.f[p])) for r in 1:length(x.rtgt) for p in x.rptr[r]:x.rptr[r+1]-1]
            dev = sort!(vcat(triples(li), triples(le)))
            @test host == dev
            hs = tree.has_source
            @test all(hs[t] for (t, _, _) in triples(li)) && !any(hs[t] for (t, _, _) in triples(le))
            # the class lists: the same pairs per class (the device orders a class's targets
            # by node, the host by Morton key; each target's pairs are consecutive in both),
            # a class's pairs those of its chunks in the two lists
            cl = class_lists(il, sc.class, nclass, lo)
            byclass = [Tuple{Int,Int}[] for _ in 1:nclass]
            for (x, chs) in ((li, plan.chunks[l]), (le, plan.echunks[l])), ch in chs, p in ch.a:ch.a+ch.npk-1
                push!(byclass[ch.class], (Int(x.src[p]), Int(x.f[p])))
            end
            for c in 1:nclass
                @test sort(byclass[c]) == sort(collect(zip(Int.(cl[c].src), Int.(cl[c].f))))
            end
            # the chunks cover each class's pairs once, with the runs of their pairs
            for (x, chs) in ((li, plan.chunks[l]), (le, plan.echunks[l])), ch in chs
                @test ch.npk <= ch.len && ch.r1 <= ch.r2
                @test x.rptr[ch.r1] <= ch.a && (ch.r2 == length(x.rtgt) || x.rptr[ch.r2+1] > ch.a + ch.npk - 1)
            end
            @test sum(ch.npk for ch in plan.chunks[l]; init=0) + sum(ch.npk for ch in plan.echunks[l]; init=0) == length(il.tgt)
        end
        # the matvec from inputs in the original order equals the one from the tree's order
        τ = randn(rng, length(pts))
        st = build_expansions(f, pts, τ)
        u1 = device_matvec!(similar(τ), plan, (sources=st.sources[1], τ=st.τ[1]); sorted=true)
        u2 = device_matvec!(similar(τ), plan, (sources=pts, τ=τ))
        @test u1 == u2
        @test mrd(u2, evaluate_at_sources(f, st)) < 1e-10
        # merged (the default for a homogeneous kernel): the pairs of all levels as one
        # list in the slot of level 3, and the same potentials
        pm = DevicePlan(f; block_m2l=false, compress=false)
        @test pm.merged && all(isempty, pm.chunks[4:end]) && pm.blocks === nothing
        lm, lme = pm.lists[3], pm.elists[3]
        lo3 = first(tree.level_range[3])
        host = sort!([(tree.ilists[l].tgt[q], tree.ilists[l].src[q], fi) for l in 3:FlexibleFMM.nlevels(f) for fi in eachindex(sc.class)
                      for q in pair_range(tree.ilists[l], fi)])
        triples3(x) = [(lo3 + Int(x.rtgt[r]) - 1, Int(x.src[p]), Int(x.f[p])) for r in 1:length(x.rtgt) for p in x.rptr[r]:x.rptr[r+1]-1]
        dev = sort!(vcat(triples3(lm), triples3(lme)))
        @test host == dev
        @test sum(ch.npk for ch in pm.chunks[3]; init=0) + sum(ch.npk for ch in pm.echunks[3]; init=0) == length(host)
        @test mrd(device_matvec!(similar(τ), pm, (sources=pts, τ=τ)), u2) < 1e-13
        # by parent pairs (the default for the cube method): a parent pair (P, Q) is the
        # pairs of P's children (all targets, with points or not) and Q's children with
        # sources at a far offset; with the lists, the host's pairs once each
        pb = DevicePlan(f; compress=false)
        if m isa CubeKernelIndependent
            bm = pb.blocks
            @test bm !== nothing && !isempty(bm.chunks)
            fidx = Dict(o => i for (i, o) in enumerate(far_offsets(Val(3))))
            hs, cf, cell = tree.has_source, tree.child_first, tree.cell
            blocks = Tuple{Int,Int,Int}[]
            for r in 1:length(bm.rtgt), p in bm.rptr[r]:bm.rptr[r+1]-1, a in 0:7, b in 0:7
                t, s = Int(bm.rtgt[r]) + a, Int(bm.src[p]) + b
                o = cell[s] - cell[t]
                hs[s] && is_far_offset(o) && push!(blocks, (t, s, fidx[o]))
            end
            @test !isempty(blocks) && length(blocks) < length(host)
            @test host == sort!(vcat(blocks, triples3(pb.lists[3]), triples3(pb.elists[3])))
            # a parent pair takes some children without points (on the targets' side) or sources
            @test any(!hs[t] for (t, _, _) in blocks) && any(!hs[Int(s) + b] for s in bm.src for b in 0:7)
            # the matvec, and the expansions with the empty leaves' locals
            @test mrd(device_matvec!(similar(τ), pb, (sources=pts, τ=τ)), u2) < 1e-13
            device_build_expansions!(pb, (sources=pts, τ=τ)); device_build_expansions!(pm, (sources=pts, τ=τ))
            @test mrd(vec(pb.plocals), vec(pm.plocals)) < 1e-13
        else
            @test pb.blocks === nothing
        end
    end
end

@testset "the levels' translations together: the log law of the 2D Laplace kernel" begin
    rngl = MersenneTwister(79)
    pts = mixed_points(rngl, 3000)
    τ = randn(rngl, 3000)
    C = log_scaling(Laplace2D())
    for m in (KernelIndependent(Laplace2D(); nequiv=24), SquareKernelIndependent(Laplace2D(); p=8))
        f = FMM(m, pts; ppl=30, bbox=(SVector(0.0, 0.0), 1.0))
        L = FlexibleFMM.nlevels(f)
        @test L >= 5
        # the law, of the operators built per level: M2L(w) = M2L(w₃) + C·log(w/w₃)·𝟙𝟙ᵀ
        pl = DevicePlan(f; merge_levels=false)
        @test !pl.merged && all(!isempty, pl.chunks[3:L])
        for l in 4:L, c in eachindex(pl.M2Lc[l])
            A, A3 = pl.M2Lc[l][c], pl.M2Lc[3][c]
            @test maximum(abs, A .- (A3 .+ C * log(f.ops[l].width / f.ops[3].width))) < 1e-13 * maximum(abs, A3)
        end
        # the default: the operators of level 3 with a column of ones, and one list
        pm = DevicePlan(f)
        @test pm.merged && all(isempty, pm.chunks[4:L])
        @test all(pm.M2Lc[3][c] == hcat(pl.M2Lc[3][c], ones(size(pl.M2Lc[3][c], 1))) for c in eachindex(pl.M2Lc[3]))
        st = build_expansions(f, pts, τ)
        ds = (sources=st.sources[1], τ=st.τ[1])
        up = device_matvec!(similar(τ), pl, ds; sorted=true)
        um = device_matvec!(similar(τ), pm, ds; sorted=true)
        @test mrd(vec(pm.plocals), vec(pl.plocals)) < 1e-13
        @test mrd(um, up) < 1e-13
        @test mrd(um, evaluate_at_sources(f, st)) < 1e-11
        # complex densities through the log term
        τc = randn(rngl, ComplexF64, 3000)
        stc = build_expansions(f, pts, τc)
        uc = device_matvec!(similar(τc), DevicePlan(f; eltype=ComplexF64), (sources=stc.sources[1], τ=stc.τ[1]); sorted=true)
        @test mrd(uc, evaluate_at_sources(f, stc)) < 1e-11
    end
    # per level where the law does not serve: low-rank factors, a kernel with a length scale
    fs = FMM(SquareKernelIndependent(Laplace2D(); p=8), pts; ppl=30, bbox=(SVector(0.0, 0.0), 1.0))
    @test !DevicePlan(fs; tol=1e-6).merged
    pts3 = uniform_points3(rngl, 3000)
    @test !DevicePlan(FMM(CubeKernelIndependent{3}(Yukawa3D(2.0); p=4), pts3; ppl=30, bbox=(P3(0, 0, 0), 1.0))).merged
end

@testset "plan robustness: bounds, non-finite inputs, padded buffers, shared device operators" begin
    rngr = MersenneTwister(93)
    # the size-agnostic bounds against the host's, around the work-item count
    for n in (1, 7, 16384, 16385, 50003), T in (Float64, Float32)
        xs = [rand(rngr, SVector{3,T}) .- T(0.5) for _ in 1:n]
        lo, hi = FlexibleFMM._device_bounds(xs)
        @test lo == reduce((a, b) -> min.(a, b), xs) && hi == reduce((a, b) -> max.(a, b), xs)
    end
    @test_throws ArgumentError FlexibleFMM._device_bounds(P3[])
    # the padding grid: at least the count, at most an eighth more, 16 at least, a fixed point,
    # eight values per octave
    pad = FlexibleFMM._pad_cols
    @test all(n -> pad(n) >= n && pad(pad(n)) == pad(n), 1:5000) && pad(1) == 16
    @test all(n -> pad(n) <= n + n ÷ 8, 17:100_000)
    @test length(unique(pad.(17:2^20))) == 8 * 16
    # a non-finite point is reported as such, on the host and from device points
    m = CubeKernelIndependent{3}(Laplace3D(); p=4)
    N = 3000
    pts = mixed_points3(rngr, N)
    τ = randn(rngr, N)
    box = (P3(0, 0, 0), 1.0)
    for bad in (P3(NaN, 0.5, 0.5), P3(0.5, Inf, 0.5))
        q = copy(pts)
        q[17] = bad
        e1 = try FMM(m, q; ppl=40, bbox=box); nothing catch e; e end
        e2 = try DevicePlan(m, q; ppl=40, bbox=box); nothing catch e; e end
        @test e1 isa ArgumentError && occursin("finite", e1.msg)
        @test e2 isa ArgumentError && occursin("finite", e2.msg)
    end
    # a plan recovers from a non-finite density: the next application is a clean plan's, bitwise
    # (the backends that read a GEMM's output at β = 0, Metal's, are checked in bench/gpu/metal_checks.jl)
    cache = OperatorCache(m)
    plan = DevicePlan(m, pts; ppl=40, bbox=box, cache=cache)
    ds = (sources=pts, τ=τ)
    u0 = device_matvec!(zeros(N), plan, ds)
    τbad = copy(τ)
    τbad[5] = NaN
    @test any(isnan, device_matvec!(zeros(N), plan, (sources=pts, τ=τbad)))
    @test device_matvec!(zeros(N), plan, ds) == u0
    # plans built with one cache share the operators' device copies and add nothing to it;
    # the rescaled levels of a homogeneous kernel share one copy of their common matrices
    n1 = length(cache.device)
    plan2 = DevicePlan(m, pts; ppl=40, bbox=box, cache=cache)
    L = plan.nlevels
    @test length(cache.device) == n1
    @test all(l -> plan2.M2M[l] === plan.M2M[l] && plan2.Uh_dn[l] === plan.Uh_dn[l] && plan2.V_up[l] === plan.V_up[l], 1:L)
    @test all(l -> all(plan2.M2Lc[l] .=== plan.M2Lc[l]), 3:L)
    @test plan.blocks isa FlexibleFMM.BBCompressedM2L && all(plan2.blocks.U .=== plan.blocks.U) && all(plan2.blocks.Vt .=== plan.blocks.Vt)
    @test all(l -> plan.M2M[l] === plan.M2M[1] && plan.L2L[l] === plan.L2L[1], 1:L)
    # a plan from a fresh cache gives the same result, bitwise
    @test device_matvec!(zeros(N), DevicePlan(m, pts; ppl=40, bbox=box), ds) == u0
    # the low-rank factors are computed once per tolerance
    mS = CubeKernelIndependent{3}(Stokeslet3D(); p=5)
    cS = OperatorCache(mS)
    τS = [randn(rngr, P3) for _ in 1:N]
    pa = DevicePlan(mS, pts; ppl=40, bbox=box, cache=cS, tol=1e-6, compress=false)
    pb = DevicePlan(mS, pts; ppl=40, bbox=box, cache=cS, tol=1e-6, compress=false)
    pq = DevicePlan(mS, pts; ppl=40, bbox=box, cache=cS, tol=1e-4, compress=false)
    @test pb.M2Lb[3][1] === pa.M2Lb[3][1] && pq.M2Lb[3][1] !== pa.M2Lb[3][1]
    ua = device_matvec!(similar(τS), pa, (sources=pts, τ=τS))
    @test device_matvec!(similar(τS), pb, (sources=pts, τ=τS)) == ua
    # the harmonic methods: the class representatives, and the Stokes method's dense M2M and L2L
    for mh in (SphericalHarmonics(Laplace3D(); p=8), StokesHarmonics(Stokeslet3D(); p=6))
        ch = OperatorCache(mh)
        h1 = DevicePlan(mh, pts; ppl=40, bbox=box, cache=ch)
        nh = length(ch.device)
        h2 = DevicePlan(mh, pts; ppl=40, bbox=box, cache=ch)
        @test length(ch.device) == nh
        @test all(h2.M2Lc[3] .=== h1.M2Lc[3]) && all(l -> h2.M2M[l] === h1.M2M[l] && h2.L2L[l] === h1.L2L[l], 1:h1.nlevels)
    end
end

# On the CPU backend the self evaluation runs the work items on Julia threads with the
# host's loops (`_evaluate_leaves_threads!`, the default there); the kernel by tiles
# (`_CPU_LEAVES[] = false`; on KernelAbstractions 0.9 the evaluation by targets) gives
# the same values to rounding: the black box, the cube's large surface, a harmonic
# method, Stokes densities with stresslets, the gradient and the pressure, and two
# groups, the targets apart (1e-15 measured)
@testset "device self evaluation on Julia threads against the kernel" begin
    N = 3000
    pts = mixed_points3(rng, N)
    box = (zero(eltype(pts)), 1.0)
    stokes(n) = [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3)))) for _ in 1:n]
    cases = (("black box, Laplace", BlackBox(Laplace3D(); p=5), randn(rng, N), Potential(), zeros(N)),
             ("black box, Laplace gradient", BlackBox(Laplace3D(); p=5), randn(rng, N), Gradient(), zeros(P3, N)),
             ("cube, Laplace gradient", CubeKernelIndependent{3}(Laplace3D(); p=5), randn(rng, N), Gradient(), zeros(P3, N)),
             ("cube, Stokes with stresslets", CubeKernelIndependent{3}(Stokeslet3D(); p=5), stokes(N), Potential(), zeros(P3, N)),
             ("black box, Stokes pressure", BlackBox(Stokeslet3D(); p=4, stresslets=true, pressure=true), stokes(N),
              Pressure(), zeros(N)),
             ("spherical harmonics, Laplace", SphericalHarmonics(Laplace3D(); p=6), randn(rng, N), Potential(), zeros(N)))
    old = FlexibleFMM._CPU_LEAVES[]
    try
        for (name, m, τ, output, o) in cases
            plan = DevicePlan(m, pts; ppl=40, bbox=box)
            ds = (sources=pts, τ=τ)
            FlexibleFMM._CPU_LEAVES[] = true
            u1 = device_matvec!(copy(o), plan, ds; output=output)
            FlexibleFMM._CPU_LEAVES[] = false
            u0 = device_matvec!(copy(o), plan, ds; output=output)
            @test mrd(u1, u0) < 1e-13
        end
        # two groups: the sources, and targets apart with zero densities (as one type)
        tg = mixed_points3(rng, 1000)
        plan = DevicePlan(BlackBox(Laplace3D(); p=5), (pts, tg); ppl=40, bbox=box)
        ds = (sources=(pts, tg), τ=(randn(rng, N), zeros(length(tg))))
        FlexibleFMM._CPU_LEAVES[] = true
        u1 = device_matvec!((zeros(N), zeros(length(tg))), plan, ds)
        FlexibleFMM._CPU_LEAVES[] = false
        u0 = device_matvec!((zeros(N), zeros(length(tg))), plan, ds)
        @test mrd(u1[1], u0[1]) < 1e-13 && mrd(u1[2], u0[2]) < 1e-13
    finally
        FlexibleFMM._CPU_LEAVES[] = old
    end
end
