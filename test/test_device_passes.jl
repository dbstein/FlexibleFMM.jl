# The expansion passes on KernelAbstractions' CPU backend (POCL) against the host driver on the
# same tree: multipoles, partial locals, locals and the self evaluation. The host's accuracy is
# the host files' business; here the device must equal the host to rounding. The main suite's
# smoke set of the device passes, one type combination each:
#   the cube method, Laplace 3D: compressed on shared bases (the default), by parent pairs
#     (`BlockM2L`) and classes, per level, low rank, complex densities; the lists against the
#     host's; the plan's utilities and its recovery from a non-finite density;
#   the black box, Stokes 3D: three components, its device kernels and the knobs of its
#     compressed translations; stresslets in and the pressure out (the extended Stokeslet).
# On POCL the S2M of the cube goes by tiles in local memory (`_s2m_tiles_kernel!`), the black
# box's M2M and L2L by tensor products (`_bb_m2m_kernel!`, `_bb_l2l_kernel!`), and every self
# evaluation on Julia threads (`_evaluate_leaves_threads!`); the GPUs' kernel by tiles
# (`_evaluate_leaves_kernel!`) is checked against it in the last test set. The black-box run also
# evaluates at targets (`_evaluate_chebyshev_kernel!`), the only run that does.
# In test/extended/device_passes.jl, to run when device code changes: the cube method for the
# Stokeslet (three components by class) and Yukawa 3D (operators per level), circles and squares
# in 2D (the log law, the classes of 26 and 25 points), a kernel without rotational covariance,
# the black box's exact translations by class, the black box in 2D and its extended Stokeslet
# (stresslets alone; in 2D), and the self evaluation's two paths on more methods.
using FlexibleFMM: nlevels, BBCompressedM2L, BlockM2L
rng = Xoshiro(45)
const BOX3 = (P3(0, 0, 0), 1.0)

# The device's expansions and potentials against the host's, for a plan on the host FMM `f`:
# the worst relative difference of the multipoles and partial locals; of the locals, which the
# downward pseudo-inverse amplifies; and of the matvec. Also the empty leaves: the matvec skips
# the translations to the leaves without points and marks their locals (NaN), and computes
# them with `empty_leaves=true`.
function passes_against_host(plan, f, st, uh)
    ds = (sources=st.sources[1], τ=st.τ[1])
    device_build_expansions!(plan, ds; sorted=true)
    e_up = max(mrd(vec(plan.multipoles), vec(st.multipoles)), mrd(vec(plan.plocals), vec(st.plocals)))
    e_loc = mrd(vec(plan.locals), vec(st.locals))
    u = device_matvec!(similar(uh), plan, ds; sorted=true)
    e_u = mrd(u, uh)
    hs = f.tree.has_source
    empty = [i for i in eachindex(hs) if f.tree.leaf[i] && !hs[i]]
    skipped = !isempty(empty) && all(isnan, plan.locals[1, empty]) && FlexibleFMM._skips_empty(plan)
    e_loc = max(e_loc, mrd(vec(plan.locals[:, hs]), vec(st.locals[:, hs])))
    u2 = device_matvec!(similar(uh), plan, ds; sorted=true, empty_leaves=true)
    e_loc = max(e_loc, mrd(vec(plan.locals), vec(st.locals)))
    e_u = max(e_u, mrd(u2, uh))
    return (; e_up, e_loc, e_u, skipped)
end

@testset "cube, Laplace 3D: compressed, by parent pairs and classes, low rank, complex densities" begin
    N = 1500
    pts = mixed_points3(rng, N)
    τ = randn(rng, N)
    f = FMM(CubeKernelIndependent{3}(Laplace3D(); p=6), pts; ppl=10, bbox=BOX3)
    @test nlevels(f) >= 5 && any(f.tree.ghost)
    st = build_expansions(f, pts, τ)
    uh = evaluate_at_sources(f, st)
    ds = (sources=st.sources[1], τ=st.τ[1])
    pc = DevicePlan(f)                                  # compressed on shared bases (at p = 6 at full rank)
    pb = DevicePlan(f; compress=false)                  # by parent pairs, the rest by class
    @test pc.blocks isa BBCompressedM2L && pb.blocks isa BlockM2L && pc.merged && pb.merged
    rc, rb = passes_against_host(pc, f, st, uh), passes_against_host(pb, f, st, uh)
    @test rc.skipped && rb.skipped
    @test max(rc.e_up, rb.e_up) < 3e-11  # measured 3.3e-12 (the multipoles: the upward pseudo-inverse)
    @test max(rc.e_loc, rb.e_loc) < 1e-9  # measured 1.2e-10
    @test max(rc.e_u, rb.e_u) < 1e-14  # measured 9.9e-16
    # the locals of the real leaves only, one column each, rounded up to the padding grid of the GEMM buffers
    device_build_expansions!(pc, ds; sorted=true)
    @test all(i -> f.tree.leaf[i] || all(iszero, view(pc.locals, :, i)), axes(pc.locals, 2))
    @test all(l -> size(pc.Ldn[l], 2) == FlexibleFMM._pad_cols(max(1, length(f.leaf_nodes[l]))), 1:pc.nlevels)
    # low-rank class operators (`M2Lb`), and the compression at that cutoff: ranks below n, the compression's
    # error below the method's
    tol = 1e-6
    pl = DevicePlan(f; tol=tol, compress=false)
    n = size(st.multipoles, 1)
    @test !isempty(pl.M2Lb[3]) && maximum(size(B, 1) for B in pl.M2Lb[3]) / n < 0.5  # measured 0.30
    plc = DevicePlan(f; tol=tol)
    @test size(plc.blocks.Mt, 1) < n && size(plc.blocks.Lt, 1) < size(st.plocals, 1)
    elr = max(mrd(device_matvec!(similar(uh), pl, ds; sorted=true), uh), mrd(device_matvec!(similar(uh), plc, ds; sorted=true), uh))
    @test elr < 8e-6  # measured 8.0e-7
    # complex densities with a real kernel: the plan's element type
    τc = randn(rng, ComplexF64, N)
    stc = build_expansions(f, pts, τc)
    pz = DevicePlan(f; eltype=ComplexF64)
    @test eltype(pz.multipoles) == ComplexF64
    ez = mrd(device_matvec!(zeros(ComplexF64, N), pz, (sources=stc.sources[1], τ=stc.τ[1]); sorted=true), evaluate_at_sources(f, stc))
    @test ez < 1e-14  # measured 7.1e-16
    @test_throws ArgumentError DevicePlan(f; eltype=Float32)
end

@testset "cube, Laplace 3D: the device-built lists equal the host's, and inputs in the original order" begin
    using FlexibleFMM: class_lists, far_offsets, pair_range, is_far_offset
    N = 1500
    pts = mixed_points3(rng, N)
    f = FMM(CubeKernelIndependent{3}(Laplace3D(); p=6), pts; ppl=10, bbox=BOX3)
    L = nlevels(f)
    tree = f.tree
    hs = tree.has_source
    # per level, the class lists in chunks of 64 pairs (several per class)
    plan = DevicePlan(f; merge_levels=false, compress=false, chunk=64)
    @test !plan.merged && plan.blocks === nothing
    ops3 = f.ops[3]
    sc = FlexibleFMM.class_operators(f.method.kernel, ops3.extra.small, ops3.extra.embed, ops3.width, ops3.extra.p)[1]
    nclass = length(sc.reps)
    triples(x, lo) = [(lo + Int(x.rtgt[r]) - 1, Int(x.src[p]), Int(x.f[p])) for r in 1:length(x.rtgt) for p in x.rptr[r]:x.rptr[r+1]-1]
    nbad = 0
    for l in 3:L
        il = tree.ilists[l]
        li, le = plan.lists[l], plan.elists[l]
        lo = first(tree.level_range[l])
        # the (target, source, offset) triples; those of the targets with points and of those without
        host = sort!([(il.tgt[q], il.src[q], fi) for fi in eachindex(sc.class) for q in pair_range(il, fi)])
        nbad += host != sort!(vcat(triples(li, lo), triples(le, lo)))
        nbad += !(all(hs[t] for (t, _, _) in triples(li, lo)) && !any(hs[t] for (t, _, _) in triples(le, lo)))
        # the class lists: the same pairs per class (the device orders a class's targets by node, the host by
        # Morton key; each target's pairs are consecutive in both), a class's pairs those of its chunks
        cl = class_lists(il, sc.class, nclass, lo)
        byclass = [Tuple{Int,Int}[] for _ in 1:nclass]
        for (x, chs) in ((li, plan.chunks[l]), (le, plan.echunks[l])), ch in chs, p in ch.a:ch.a+ch.npk-1
            push!(byclass[ch.class], (Int(x.src[p]), Int(x.f[p])))
        end
        nbad += count(c -> sort(byclass[c]) != sort(collect(zip(Int.(cl[c].src), Int.(cl[c].f)))), 1:nclass)
        # the chunks cover each class's pairs once, with the runs of their pairs
        for (x, chs) in ((li, plan.chunks[l]), (le, plan.echunks[l])), ch in chs
            nbad += !(ch.npk <= ch.len && ch.r1 <= ch.r2 && x.rptr[ch.r1] <= ch.a &&
                      (ch.r2 == length(x.rtgt) || x.rptr[ch.r2+1] > ch.a + ch.npk - 1))
        end
        nbad += sum(ch.npk for ch in plan.chunks[l]; init=0) + sum(ch.npk for ch in plan.echunks[l]; init=0) != length(il.tgt)
    end
    @test nbad == 0
    @test maximum(l -> count(ch -> ch.class == 1, plan.chunks[l]), 3:L) > 1            # a class in several chunks
    # the matvec from inputs in the original order equals the one from the tree's order, bitwise
    τ = randn(rng, N)
    st = build_expansions(f, pts, τ)
    u1 = device_matvec!(similar(τ), plan, (sources=st.sources[1], τ=st.τ[1]); sorted=true)
    u2 = device_matvec!(similar(τ), plan, (sources=pts, τ=τ))
    @test u1 == u2
    @test mrd(u2, evaluate_at_sources(f, st)) < 1e-14  # measured 6.4e-16
    # merged (the default for a homogeneous kernel): the pairs of all levels as one list in the slot of level 3
    pm = DevicePlan(f; block_m2l=false, compress=false)
    @test pm.merged && all(isempty, pm.chunks[4:end]) && pm.blocks === nothing
    lo3 = first(tree.level_range[3])
    host = sort!([(tree.ilists[l].tgt[q], tree.ilists[l].src[q], fi) for l in 3:L for fi in eachindex(sc.class)
                  for q in pair_range(tree.ilists[l], fi)])
    @test host == sort!(vcat(triples(pm.lists[3], lo3), triples(pm.elists[3], lo3)))
    @test sum(ch.npk for ch in pm.chunks[3]; init=0) + sum(ch.npk for ch in pm.echunks[3]; init=0) == length(host)
    @test mrd(device_matvec!(similar(τ), pm, (sources=pts, τ=τ)), u2) < 1e-14  # measured 6.1e-16
    # by parent pairs (the default for the cube method): a parent pair (P, Q) is the pairs of P's children (all
    # targets, with points or not) and Q's children with sources at a far offset; with the lists, the host's
    # pairs once each
    pb = DevicePlan(f; compress=false)
    bm = pb.blocks
    @test bm isa BlockM2L && !isempty(bm.chunks)
    fidx = Dict(o => i for (i, o) in enumerate(far_offsets(Val(3))))
    cf, cell = tree.child_first, tree.cell
    blocks = Tuple{Int,Int,Int}[]
    for r in 1:length(bm.rtgt), p in bm.rptr[r]:bm.rptr[r+1]-1, a in 0:7, b in 0:7
        t, s = Int(bm.rtgt[r]) + a, Int(bm.src[p]) + b
        o = cell[s] - cell[t]
        hs[s] && is_far_offset(o) && push!(blocks, (t, s, fidx[o]))
    end
    @test !isempty(blocks) && length(blocks) < length(host)
    @test host == sort!(vcat(blocks, triples(pb.lists[3], lo3), triples(pb.elists[3], lo3)))
    # a parent pair takes some children without points (on the targets' side) or sources
    @test any(!hs[t] for (t, _, _) in blocks) && any(!hs[Int(s) + b] for s in bm.src for b in 0:7)
    @test mrd(device_matvec!(similar(τ), pb, (sources=pts, τ=τ)), u2) < 1e-14  # measured 7.2e-16
    device_build_expansions!(pb, (sources=pts, τ=τ))
    device_build_expansions!(pm, (sources=pts, τ=τ))
    @test mrd(vec(pb.plocals), vec(pm.plocals)) < 2e-14  # measured 1.3e-15
end

@testset "cube, Laplace 3D: plan utilities, non-finite inputs, shared device operators" begin
    rngr = Xoshiro(93)
    # the size-agnostic bounds against the host's, around the work-item count
    nbad = 0
    for n in (1, 7, 16384, 16385, 50003), T in (Float64, Float32)
        xs = [rand(rngr, SVector{3,T}) .- T(0.5) for _ in 1:n]
        lo, hi = FlexibleFMM._device_bounds(xs)
        nbad += !(lo == reduce((a, b) -> min.(a, b), xs) && hi == reduce((a, b) -> max.(a, b), xs))
    end
    @test nbad == 0
    @test_throws ArgumentError FlexibleFMM._device_bounds(P3[])
    # the padding grid: at least the count, at most an eighth more, 16 at least, a fixed point, eight values per octave
    pad = FlexibleFMM._pad_cols
    @test all(n -> pad(n) >= n && pad(pad(n)) == pad(n), 1:5000) && pad(1) == 16
    @test all(n -> pad(n) <= n + n ÷ 8, 17:100_000)
    @test length(unique(pad.(17:2^20))) == 8 * 16
    # a non-finite point is reported as such, on the host and from device points
    m = CubeKernelIndependent{3}(Laplace3D(); p=6)
    N = 1000
    pts = mixed_points3(rngr, N)
    τ = randn(rngr, N)
    for bad in (P3(NaN, 0.5, 0.5), P3(0.5, Inf, 0.5))
        q = copy(pts)
        q[17] = bad
        e1 = try FMM(m, q; ppl=10, bbox=BOX3); nothing catch e; e end
        e2 = try DevicePlan(m, q; ppl=10, bbox=BOX3); nothing catch e; e end
        @test e1 isa ArgumentError && occursin("finite", e1.msg) && e2 isa ArgumentError && occursin("finite", e2.msg)
    end
    # a plan recovers from a non-finite density: the next application is a clean plan's, bitwise (the backends that
    # read a GEMM's output at β = 0, Metal's, are checked in bench/gpu/metal_checks.jl)
    f = FMM(m, pts; ppl=10, bbox=BOX3)
    cache = f.cache
    plan = DevicePlan(f)
    ds = (sources=pts, τ=τ)
    u0 = device_matvec!(zeros(N), plan, ds)
    τbad = copy(τ)
    τbad[5] = NaN
    @test any(isnan, device_matvec!(zeros(N), plan, (sources=pts, τ=τbad)))
    @test device_matvec!(zeros(N), plan, ds) == u0
    # plans built with one cache share the operators' device copies and add nothing to it; the rescaled levels of a
    # homogeneous kernel share one copy of their common matrices
    n1 = length(cache.device)
    plan2 = DevicePlan(f)
    L = plan.nlevels
    @test length(cache.device) == n1
    @test all(l -> plan2.M2M[l] === plan.M2M[l] && plan2.Uh_dn[l] === plan.Uh_dn[l] && plan2.V_up[l] === plan.V_up[l], 1:L)
    @test all(plan2.blocks.U .=== plan.blocks.U) && all(plan2.blocks.Vt .=== plan.blocks.Vt)
    @test all(l -> plan.M2M[l] === plan.M2M[1] && plan.L2L[l] === plan.L2L[1], 1:L)
    pb, pb2 = DevicePlan(f; compress=false), DevicePlan(f; compress=false)
    @test all(l -> all(pb2.M2Lc[l] .=== pb.M2Lc[l]), 3:L)
    # a plan from a fresh cache gives the same result, bitwise
    @test device_matvec!(zeros(N), DevicePlan(FMM(m, pts; ppl=10, bbox=BOX3)), ds) == u0
end

# The black box: its compressed translations (the sibling groups and the offsets' lists, in batches), its S2M, the
# evaluation of its local series and its tensor-product M2M and L2L, against the host driver
@testset "black box, Stokes 3D: forces, doublets, rotlets; groups and batches" begin
    N = 1500
    pts = mixed_points3(rng, N)
    τ = [(randn(rng, P3), Doublet(randn(rng, P3)), Rotlet(randn(rng, P3))) for _ in 1:N]
    m = BlackBox{3}(Stokeslet3D(); p=4)
    f = FMM(m, pts; ppl=10, bbox=BOX3)
    @test nlevels(f) >= 5
    st = build_expansions(f, pts, τ)
    uh = evaluate_at_sources(f, st)
    ds = (sources=st.sources[1], τ=st.τ[1])
    plan = DevicePlan(f)
    b = plan.blocks
    @test b isa BBCompressedM2L && FlexibleFMM._bb_tensor(plan.dev.far, Val(3), Float64, FlexibleFMM.CPU())
    # the lists of targets with points and without (the groups depend on the points' fill)
    @test any(!isnothing, b.lists) && any(!isnothing, b.elists)
    r = passes_against_host(plan, f, st, uh)
    @test r.skipped
    @test r.e_up < 1e-13  # measured 5.6e-15
    @test r.e_loc < 1e-13  # measured 5.4e-15
    @test r.e_u < 1e-15  # measured 8.3e-17
    # the evaluation at other targets (a work-item a target, `_evaluate_chebyshev_kernel!`)
    tg = uniform_points3(rng, 200)
    device_build_expansions!(plan, ds; sorted=true)
    ut = evaluate!(zeros(P3, 200), plan.dev, (locals=plan.locals, sources=ds.sources, τ=ds.τ), tg, Int32.(locate(f.tree, tg)))
    @test mrd(ut, evaluate(f, st, tg)) < 3e-11  # measured 2.5e-12
    # in batches of a few columns per offset, and with every parent pair that has work a group, a few groups a
    # GEMM; and without the groups: the same
    D = 3
    e = 0.0
    try
        FlexibleFMM._BB_LIST_ENTRIES[] = 5 * length(FlexibleFMM.far_offsets(Val(D))) * (size(b.Mt, 1) + size(b.Lt, 1))
        p2 = DevicePlan(f)
        @test all(li -> li === nothing || li.lb <= 5, p2.blocks.lists)
        @test any(li -> li !== nothing && length(li.kb) > 1, p2.blocks.lists)
        r2 = passes_against_host(p2, f, st, uh)
        e = max(r2.e_up, r2.e_loc, r2.e_u)
        FlexibleFMM._BB_GROUP_FILL[] = 1e-9
        FlexibleFMM._BB_GROUP_ENTRIES[] = 3 * size(b.Bg, 1)
        p3 = DevicePlan(f)
        @test any(!isempty, p3.blocks.groups) && p3.blocks.gcap <= 3
        r3 = passes_against_host(p3, f, st, uh)
        e = max(e, r3.e_up, r3.e_loc, r3.e_u)
    finally
        FlexibleFMM._BB_LIST_ENTRIES[] = 1 << 25
        FlexibleFMM._BB_GROUP_ENTRIES[] = 1 << 25
        FlexibleFMM._BB_GROUP_FILL[] = 0.4
    end
    p4 = DevicePlan(f; block_m2l=false)
    @test all(isempty, p4.blocks.groups)
    e = max(e, mrd(device_matvec!(similar(uh), p4, ds; sorted=true), uh))
    @test e < 1e-13  # measured 5.7e-15
end

# The black box's extended Stokeslet (`_BBStokes`, X = 3): stresslets in (the multipoles' fourth component), the
# pressure out (the locals' fourth); the self evaluation of the pressure. Stresslets alone (X = 1, non-square
# translations) and in 2D: test/extended/device_passes.jl
@testset "black box, Stokes 3D: stresslets in, the pressure out" begin
    N = 1500
    pts = mixed_points3(rng, N)
    τ = [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Rotlet(randn(rng, P3)),
          Doublet(randn(rng, P3))) for _ in 1:N]
    m = BlackBox{3}(Stokeslet3D(); p=4, stresslets=true, pressure=true)
    f = FMM(m, pts; ppl=10, bbox=BOX3)
    @test nlevels(f) >= 5 && FlexibleFMM._bb_x(m) == 3
    st = build_expansions(f, pts, τ)
    uh = evaluate_at_sources(f, st)
    plan = DevicePlan(f)
    r = passes_against_host(plan, f, st, uh)
    ph = evaluate_at_sources(f, st; output=Pressure())
    ds = (sources=st.sources[1], τ=st.τ[1])
    ep = mrd(device_matvec!(similar(ph), plan, ds; sorted=true, output=Pressure()), ph)
    @test max(r.e_up, r.e_loc, r.e_u, ep) < 6e-15  # measured 5.9e-16, 5.9e-16, 8.6e-18, 3.8e-17
end

# On the CPU backend the self evaluation runs the work items on Julia threads with the host's loops
# (`_evaluate_leaves_threads!`, the default there); the kernel by tiles (`_CPU_LEAVES[] = false`, the GPUs') gives
# the same values to rounding: the cube, the black box's pressure with stresslets, and two groups, the targets
# apart. The black box for Laplace with its gradient, the cube for the Stokeslet with stresslets, a harmonic method:
# test/extended/device_passes.jl
@testset "device self evaluation on Julia threads against the kernel" begin
    N = 1500
    pts = mixed_points3(rng, N)
    tg = mixed_points3(rng, 500)
    stokes(n) = [(randn(rng, P3), Stresslet(randn(rng, P3), normalize(randn(rng, P3))), Rotlet(randn(rng, P3)),
                  Doublet(randn(rng, P3))) for _ in 1:n]
    mc = CubeKernelIndependent{3}(Laplace3D(); p=6)
    cases = (("cube, Laplace", mc, pts, randn(rng, N), Potential(), zeros(N)),
             ("black box, Stokes pressure", BlackBox{3}(Stokeslet3D(); p=4, stresslets=true, pressure=true), pts, stokes(N),
              Pressure(), zeros(N)),
             # two groups: the sources, and targets apart with zero densities (as one type)
             ("cube, Laplace, two groups", mc, (pts, tg), (randn(rng, N), zeros(length(tg))), Potential(),
              (zeros(N), zeros(length(tg)))))
    old = FlexibleFMM._CPU_LEAVES[]
    e = 0.0
    try
        for (name, m, src, τ, output, o) in cases
            plan = DevicePlan(m, src; ppl=10, bbox=BOX3)
            ds = (sources=src, τ=τ)
            FlexibleFMM._CPU_LEAVES[] = true
            kw = o isa Tuple ? (;) : (output=output,)       # the groups' outputs: the potential
            u1 = device_matvec!(deepcopy(o), plan, ds; kw...)
            FlexibleFMM._CPU_LEAVES[] = false
            u0 = device_matvec!(deepcopy(o), plan, ds; kw...)
            e = max(e, o isa Tuple ? maximum(mrd.(u1, u0)) : mrd(u1, u0))
        end
    finally
        FlexibleFMM._CPU_LEAVES[] = old
    end
    @test e < 8e-15  # measured 7.1e-16
end
