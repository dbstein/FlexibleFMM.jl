# The box code on a device, on KernelAbstractions' CPU backend (as the device tests of
# this suite; bench/gpu/metal_boxcode.jl runs it on Metal): against the host box code
# to rounding on adaptive and uniform trees, its near field by threads (the CPU's, in
# one round and in several) and by the kernels (the GPUs'), with every list cut into several chunks,
# against an exact solution, for complex, dual and single-precision densities, after
# a non-finite density, and the errors; in two and in three dimensions; with the
# kernel-independent methods and the black box.
rng = MersenneTwister(51)
box_poly(x, y) = 1 + x * y - 0.5 * y            # resolved by any tree of order 4

@testset "device box code against the host's: $name" for (name, f, kw, adaptive) in (
        ("adaptive, circles", box_f, (tol=1e-6, min_level=4), true),
        ("adaptive, squares", box_f, (tol=1e-9, min_level=4, method=SquareKernelIndependent), true),
        ("uniform", box_poly, (tol=1e-3, min_level=5, max_level=5), false),
        ("two levels", box_poly, (tol=1e-3, min_level=2, max_level=2), false))
    bc = BoxCode(Laplace2D(), f; bbox=UNIT_BOX, kw...)
    @test (length(unique(bc.fmm.tree.level[bc.leaves])) > 1) == adaptive
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    u = similar(u0)
    @test volume_potential!(u, dbc, bc.density) === u
    @test mrd(u, u0) < 1e-13
    # the pairs with the children of refined colleagues: 2 classes of slots on an adaptive tree; and the same
    # pairs reversed, a leaf's density to the children of its refined colleague, by the same classes
    @test length(dbc.fine) == length(dbc.coarse) == (adaptive ? 2 : 0)
    # another density on the same plan, after the first
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    @test mrd(volume_potential!(u, dbc, g), v0) < 1e-13
    # the near field by threads (`NearByThreads`), none of the kernels' buffers; in several rounds, on two buffers
    @test dbc.threads !== nothing && isempty(dbc.X) && isempty(dbc.Xc)
    @test length(dbc.threads.tasks) == length(dbc.threads.Y) == 1
    FlexibleFMM._NEAR_ROUND_VALUES[] = (dbc.nq + dbc.ncomp) * cld(size(dbc.threads.Y[1], 2), 3)   # about 3 rounds
    drs = try
        DeviceBoxCode(bc)
    finally
        FlexibleFMM._NEAR_ROUND_VALUES[] = 0
    end
    @test length(drs.threads.tasks) >= 2 && length(drs.threads.Y) == 2
    @test mrd(volume_potential!(u, drs, g), v0) < 1e-13
    # the kernels (the GPUs' near field), every list in several chunks: the plan's translations and both near lists
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=8, near_kernels=true)
    @test dch.threads === nothing
    @test length(bc.leaves) < 8 || dch.nleaves > 2 * dch.near_chunk
    adaptive && @test maximum(size(s, 2) for s in dch.fine_src) > 2 * dch.near_chunk
    adaptive && @test maximum(length, dch.coarse_chunks) > 2
    @test all(sum(c[2] for c in ch) == size(t, 2) for (ch, t) in zip(dch.coarse_chunks, dch.coarse_tgt))
    adaptive && @test maximum(length, dch.plan.chunks) > maximum(length, dbc.plan.chunks)
    @test mrd(volume_potential!(u, dch, g), v0) < 1e-13
    # the translations of all levels as one list (the default, by the scaling law), and per level
    @test dbc.plan.merged == dch.plan.merged == (FlexibleFMM.nlevels(bc.fmm.tree) >= 3)
    dpl = DeviceBoxCode(bc; merge_levels=false)
    @test !dpl.plan.merged
    @test mrd(volume_potential!(u, dpl, g), v0) < 1e-13
    # the host's near field on the device's densities (`host_near`): none of the device's near tables or lists
    dhn = DeviceBoxCode(bc; host_near=true)
    @test dhn.host !== nothing && dbc.host === nothing
    @test size(dhn.same, 3) == 0 && isempty(dhn.fine) && isempty(dhn.coarse) && isempty(dhn.X)
    @test mrd(volume_potential!(u, dhn, g), v0) < 1e-13
end

@testset "device box code: a tolerance in, that accuracy out" begin
    for (M, tol) in ((KernelIndependent, 1e-6), (SquareKernelIndependent, 1e-9))
        bc = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=tol, method=M, min_level=6)
        dbc = DeviceBoxCode(bc)
        u = volume_potential!(similar(bc.density), dbc, bc.density)
        X = box_nodes(bc)
        @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) < tol * bc.scale
    end
end

@testset "device box code: other element types" begin
    bc = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-6, min_level=4)
    g = randn(rng, size(bc.density))
    h = randn(rng, size(bc.density))
    ug, uh = volume_potential(bc, g), volume_potential(bc, h)
    # complex densities: the operators promoted
    dc = DeviceBoxCode(bc; eltype=ComplexF64)
    uc = volume_potential!(Matrix{ComplexF64}(undef, size(g)), dc, complex.(g, h))
    @test mrd(uc, complex.(ug, uh)) < 1e-13
    @test_throws ArgumentError volume_potential!(similar(g), dc, g)
    # dual numbers (the CPU backend's generic products): the derivative of a linear map
    gd = ForwardDiff.Dual{Nothing}.(g, h)
    dd = DeviceBoxCode(bc; eltype=eltype(gd))
    ud = volume_potential!(similar(gd), dd, gd)
    @test mrd(ForwardDiff.value.(ud), ug) < 1e-13
    @test mrd(first.(ForwardDiff.partials.(ud)), uh) < 1e-13
    # single precision
    f32(x, y) = Float32(box_f(Float64(x), Float64(y)))
    b32 = BoxCode(Laplace2D(Float32), f32; bbox=(SVector(0f0, 0f0), 1f0), tol=1e-4, min_level=6)
    d32 = DeviceBoxCode(b32)
    u32 = volume_potential!(similar(b32.density), d32, b32.density)
    @test eltype(u32) == Float32
    @test mrd(u32, volume_potential(b32)) < 1e-4
    X = box_nodes(b32)
    @test maximum(abs(u32[k] - box_u(Float64.(X[k])...)) for k in eachindex(u32)) < 1e-4 * b32.scale
    # a Float64 plan in single precision on the device (Metal has no Float64): its
    # operators and tables in Float32, the host's potential to their rounding, and a
    # tolerance below what a Float32 plan takes (5.96e-5)
    d6 = DeviceBoxCode(bc; eltype=Float32)
    u6 = volume_potential!(Matrix{Float32}(undef, size(bc.density)), d6, Float32.(bc.density))
    @test eltype(u6) == Float32 && mrd(u6, volume_potential(bc)) < 1e-5
    X6 = box_nodes(bc)
    @test maximum(abs(u6[k] - box_u(X6[k]...)) for k in eachindex(u6)) < 1e-5 * bc.scale
    @test FlexibleFMM._device_real(Float32, Float64) == Float32
    @test FlexibleFMM._device_real(ComplexF32, Float64) == Float32
    @test FlexibleFMM._device_real(ComplexF64, Float64) == Float64
    @test FlexibleFMM._device_real(eltype(gd), Float64) == Float64
    @test FlexibleFMM._device_real(Float64, Float32) == Float32
end

@testset "device box code: robustness and errors" begin
    bc = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-6, min_level=4)
    dbc = DeviceBoxCode(bc)
    clean = volume_potential!(similar(bc.density), dbc, bc.density)
    # after a non-finite density the next application is the clean one, bitwise
    bad = copy(bc.density)
    bad[3, 7] = NaN
    bad[1, end] = Inf
    u = volume_potential!(similar(bc.density), dbc, bad)
    @test any(!isfinite, u)
    @test volume_potential!(u, dbc, bc.density) == clean
    @test occursin("DeviceBoxCode", sprint(show, dbc))
    @test_throws DimensionMismatch volume_potential!(u, dbc, bc.density[:, 1:end-1])
    @test_throws DimensionMismatch volume_potential!(u[1:end-1, :], dbc, bc.density)
    # a method the device box code is not written for
    sh = BoxCode(SphericalHarmonics(Laplace3D(); p=4), box3_f; bbox=UNIT_CUBE, order=4, tol=1e-2, max_level=3)
    @test_throws ArgumentError DeviceBoxCode(sh)
    @test_throws ArgumentError DeviceBoxCode(bc; near_chunk=0)
    @test_throws ArgumentError DeviceBoxCode(bc; cut=-1)
    # the host's near field in the element type of its tables only
    @test_throws ArgumentError DeviceBoxCode(bc; eltype=Float32, host_near=true)
end

@testset "the classes of the colleague slots, D = $D" for D in (2, 3)
    K = D == 2 ? Laplace2D() : Laplace3D()
    q = 3
    nt = near_tables(K, Val(D), q)
    ncol = 3^D
    sc = FlexibleFMM._slot_classes(K, Val(D))
    # an edge and a corner; a face, an edge and a corner
    @test length(sc.rep) == D && sc.class[(ncol+1)÷2] == 0 && count(iszero, sc.class) == 1
    @test [count(==(cl), sc.class) for cl in 1:D] == (D == 2 ? [4, 4] : [8, 12, 6])
    @test all(sort(sc.child[:, k]) == 1:2^D for k in 1:ncol)
    # the table of a slot's child from the table of its class's slot
    e = 0.0
    for k in 1:ncol, j in 1:2^D
        sc.class[k] == 0 && continue
        π = nt.nodes[:, sc.perm[k]]
        Tk = expand_table(nt, ncol + (sc.child[j, k] - 1) * ncol + k)
        e = max(e, maximum(abs, Tk[π, π] - expand_table(nt, ncol + (j - 1) * ncol + sc.rep[sc.class[k]])))
    end
    @test e < 1e-15
    # without the symmetries every slot is its own class
    sn = FlexibleFMM._slot_classes((s, t) -> 0.0, Val(D))
    @test length(sn.rep) == ncol - 1 && all(==(sn.perm[1]), sn.perm) && all(sn.child[:, k] == 1:2^D for k in 1:ncol)
    @test nt.nodes[:, sn.perm[1]] == 1:q^D
end

@testset "3D device box code against the host's" begin
    K = Laplace3D()
    bc = BoxCode(K, box3_f; bbox=UNIT_CUBE, tol=1e-3)
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    u = similar(u0)
    @test mrd(volume_potential!(u, dbc, bc.density), u0) < 1e-13
    # the pairs with the children of refined colleagues, and the same pairs reversed: faces, edges and corners
    @test length(dbc.fine) == length(dbc.coarse) == 3
    # a leaf has several refined colleagues of a class, and a refined colleague several leaves of a class: their
    # products are added together
    @test any(maximum(diff(Array(f))) > 1 for f in dbc.fine_first)
    @test any(maximum(diff(Array(f))) > 1 for f in dbc.coarse_first)
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    @test mrd(volume_potential!(u, dbc, g), v0) < 1e-13
    # every list in several chunks; a chunk of pairs holds whole leaves
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=16, near_kernels=true)
    @test all(length(c) > 2 for c in dch.fine_chunks)
    @test all(c[4] <= 27 for ch in dch.fine_chunks for c in ch)
    @test all(sum(c[2] for c in ch) == length(t) for (ch, t) in zip(dch.fine_chunks, dch.fine_tgt))
    @test all(length(c) > 2 for c in dch.coarse_chunks)
    @test all(c[4] <= 27 for ch in dch.coarse_chunks for c in ch)
    @test all(sum(c[2] for c in ch) == size(t, 2) for (ch, t) in zip(dch.coarse_chunks, dch.coarse_tgt))
    @test mrd(volume_potential!(u, dch, g), v0) < 1e-13
    # the particle FMM's compressed translations in place of the parent pairs (their cutoff at 2e-8 or below)
    dco = DeviceBoxCode(bc; compress=true)
    @test dco.blocks === nothing && dbc.blocks !== nothing
    @test mrd(volume_potential!(u, dco, g), v0) < 1e-6
    # those by pairs of parents (forced) against the sibling groups and lists: the same operators
    FlexibleFMM._BB_PAIR_MIN[] = 0
    try
        dcp = DeviceBoxCode(bc; compress=true)
        dcg = DeviceBoxCode(bc; compress=true, pairs=false)
        @test any(!isnothing, dcp.plan.blocks.pairs) && all(isnothing, dcg.plan.blocks.pairs)
        @test mrd(volume_potential!(u, dcp, g), volume_potential!(similar(u), dcg, g)) < 1e-13
    finally
        FlexibleFMM._BB_PAIR_MIN[] = 16
    end
    X = box_nodes(bc)
    volume_potential!(u, dbc, bc.density)
    @test maximum(abs(u[k] - box3_u(X[k]...)) for k in eachindex(u)) < 1e-3 * bc.scale
    # single precision
    f32(x, y, z) = Float32(box3_f(Float64(x), Float64(y), Float64(z)))
    b32 = BoxCode(Laplace3D(Float32), f32; bbox=(SVector(0f0, 0f0, 0f0), 1f0), tol=1e-3)
    d32 = DeviceBoxCode(b32)
    u32 = volume_potential!(similar(b32.density), d32, b32.density)
    @test eltype(u32) == Float32
    @test mrd(u32, volume_potential(b32)) < 1e-4
    # a Float64 plan in single precision on the device
    d6 = DeviceBoxCode(bc; eltype=Float32)
    u6 = volume_potential!(Matrix{Float32}(undef, size(bc.density)), d6, Float32.(bc.density))
    @test eltype(u6) == Float32 && mrd(u6, volume_potential(bc)) < 1e-5
    # after a non-finite density the next application is the clean one, bitwise
    clean = volume_potential!(similar(bc.density), dbc, bc.density)
    bad = copy(bc.density)
    bad[3, 7] = NaN
    @test any(!isfinite, volume_potential!(u, dbc, bad))
    @test volume_potential!(u, dbc, bc.density) == clean
end

@testset "Stokes device box code against the host's: $name" for (name, K, f, uex, bbox, kw) in (
        ("2D, circles", Stokeslet2D(), stokes2_f, stokes2_u, UNIT_BOX, (tol=1e-6,)),
        ("2D, squares", Stokeslet2D(), stokes2_f, stokes2_u, UNIT_BOX, (tol=1e-9, method=SquareKernelIndependent)),
        ("3D", Stokeslet3D(), stokes3_f, stokes3_u, UNIT_CUBE, (tol=1e-2,)))
    bc = BoxCode(K, f; bbox=bbox, kw...)
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    @test dbc.ncomp == bc.ncomp && dbc.nq == size(u0, 1)
    u = similar(u0)
    @test mrd(volume_potential!(u, dbc, bc.density), u0) < 1e-13
    @test length(dbc.fine) == length(dbc.coarse) == length(bbox[1])
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    @test mrd(volume_potential!(u, dbc, g), v0) < 1e-13
    # every list in several chunks: a full one and the padded remainder (the 3D tree is too coarse for more)
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=16, near_kernels=true)
    @test all(length(c) > 1 for c in dch.fine_chunks) && all(length(c) > 1 for c in dch.coarse_chunks)
    @test mrd(volume_potential!(u, dch, g), v0) < 1e-13
    @test mrd(volume_potential!(u, DeviceBoxCode(bc; host_near=true), g), v0) < 1e-13
    volume_potential!(u, dbc, bc.density)
    @test maximum(abs, u - nodal(uex, box_nodes(bc))) < bc.tol * bc.scale
end

@testset "black box device box code against the host's: $name" for (name, K, f, bbox, p, kw) in (
        ("Laplace 2D", Laplace2D(), box_f, UNIT_BOX, 8, (tol=1e-6, min_level=4)),
        ("Laplace 3D", Laplace3D(), box3_f, UNIT_CUBE, 5, (tol=1e-3,)),
        ("Laplace 3D, a degree", Laplace3D(), box3_f, UNIT_CUBE, 5, (tol=1e-3, order=6, degree=7)),
        ("Stokes 3D", Stokeslet3D(), stokes3_f, UNIT_CUBE, 4, (tol=1e-2,)))
    # the plan's compressed translations and tensor passes, the box code's leaf steps (no pseudo-inverse)
    bc = BoxCode(BlackBox(K; p=p), f; bbox=bbox, kw...)
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    @test dbc.blocks === nothing && !dbc.plan.pinv
    u = similar(u0)
    @test mrd(volume_potential!(u, dbc, bc.density), u0) < 1e-12
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    @test mrd(volume_potential!(u, dbc, g), v0) < 1e-12
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=16, near_kernels=true)
    @test mrd(volume_potential!(u, dch, g), v0) < 1e-12
    # the host's near field (with a degree, on the coefficients)
    @test mrd(volume_potential!(u, DeviceBoxCode(bc; host_near=true), g), v0) < 1e-12
    # a Float64 plan in single precision on the device
    d32 = DeviceBoxCode(bc; eltype=Float32)
    u32 = volume_potential!(Matrix{Float32}(undef, size(u0)), d32, Float32.(bc.density))
    @test eltype(u32) == Float32 && mrd(u32, u0) < 1e-5
    # the translations by pairs of parents where the slots have `_BB_PAIR_MIN` pairs on average (forced here both
    # ways), in one batch and in several, and by the sibling groups and lists
    try
        FlexibleFMM._BB_PAIR_MIN[] = 1 << 40
        @test all(isnothing, DeviceBoxCode(bc).plan.blocks.pairs)
        FlexibleFMM._BB_PAIR_MIN[] = 0
        for lb in (0, 4)
            FlexibleFMM._BB_PAIR_LB[] = lb
            dp = DeviceBoxCode(bc)
            b = dp.plan.blocks
            @test any(!isnothing, b.pairs) && all(isempty, b.groups) && all(isnothing, b.lists)
            lb == 4 && @test any(pr -> pr !== nothing && length(pr.kb) > 1, b.pairs)
            @test mrd(volume_potential!(u, dp, g), v0) < 1e-12
            dp32 = DeviceBoxCode(bc; eltype=Float32)
            @test mrd(volume_potential!(u32, dp32, Float32.(bc.density)), u0) < 1e-5
        end
    finally
        FlexibleFMM._BB_PAIR_MIN[] = 16
        FlexibleFMM._BB_PAIR_LB[] = 0
    end
    dg = DeviceBoxCode(bc; pairs=false)
    @test all(isnothing, dg.plan.blocks.pairs)
    @test mrd(volume_potential!(u, dg, g), v0) < 1e-12
end

@testset "Stokes device box code: circles of $n points" for n in (26, 25)
    # the classes of the axis reflections (12) and of the y reflection (22), with the signed component maps
    bc = BoxCode(KernelIndependent(Stokeslet2D(); nequiv=n), stokes2_f; bbox=UNIT_BOX, order=8, tol=1e-5)
    dbc = DeviceBoxCode(bc)
    @test !isempty(dbc.coarse)
    @test length(dbc.plan.M2Lc[3]) == (n == 26 ? 12 : 22)
    g = randn(rng, size(bc.density))
    @test mrd(volume_potential!(similar(g), dbc, g), volume_potential(bc, g)) < 1e-13
end

@testset "Stokes device box code: single precision" begin
    f32(x, y) = Float32.(stokes2_f(Float64(x), Float64(y)))
    b32 = BoxCode(Stokeslet2D(Float32), f32; bbox=(SVector(0f0, 0f0), 1f0), tol=1e-4)
    d32 = DeviceBoxCode(b32)
    u32 = volume_potential!(similar(b32.density), d32, b32.density)
    @test eltype(u32) == Float32
    @test mrd(u32, volume_potential(b32)) < 1e-4
    # a Float64 plan in single precision on the device
    b64 = BoxCode(Stokeslet2D(), stokes2_f; bbox=UNIT_BOX, tol=1e-6)
    d6 = DeviceBoxCode(b64; eltype=Float32)
    u6 = volume_potential!(Matrix{Float32}(undef, size(b64.density)), d6, Float32.(b64.density))
    @test eltype(u6) == Float32 && mrd(u6, volume_potential(b64)) < 1e-5
end
