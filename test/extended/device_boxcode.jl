# Measured: 102 s first run in a fresh session after testutils.jl, 6.1 s second (12 threads), before
# the forced pairs, the host near field on the Stokeslet and the kernels in chunks; with them, 404 s
# first run on 96 threads of a Genoa node (about 3.4 times the Mac's for the same files).
# The device box code beyond the main suite's smoke set; run when device code changes: 3D (by
# parent pairs, compressed, by pairs of parents forced, every list in chunks, a Float64 plan in
# Float32), the Stokeslet's two components in 2D (the classes of 26 and 25 points), complex and
# single-precision densities, a Float64 plan in Float32; the square method (Laplace and the
# Stokeslet), dual densities, the Stokeslet in single precision and in 3D, the host's near field
# of several components. The chunked lists run the kernels (the GPUs' near field,
# `near_kernels=true`). The black box: device_boxcode_blackbox.jl. Main-suite coverage,
# test_device_boxcode.jl: the kernel-independent box code for Laplace on circles in 2D, adaptive,
# uniform and two-level, its near field by threads in one round and in several, by the kernels
# with every list in chunks and by the host, levels merged and not; `_device_real` of every
# density type; the Stokeslet on the device on the coefficients of total degree ≤ n (2D, with a
# Float32 plan) and 3D, in test_boxcode.jl.
rng = Xoshiro(151)

@testset "device box code, the square method: Laplace, adaptive; a tolerance in, that accuracy out" begin
    bc = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-9, min_level=4, method=SquareKernelIndependent)
    @test length(unique(bc.fmm.tree.level[bc.leaves])) > 1
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    u = volume_potential!(similar(u0), dbc, bc.density)
    @test length(dbc.fine) == length(dbc.coarse) == 2
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=8, near_kernels=true)
    e = max(mrd(u, u0), mrd(volume_potential!(similar(u0), dbc, g), v0), mrd(volume_potential!(similar(u0), dch, g), v0))
    @test e < 4e-14  # measured 3.6e-15
    X = box_nodes(bc)
    @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) / (bc.tol * bc.scale) < 1  # measured 0.0063
end

@testset "device box code: dual densities (the CPU backend's generic products)" begin
    bc = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-6, min_level=4)
    g = randn(rng, size(bc.density))
    h = randn(rng, size(bc.density))
    # the derivative of a linear map
    gd = tdual.(g, h)
    dd = DeviceBoxCode(bc; eltype=TDual)
    ud = volume_potential!(similar(gd), dd, gd)
    e = max(mrd(ForwardDiff.value.(ud), volume_potential(bc, g)), mrd(first.(ForwardDiff.partials.(ud)), volume_potential(bc, h)))
    @test e < 2e-14  # measured 1.8e-15
end

@testset "Stokes device box code: $name" for (name, K, f, uex, bbox, kw) in (
        ("2D, squares", Stokeslet2D(), stokes2_f, stokes2_u, UNIT_BOX, (tol=1e-9, method=SquareKernelIndependent)),
        ("3D", Stokeslet3D(), stokes3_f, stokes3_u, UNIT_CUBE, (tol=1e-2, order=4)))
    bc = BoxCode(K, f; bbox=bbox, kw...)
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    @test dbc.ncomp == bc.ncomp && dbc.nq == size(u0, 1)
    u = similar(u0)
    e = mrd(volume_potential!(u, dbc, bc.density), u0)
    @test length(dbc.fine) == length(dbc.coarse) == length(bbox[1])
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=16, near_kernels=true)
    @test all(length(c) > 1 for c in dch.fine_chunks) && all(length(c) > 1 for c in dch.coarse_chunks)
    e = max(e, mrd(volume_potential!(u, dbc, g), v0), mrd(volume_potential!(u, dch, g), v0))
    # the host's near field, of several components
    e = max(e, mrd(volume_potential!(u, DeviceBoxCode(bc; host_near=true), g), v0))
    @test e < 9e-14  # measured 8.5e-15 (2D), 2.5e-15 (3D)
    volume_potential!(u, dbc, bc.density)
    @test maximum(abs, u - nodal(uex, box_nodes(bc))) / (bc.tol * bc.scale) < 1  # measured 0.22 (2D), 0.094 (3D)
end

@testset "Stokes device box code: single precision" begin
    f32(x, y) = Float32.(stokes2_f(Float64(x), Float64(y)))
    b32 = BoxCode(Stokeslet2D(Float32), f32; bbox=(SVector(0f0, 0f0), 1f0), tol=1e-4)
    d32 = DeviceBoxCode(b32)
    u32 = volume_potential!(similar(b32.density), d32, b32.density)
    @test eltype(u32) == Float32
    @test mrd(u32, volume_potential(b32)) < 8e-6  # measured 7.8e-7
    # a Float64 plan in single precision on the device
    b64 = BoxCode(Stokeslet2D(), stokes2_f; bbox=UNIT_BOX, tol=1e-6)
    d6 = DeviceBoxCode(b64; eltype=Float32)
    u6 = volume_potential!(Matrix{Float32}(undef, size(b64.density)), d6, Float32.(b64.density))
    @test eltype(u6) == Float32 && mrd(u6, volume_potential(b64)) < 1e-5  # measured 9.5e-7
end

@testset "3D device box code against the host's" begin
    bc = BoxCode(Laplace3D(), box3_f; bbox=UNIT_CUBE, tol=1e-2, order=4)
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    u = similar(u0)
    e = mrd(volume_potential!(u, dbc, bc.density), u0)
    # by parent pairs (`BlockM2L` from the host tree); the pairs with the children of refined colleagues, and the
    # same pairs reversed: faces, edges and corners
    @test dbc.blocks !== nothing && length(dbc.fine) == length(dbc.coarse) == 3
    # a leaf has several refined colleagues of a class, and a refined colleague several leaves of a class: their
    # products are added together
    @test any(maximum(diff(Array(f))) > 1 for f in dbc.fine_first) && any(maximum(diff(Array(f))) > 1 for f in dbc.coarse_first)
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    e = max(e, mrd(volume_potential!(u, dbc, g), v0))
    # every list in several chunks; a chunk of pairs holds whole leaves
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=16, near_kernels=true)
    @test all(length(c) > 2 for c in dch.fine_chunks) && all(c[4] <= 27 for ch in dch.fine_chunks for c in ch)
    @test all(sum(c[2] for c in ch) == length(t) for (ch, t) in zip(dch.fine_chunks, dch.fine_tgt))
    @test all(length(c) > 2 for c in dch.coarse_chunks) && all(c[4] <= 27 for ch in dch.coarse_chunks for c in ch)
    @test all(sum(c[2] for c in ch) == size(t, 2) for (ch, t) in zip(dch.coarse_chunks, dch.coarse_tgt))
    e = max(e, mrd(volume_potential!(u, dch, g), v0))
    @test e < 1.5e-14  # measured 1.4e-15
    # the particle FMM's compressed translations in place of the parent pairs (their cutoff at 2e-8 or below; at
    # order 4 the compression keeps about the full rank)
    dco = DeviceBoxCode(bc; compress=true)
    @test dco.blocks === nothing && dco.plan.blocks isa FlexibleFMM.BBCompressedM2L
    @test mrd(volume_potential!(u, dco, g), v0) < 1.5e-14  # measured 1.4e-15
    # those by pairs of parents (forced) against the sibling groups and lists: the same operators
    pm = FlexibleFMM._BB_PAIR_MIN[]
    dcp = try
        FlexibleFMM._BB_PAIR_MIN[] = 0
        DeviceBoxCode(bc; compress=true)
    finally
        FlexibleFMM._BB_PAIR_MIN[] = pm
    end
    dcg = DeviceBoxCode(bc; compress=true, pairs=false)
    @test any(!isnothing, dcp.plan.blocks.pairs) && all(isnothing, dcg.plan.blocks.pairs)
    @test mrd(volume_potential!(u, dcp, g), volume_potential!(similar(u), dcg, g)) < 6e-15  # measured 6.0e-16
    # against the exact solution
    X = box_nodes(bc)
    volume_potential!(u, dbc, bc.density)
    @test maximum(abs(u[k] - box3_u(X[k]...)) for k in eachindex(u)) / (bc.tol * bc.scale) < 1  # measured 0.034
    # a Float64 plan in single precision on the device
    d6 = DeviceBoxCode(bc; eltype=Float32)
    u6 = volume_potential!(Matrix{Float32}(undef, size(bc.density)), d6, Float32.(bc.density))
    @test eltype(u6) == Float32 && mrd(u6, volume_potential(bc)) < 3e-6  # measured 2.8e-7
    # after a non-finite density the next application is the clean one, bitwise
    clean = volume_potential!(similar(bc.density), dbc, bc.density)
    bad = copy(bc.density)
    bad[3, 7] = NaN
    @test any(!isfinite, volume_potential!(u, dbc, bad))
    @test volume_potential!(u, dbc, bc.density) == clean
end

@testset "Stokes device box code against the host's: 2D, circles" begin
    bc = BoxCode(Stokeslet2D(), stokes2_f; bbox=UNIT_BOX, tol=1e-6)
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    @test dbc.ncomp == bc.ncomp == 2 && dbc.nq == size(u0, 1)
    u = similar(u0)
    e = mrd(volume_potential!(u, dbc, bc.density), u0)
    @test length(dbc.fine) == length(dbc.coarse) == 2
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    e = max(e, mrd(volume_potential!(u, dbc, g), v0))
    # every list in several chunks: a full one and the padded remainder
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=16, near_kernels=true)
    @test all(length(c) > 1 for c in dch.fine_chunks) && all(length(c) > 1 for c in dch.coarse_chunks)
    e = max(e, mrd(volume_potential!(u, dch, g), v0))
    e = max(e, mrd(volume_potential!(u, DeviceBoxCode(bc; host_near=true), g), v0))
    volume_potential!(u, dbc, bc.density)
    @test maximum(abs, u - nodal(stokes2_u, box_nodes(bc))) / (bc.tol * bc.scale) < 1  # measured 0.053
    # the classes of the axis reflections (26 points: 12) and of the y reflection (25: 22), with the signed
    # component maps
    for n in (26, 25)
        bn = BoxCode(KernelIndependent(Stokeslet2D(); nequiv=n), stokes2_f; bbox=UNIT_BOX, order=8, tol=1e-5)
        dn = DeviceBoxCode(bn)
        @test !isempty(dn.coarse) && length(dn.plan.M2Lc[3]) == (n == 26 ? 12 : 22)
        gn = randn(rng, size(bn.density))
        e = max(e, mrd(volume_potential!(similar(gn), dn, gn), volume_potential(bn, gn)))
    end
    @test e < 5e-14  # measured 4.6e-15
end

@testset "device box code: complex and single-precision densities, a Float64 plan in Float32" begin
    bc = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-6, min_level=4)
    g = randn(rng, size(bc.density))
    h = randn(rng, size(bc.density))
    ug, uh = volume_potential(bc, g), volume_potential(bc, h)
    # complex densities: the operators promoted
    dc = DeviceBoxCode(bc; eltype=ComplexF64)
    uc = volume_potential!(Matrix{ComplexF64}(undef, size(g)), dc, complex.(g, h))
    @test mrd(uc, complex.(ug, uh)) < 1.2e-14  # measured 1.2e-15
    @test_throws ArgumentError volume_potential!(similar(g), dc, g)
    # single precision: the host's to its rounding, and the exact solution within the tolerance
    f32(x, y) = Float32(box_f(Float64(x), Float64(y)))
    b32 = BoxCode(Laplace2D(Float32), f32; bbox=(SVector(0f0, 0f0), 1f0), tol=1e-4, min_level=4)
    d32 = DeviceBoxCode(b32)
    u32 = volume_potential!(similar(b32.density), d32, b32.density)
    @test eltype(u32) == Float32
    @test mrd(u32, volume_potential(b32)) < 2e-5  # measured 1.6e-6
    X = box_nodes(b32)
    @test maximum(abs(u32[k] - box_u(Float64.(X[k])...)) for k in eachindex(u32)) / b32.scale < 1e-4  # measured 1.0e-5
    # a Float64 plan in single precision on the device (Metal has no Float64): its operators and tables in Float32,
    # the host's potential to their rounding, and a tolerance below what a Float32 plan takes (5.96e-5)
    d6 = DeviceBoxCode(bc; eltype=Float32)
    u6 = volume_potential!(Matrix{Float32}(undef, size(bc.density)), d6, Float32.(bc.density))
    @test eltype(u6) == Float32 && mrd(u6, volume_potential(bc)) < 1.5e-5  # measured 1.2e-6
    X6 = box_nodes(bc)
    @test maximum(abs(u6[k] - box_u(X6[k]...)) for k in eachindex(u6)) / bc.scale < 4e-6  # measured 3.9e-7
end
