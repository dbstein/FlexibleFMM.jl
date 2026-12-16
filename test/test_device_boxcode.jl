# The box code on a device, on KernelAbstractions' CPU backend (POCL; bench/gpu/metal_boxcode.jl
# runs it on Metal), the main suite's smoke set: Laplace in 2D against the host box code to
# rounding on adaptive, uniform and two-level trees, with every list cut into several chunks, and
# against the exact solution; after a non-finite density; the errors; the classes of the colleague
# slots in two and three dimensions. The problems with exact solutions (box_f, box_u, ...) are in
# box_problems.jl. In test/extended/device_boxcode.jl, to run when device code changes: 3D, the
# Stokeslet's two components, complex and single-precision densities, a Float64 plan in single
# precision, the square method, dual densities, the black box refused.
using FlexibleFMM: near_tables, expand_table, nlevels
rng = Xoshiro(51)
box_poly(x, y) = 1 + x * y - 0.5 * y            # resolved by any tree of order 4

@testset "device box code against the host's: $name" for (name, f, kw, adaptive) in (
        ("adaptive, circles", box_f, (tol=1e-6, min_level=4), true),
        ("uniform", box_poly, (tol=1e-3, min_level=5, max_level=5), false),
        ("two levels", box_poly, (tol=1e-3, min_level=2, max_level=2), false))
    bc = BoxCode(Laplace2D(), f; bbox=UNIT_BOX, kw...)
    @test (length(unique(bc.fmm.tree.level[bc.leaves])) > 1) == adaptive
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    u = similar(u0)
    @test volume_potential!(u, dbc, bc.density) === u
    e = mrd(u, u0)
    # against the exact solution: a tolerance in, that accuracy out
    X = box_nodes(bc)
    adaptive && @test maximum(abs(u[k] - box_u(X[k]...)) for k in eachindex(u)) / (bc.tol * bc.scale) < 1  # measured 0.16
    # the pairs with the children of refined colleagues: 2 classes of slots on an adaptive tree; and the same
    # pairs reversed, a leaf's density to the children of its refined colleague, by the same classes
    @test length(dbc.fine) == length(dbc.coarse) == (adaptive ? 2 : 0)
    # another density on the same plan, after the first
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    e = max(e, mrd(volume_potential!(u, dbc, g), v0))
    # every list in several chunks: the plan's translations and both near lists
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=8)
    @test length(bc.leaves) < 8 || dch.nleaves > 2 * dch.near_chunk
    adaptive && @test maximum(size(s, 2) for s in dch.fine_src) > 2 * dch.near_chunk
    adaptive && @test maximum(length, dch.coarse_chunks) > 2
    @test all(sum(c[2] for c in ch) == size(t, 2) for (ch, t) in zip(dch.coarse_chunks, dch.coarse_tgt))
    adaptive && @test maximum(length, dch.plan.chunks) > maximum(length, dbc.plan.chunks)
    e = max(e, mrd(volume_potential!(u, dch, g), v0))
    # the translations of all levels as one list (the default, by the scaling law), and per level
    @test dbc.plan.merged == dch.plan.merged == (nlevels(bc.fmm.tree) >= 3)
    dpl = DeviceBoxCode(bc; merge_levels=false)
    @test !dpl.plan.merged
    e = max(e, mrd(volume_potential!(u, dpl, g), v0))
    @test e < 4e-14  # measured 3.3e-15, 1.3e-15, 3.3e-16 (in order)
end

@testset "device box code: robustness and errors" begin
    bc = BoxCode(Laplace2D(), box_f; bbox=UNIT_BOX, tol=1e-6, min_level=4)
    # the device's real type of a density type and a kernel's (complex, single-precision and dual densities:
    # test/extended/device_boxcode.jl)
    @test FlexibleFMM._device_real(Float32, Float64) == Float32 && FlexibleFMM._device_real(ComplexF32, Float64) == Float32 &&
          FlexibleFMM._device_real(ComplexF64, Float64) == Float64 && FlexibleFMM._device_real(TDual, Float64) == Float64 &&
          FlexibleFMM._device_real(Float64, Float32) == Float32
    # after a non-finite density the next application is the clean one, bitwise
    dbc = DeviceBoxCode(bc)
    clean = volume_potential!(similar(bc.density), dbc, bc.density)
    bad = copy(bc.density)
    bad[3, 7] = NaN
    bad[1, end] = Inf
    u = volume_potential!(similar(bc.density), dbc, bad)
    @test any(!isfinite, u)
    @test volume_potential!(u, dbc, bc.density) == clean
    @test occursin("DeviceBoxCode", sprint(show, dbc))
    @test_throws DimensionMismatch volume_potential!(u, dbc, bc.density[:, 1:end-1])
    @test_throws DimensionMismatch volume_potential!(u[1:end-1, :], dbc, bc.density)
    @test_throws ArgumentError DeviceBoxCode(bc; near_chunk=0)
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
