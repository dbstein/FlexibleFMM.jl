# Measured: 109 s first run in a fresh session after testutils.jl, 4.9 s second (12 threads).
# The black box in the device box code beyond the main suite's smoke set; run when device code
# changes: Laplace in 3D, with a degree (the coefficients, the host's near field on them), the
# Stokeslet in 3D; every list in chunks by the GPUs' kernels; the host's near field; a Float64 plan
# in Float32; the translations by pairs of parents in one batch and in several, and by the sibling
# groups and lists. Main-suite coverage, test_boxcode.jl ("2D Stokes: a polynomial density ..."):
# the black box on the Stokeslet's 2D box code on the device, by pairs (forced, in one batch and in
# several) and by groups, every list in chunks. None for the black box's plan in Float32 (its device
# kernels are generic in the element type; the device box code in Float32 runs on the cube method in
# test_boxcode.jl) or for a kernel of one component (generic in the components).
rng = Xoshiro(152)

@testset "black box device box code against the host's: $name" for (name, K, f, bbox, p, kw) in (
        ("Laplace 3D", Laplace3D(), box3_f, UNIT_CUBE, 5, (tol=1e-3,)),
        ("Laplace 3D, a degree", Laplace3D(), box3_f, UNIT_CUBE, 5, (tol=1e-3, order=6, degree=7)),
        ("Stokes 3D", Stokeslet3D(), stokes3_f, UNIT_CUBE, 4, (tol=1e-2,)))
    # the plan's compressed translations and tensor passes, the box code's leaf steps (no pseudo-inverse)
    bc = BoxCode(BlackBox(K; p=p), f; bbox=bbox, kw...)
    u0 = volume_potential(bc)
    dbc = DeviceBoxCode(bc)
    @test dbc.blocks === nothing && !dbc.plan.pinv
    u = similar(u0)
    e = mrd(volume_potential!(u, dbc, bc.density), u0)
    g = randn(rng, size(bc.density))
    v0 = volume_potential(bc, g)
    e = max(e, mrd(volume_potential!(u, dbc, g), v0))
    dch = DeviceBoxCode(bc; chunk=64, near_chunk=16, near_kernels=true)
    e = max(e, mrd(volume_potential!(u, dch, g), v0))
    # the host's near field (with a degree, on the coefficients)
    e = max(e, mrd(volume_potential!(u, DeviceBoxCode(bc; host_near=true), g), v0))
    # a Float64 plan in single precision on the device
    d32 = DeviceBoxCode(bc; eltype=Float32)
    u32 = volume_potential!(Matrix{Float32}(undef, size(u0)), d32, Float32.(bc.density))
    @test eltype(u32) == Float32
    e32 = mrd(u32, u0)
    # the translations by pairs of parents where the slots have `_BB_PAIR_MIN` pairs on average (forced here both
    # ways), in one batch and in several, and by the sibling groups and lists
    pm = FlexibleFMM._BB_PAIR_MIN[]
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
            e = max(e, mrd(volume_potential!(u, dp, g), v0))
            dp32 = DeviceBoxCode(bc; eltype=Float32)
            e32 = max(e32, mrd(volume_potential!(u32, dp32, Float32.(bc.density)), u0))
        end
    finally
        FlexibleFMM._BB_PAIR_MIN[] = pm
        FlexibleFMM._BB_PAIR_LB[] = 0
    end
    dg = DeviceBoxCode(bc; pairs=false)
    @test all(isnothing, dg.plan.blocks.pairs)
    e = max(e, mrd(volume_potential!(u, dg, g), v0))
    @test e < 3e-14  # measured 1.7e-15, 1.8e-15, 1.6e-15 (in order)
    @test e32 < 1e-5  # measured 7.9e-7, 6.1e-7, 7.0e-7
end
