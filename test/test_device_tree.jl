# The tree built on the device (KernelAbstractions' CPU backend, `Array`s) against the host
# builder: every structural field, the interaction lists and the leaves' point sets. Equal
# structure and equal point sets per leaf make the device tree satisfy every invariant the
# host tree does (test_tree.jl checks those).
using FlexibleFMM: device_tree, DeviceTree, nlevels
rng = Xoshiro(41)
# every field but the orders of the points within the leaves (`perm` and its per-group alias)
same_structure(a::Tree, b::Tree) = all(getfield(a, f) == getfield(b, f) for f in fieldnames(Tree) if f ∉ (:perm, :gperm, :ilists)) &&
    all(all(getfield(x, g) == getfield(y, g) for g in fieldnames(FlexibleFMM.InteractionList)) for (x, y) in zip(a.ilists, b.ilists)) &&
    all(sort(a.gperm[g]) == sort(b.gperm[g]) for g in eachindex(a.gperm))

# a circle or sphere with a tight cluster and a sparse background (ghosts, level restriction), points in one
# quadrant of the box (empty children of the root), and in 3D points on a surface, on a curve and clustered
@testset "device tree equals the host tree: $(name)" for (name, pts, ppl) in (
        ("mixed 2D", mixed_points(rng, 3000), 10), ("one quadrant 2D", [0.5 .* p for p in uniform_points(rng, 1000)], 10),
        ("mixed 3D", mixed_points3(rng, 3000), 10), ("sphere 3D", sphere_points(rng, 2000), 10),
        ("helix 3D", helix_points(rng, 2000), 10), ("clustered 3D", clustered_points3(rng, 2000), 10))
    box = (zero(eltype(pts)), 1.0)
    ref = Tree(pts; ppl=ppl, bbox=box)
    @test nlevels(ref) >= 5 && (!startswith(name, "mixed") || any(ref.ghost))
    dt = device_tree(pts; ppl=ppl, bbox=box)
    t = Tree(dt)
    @test same_structure(t, ref)
    @test all(sort(t.perm[r]) == sort(ref.perm[r]) for r in ref.points[ref.leaf])   # the points of each leaf
    @test nlevels(dt) == nlevels(ref) && FlexibleFMM.nnodes(dt) == length(ref.level)
    @test Array(dt.sources) == pts[t.perm]
    @test device_tree(pts; ppl=ppl, bbox=box).perm == dt.perm                       # deterministic
end

@testset "device tree: small cases, guards, Float32 keys" begin
    pts = uniform_points3(rng, 10)
    dt = device_tree(pts; ppl=50, bbox=(P3(0, 0, 0), 1.0))                          # the root alone
    @test nlevels(dt) == 1 && same_structure(Tree(dt), Tree(pts; ppl=50, bbox=(P3(0, 0, 0), 1.0)))
    dup = fill(P3(0.3, 0.3, 0.3), 20)
    @test_throws ArgumentError device_tree(dup; ppl=5, bbox=(P3(0, 0, 0), 1.0))    # coincident points
    @test_throws ArgumentError device_tree(P3[]; ppl=5, bbox=(P3(0, 0, 0), 1.0))
    # the keys computed in Float32 (`_point_keys!`)
    f32 = SVector{3,Float32}.(sphere_points(rng, 2000))
    box32 = (zero(SVector{3,Float32}), 1f0)
    ref32 = Tree(f32; ppl=10, bbox=box32)
    @test nlevels(ref32) >= 5 && same_structure(Tree(device_tree(f32; ppl=10, bbox=box32)), ref32)
end

@testset "the plan from points on the device equals the plan from the host tree" begin
    N = 1500
    pts = mixed_points3(rng, N)
    τ = randn(rng, N)
    box = (P3(0, 0, 0), 1.0)
    m = CubeKernelIndependent{3}(Laplace3D(); p=6)
    f = FMM(m, pts; ppl=10, bbox=box)
    plan_h = DevicePlan(f)
    plan_d = DevicePlan(m, pts; ppl=10, bbox=box, cache=f.cache)           # Arrays: the CPU backend, no host tree
    L = plan_h.nlevels
    @test L >= 5 && plan_d.nlevels == L && plan_d.lo == plan_h.lo && plan_d.nl == plan_h.nl
    @test all(length(plan_d.s2m_nodes[l]) == length(plan_h.s2m_nodes[l]) && plan_d.leaf_nodes[l] == plan_h.leaf_nodes[l] for l in 1:L)
    u_h = device_matvec!(similar(τ), plan_h, (sources=pts, τ=τ))
    u_d = device_matvec!(similar(τ), plan_d, (sources=pts, τ=τ))
    @test mrd(u_d, u_h) < 1.5e-14  # measured 1.3e-15: the leaves' points in another order only
    @test_throws ArgumentError DevicePlan(m, pts; ppl=10, bbox=(P3(0, 0, 0), 0.5))
end
