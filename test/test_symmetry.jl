# Symmetry classes of the far offsets: the hyperoctahedral group, the orbit counts,
# and the exact reproduction of every dense translation operator of the cube
# method from its class representative by a signed permutation, for scalar and
# Stokes kernels in 2D and 3D (with the augmentations); and the same for the
# circle method under the elements that permute its points.
using FlexibleFMM: hyperoctahedral_group, SignedPermutation, canonical_offset, symmetry_classes,
    class_operators, check_symmetry_classes, permute, permute_t, far_offsets, cube_boundary_points,
    _multipole_to_check_matrix, circle_symmetry_classes, level_operators, ncomp, has_flux_source, pins_pressure

rng = MersenneTwister(18)

@testset "hyperoctahedral group and orbits" begin
    @test length(hyperoctahedral_group(Val(2))) == 8
    @test length(hyperoctahedral_group(Val(3))) == 48
    G = hyperoctahedral_group(Val(3))
    @test allunique([(R.perm, R.sign) for R in G])
    # 48 distinct images of a point with distinct nonzero coordinates: the 48 elements are
    # every signed permutation of the axes, so the set is the whole group (closed, with
    # inverses); the operators' inverses are the transposes, checked below (`permute_t`)
    x = SVector(1, 2, 3)
    @test length(unique(R(x) for R in G)) == 48
    @test canonical_offset(SVector(-2, 3, 0)) == SVector(3, 2, 0)
    small, embed = cube_boundary_points(Val(3), 6, 0.55)
    sc = symmetry_classes(Val(3), 6, embed, 1, false)
    @test length(sc.reps) == 16
    @test sort([count(==(c), sc.class) for c in 1:16]) == sort([48; fill(24, 9); 12; 12; 8; 8; 6; 6])
    small2, embed2 = cube_boundary_points(Val(2), 6, 0.55)
    sc2 = symmetry_classes(Val(2), 6, embed2, 1, false)
    @test length(sc2.reps) == 7 && length(sc2.class) == 40
    # the signed permutations are permutations with signs, and Pᵀ undoes P
    for f in (1, 17, 100)
        @test sort(sc.idx[f]) == 1:length(embed)
        v = randn(rng, length(embed))
        @test permute_t(sc, f, permute(sc, f, v)) ≈ v
    end
end

# Yukawa 3D is left out: it is radial like Laplace 3D, and the classes depend only on the
# dimension, the order and the components (`symmetry_classes`)
@testset "classes reproduce the translation operators: $(name)" for (name, K, D, p) in (
        ("Laplace 3D", Laplace3D(), 3, 6), ("Stokes 3D", Stokeslet3D(), 3, 5),
        ("Laplace 2D", Laplace2D(), 2, 8), ("Stokes 2D", Stokeslet2D(), 2, 8))
    @test check_symmetry_classes(K, Val(D), p, 0.1, 0.7) < 1e-13
    # applying through the permutation equals the dense product
    R = Float64
    a_small = (1 + 0.1) * 0.7 / 2
    small, embed = cube_boundary_points(Val(D), p, a_small)
    sc, ops = class_operators(K, small, embed, 0.7, p)
    worst = 0.0
    for f in (3, 20, length(sc.class))
        o = far_offsets(Val(D))[f]
        A = _multipole_to_check_matrix(K, small .+ Ref(SVector{D,R}(o) * 0.7), SVector{D,R}(o) * 0.7, 0.7, small, zero(SVector{D,R}))
        m = randn(rng, size(A, 2))
        worst = max(worst, mrd(permute(sc, f, ops[sc.class[f]] * permute_t(sc, f, m)), A * m))
    end
    @test worst < 1e-13     # measured up to 9.7e-15 (Laplace 3D)
end

# `circle_symmetry_classes` depends only on n, the components and the augmentation flag:
# one scalar kernel and the Stokeslet (2 components, a flux source) cover it
@testset "circle classes reproduce the translation operators: $(name), $n points" for (name, K) in (
        ("Laplace 2D", Laplace2D()), ("Stokes 2D", Stokeslet2D())), n in (16, 18, 17)
    ops = level_operators(KernelIndependent(K; nequiv=n), 0.7)
    sc = circle_symmetry_classes(n, ncomp(K, Val(2)), has_flux_source(K) || pins_pressure(K))
    offs = far_offsets(Val(2))
    # all 8 elements for 4 | n, the axis reflections for an even n, the y reflection for an odd one
    @test length(sc.reps) == (n % 4 == 0 ? 7 : iseven(n) ? 12 : 22) && length(sc.class) == 40
    @test all(r -> r in offs, sc.reps) && (n % 4 != 0 || all(r -> canonical_offset(r) == r, sc.reps))
    worst = 0.0
    nbad = 0
    for f in 1:40
        A = ops.M2L[f].A
        Aref = ops.M2L[findfirst(==(sc.reps[sc.class[f]]), offs)].A
        nbad += sort(sc.idx[f]) != 1:size(A, 1)            # each index map a permutation
        B = similar(A)
        idx = sc.idx[f]; sgn = sc.sgn[f]
        for j in axes(A, 2), i in axes(A, 1)
            B[idx[i], idx[j]] = sgn[i] * sgn[j] * Aref[i, j]
        end
        worst = max(worst, maximum(abs.(A - B)) / maximum(abs.(A)))
    end
    @test nbad == 0
    @test worst < 1e-13
end
