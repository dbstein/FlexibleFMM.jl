# Measured 70 s in a fresh session after testutils, 53 s a second time (4 threads, load ~45). Main-suite cover: runs I and L, test_cubeki.jl, and the 3D cube runs.
# The level-wise spectral M2L (blocked layout, a target's sums over its pairs in registers)
# against the single-vector `apply!` summed pair by pair, level by level: one and several
# components, two and three dimensions, real, dual and complex expansions; the columns of
# targets without far pairs are left as they were. A localization aid. Main-suite coverage,
# end to end: runs I and L (test_cubeki.jl: real and complex transforms, one and two parts,
# one and two components) and the 3D cube runs R1 and R3 (one and three components, the
# per-pair `_hadamard_block!`); the single-vector `apply!` against the dense matrix in
# test_cubeki.jl.
using FlexibleFMM: CubeKernelIndependent, nlevels, apply!, pair_range, m2l_level!

rng = Xoshiro(66)

_flat(x::Real) = x isa ForwardDiff.Dual ? (ForwardDiff.value(x), ForwardDiff.partials(x)...) : (x,)
_flat(x::Complex) = (real(x), imag(x))
_maxabs(A) = maximum(x -> maximum(abs, _flat(x)), A)
# densities of each kind: scalars or SVectors of C components; duals with two partials,
# not TDual's one: three parts in the blocked layout, so that a mixup of partials shows
function levelwise_density(kind, n, C)
    one_() = kind === :real ? randn(rng) : kind === :dual ? ForwardDiff.Dual{:test}(randn(rng), randn(rng), randn(rng)) : randn(rng, ComplexF64)
    return C == 1 ? [one_() for _ in 1:n] : [SVector{C}(one_() for _ in 1:C) for _ in 1:n]
end

@testset "level-wise spectral M2L equals the pairwise sum: $(name), $(kind)" for (name, K, p, D, N) in (
        ("Laplace 2D", Laplace2D(), 6, 2, 1500), ("Stokeslet 2D", Stokeslet2D(), 6, 2, 1500),
        ("Laplace 3D", Laplace3D(), 6, 3, 400), ("Laplace 3D, odd p", Laplace3D(), 5, 3, 400),
        ("Stokeslet 3D", Stokeslet3D(), 4, 3, 400)),
    kind in (:real, :dual, :complex)
    C = K isa Union{Stokeslet2D,Stokeslet3D} ? D : 1
    (kind === :complex && C > 1) && continue       # the Stokeslets take real and dual densities
    pts = D == 2 ? mixed_points(rng, N) :
          [clamp.(i <= N ÷ 2 ? 0.5 .+ 0.04 .* randn(rng, P3) : rand(rng, P3), 0.001, 0.999) for i in 1:N]
    m = CubeKernelIndependent{D}(K; p=p)
    f = FMM(m, pts; ppl=D == 2 ? 10 : 20, bbox=(zero(SVector{D,Float64}), 1.0))
    @test nlevels(f) >= 4
    st = build_expansions(f, pts, levelwise_density(kind, N, C))
    Mp = st.multipoles
    worst = 0.0
    untouched_ok = true
    for l in 3:nlevels(f)
        il = f.tree.ilists[l]
        isempty(il.tgt) && continue
        lr = f.tree.level_range[l]
        off = first(lr) - 1
        ops = f.ops[l]
        pL = randn(rng, size(st.plocals, 1), length(lr)) .* one(eltype(Mp))
        ref = copy(pL)
        for fidx in eachindex(ops.M2L), q in pair_range(il, fidx)
            apply!(view(ref, :, il.tgt[q] - off), ops.M2L[fidx], Mp[:, il.src[q]], ops.m2l_scale)
        end
        before = copy(pL)
        m2l_level!(pL, m, ops, Mp, il, off, st)
        worst = max(worst, _maxabs(pL - ref) / _maxabs(ref - before))
        untouched = setdiff(1:length(lr), il.torder .- off)
        untouched_ok &= pL[:, untouched] == before[:, untouched]
    end
    @test worst <= 2e-14                              # measured 1.7e-15
    @test untouched_ok
end
