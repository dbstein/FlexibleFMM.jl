# The six distinct blocks M_ab (a ≤ b) of the Stokes operators are linearly independent, so no scheme of products
# (fixed matrix)·(combination of x_b) with scalar recombination can use fewer than 6 (mode-3 flattening rank).
#   julia --project=. -t 1 bench/volume/stokes_split/rank6.jl
using FlexibleFMM, LinearAlgebra, StaticArrays
BLAS.set_num_threads(1)
const F = FlexibleFMM
K = Stokeslet3D()
blk(A, k, a, b) = vec(A[(a-1)*k+1:a*k, (b-1)*k+1:b*k])
sv(A, k) = (S = svdvals(hcat([blk(A, k, a, b) for a in 1:3 for b in a:3]...)); S ./ S[1])
nt = F.near_tables(K, Val(3), 4)
for (i, T) in enumerate(nt.reps[1:4]); println("near class $i: σ/σ₁ of the 6 blocks = ", round.(sv(T, 64), sigdigits=2)); end
m = CubeKernelIndependent{3}(K; p=6); e = F.level_operators(m, 0.25).extra; N = length(e.small)
println("M2L p=6 (2,1,0): ", round.(sv(F._cube_m2l_matrix(K, e, 0.25, SVector(2, 1, 0)), N), sigdigits=2))
