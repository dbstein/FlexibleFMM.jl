# Measured: 44 s in a fresh session after testutils.jl (first run, 4 threads, a loaded machine).
# The 3D cube method's worst-case translation error against p, a study printed with
# @info: a unit source at the near corner of the source box at offset (2, 0, 0), targets
# on the facing face of the target box, for Laplace and for the Stokes stokeslet,
# stresslet and doublet. The main suite keeps the contract at p = 8 for Laplace
# (test_3d.jl, "cube operators over all 316 offsets: Laplace") and the Stokes operators
# at p = 6 ("cube operators ...: Stokes").
using FlexibleFMM: level_operators, far_offsets, apply!, partial_local_length, l2t

let
    rng = Xoshiro(411)
    K3 = Laplace3D(); KS3 = Stokeslet3D()
    w = 1.0; off = SVector(2, 0, 0); cs = P3(off)
    xs = [cs + P3(-0.5, 0.5, 0.5)]
    ts = [P3(0.5, 0.5, 0.5), P3(0.5, 0, 0), P3(0.5, -0.5, -0.5), P3(0.5, 0.5, 0), P3(0.25, 0.5, 0.5)]
    function worst(m, τ)
        K = m.kernel
        ops = level_operators(m, w)
        fi = findfirst(==(off), far_offsets(Val(3)))
        M = multipole_of(m, ops, xs, τ, cs)
        pL = zeros(eltype(M), partial_local_length(m)); apply!(pL, ops.M2L[fi], M)
        L = local_of(m, ops, pL)
        return mrd([l2t(m, ops, L, t) for t in ts], direct(K, xs, τ, ts))
    end
    f = P3(0.4, -1.1, 0.3); ν = normalize(randn(rng, P3)); g = P3(-0.6, 0.2, 0.9)
    rows = String[]
    eL8 = NaN
    for p in (6, 8, 10)
        eL = worst(CubeKernelIndependent{3}(K3; p=p, d=0.1), [1.0])
        p == 8 && (eL8 = eL)
        line = "p = $p, pc = $(2p) ($(p^3 - (p-2)^3) / $((2p)^3 - (2p-2)^3) points): Laplace $(round(eL, sigdigits=2))"
        if p <= 8
            mS = CubeKernelIndependent{3}(KS3; p=p, d=0.1)
            es = [round(worst(mS, [τ]), sigdigits=2) for τ in (f, Stresslet(f, ν), Doublet(g))]
            line *= "; stokeslet $(es[1]), stresslet $(es[2]), doublet $(es[3])"
        end
        push!(rows, line)
    end
    @info "3D worst-case translation error (corner source, facing face), d = 0.1\n" * join(rows, "\n")
    @test eL8 < 5e-6
end
