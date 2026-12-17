# Measured 16 s in a fresh session after testutils, 1.3 s a second time (4 threads, load ~35). Main-suite cover: run P, test_stokes.jl.
# The 2D Stokes front end with new element and density types (run P′): dual positions and
# weights through the one-shot form, a Float32 plan, and a plan whose state is replaced
# when the densities change type. Main-suite coverage: run P (test_stokes.jl), the front
# end on the density types of runs N and O, which reaches `_state!`'s two branches (a new
# state, and the plan's state reused); dual positions through a Stokes FMM in run L
# (test_cubeki.jl, the square method); Float32 trees and operators in run G (test_float32.jl).
rng = Xoshiro(67)
const K2 = Stokeslet2D()

@testset "P′: the Stokes front end with duals, in Float32, and a change of density type" begin
    N = 1500
    pts = mixed_points(rng, N)
    tg = uniform_points(rng, 200)
    stk, dub = [randn(rng, P2) for _ in 1:N], [randn(rng, P2) for _ in 1:N]
    w = rand(rng, N)
    # dual positions and weights through the one-shot form
    V = [randn(rng, P2) for _ in 1:N]
    sd = [SVector(tdual(p[1], v[1]), tdual(p[2], v[2])) for (p, v) in zip(pts, V)]
    wd = tdual.(w, randn(rng, N))
    ud = StokesFMMKernel(sd; targets=tg, stokeslets=stk, doublets=dub, weights=wd, nequiv=60, ppl=20)
    @test eltype(ud) == SVector{2,TDual}
    udref = direct(K2, sd, [(wd[i] * stk[i], Doublet(wd[i] * dub[i])) for i in 1:N], tg)
    @test mrd(dparts(ud), dparts(udref)) < 1e-9       # measured 1.0e-10
    # Float32 plan
    # (against the direct sum on the rounded points: on the Float64 ones, the cluster's
    # separations of 1e-4 rounded to Float32 alone made a difference of 1e-4)
    pf, sf = SVector{2,Float32}.(pts), SVector{2,Float32}.(stk)
    uf = StokesFMMKernel(pf; stokeslets=sf, nequiv=40, ppl=20, precision=Float32)
    @test eltype(uf) == SVector{2,Float32}
    @test mrd(uf, direct_self(K2, SVector{2,Float64}.(pf), [(SVector{2,Float64}(s),) for s in sf])) < 2e-5   # measured 2.1e-6
    # another density set on the same plan: a new state of the new type
    plan = StokesFMMPlan(pts; targets=tg, nequiv=60, ppl=20)
    vt = Vector{P2}(undef, length(tg))
    stokes_fmm_eval!(vt, plan; stokeslets=stk, doublets=dub)
    st = plan.state
    stokes_fmm_eval!(vt, plan; doublets=dub)
    @test plan.state !== st
    @test mrd(vt, direct(K2, pts, Doublet.(dub), tg)) < 1.5e-10   # measured 1.5e-11
end
