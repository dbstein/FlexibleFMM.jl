# The black box's stresslets and pressure on the host: what the extended Stokeslet (`_BBStokes`)
# costs a matvec with stokeslets, 2·10⁵ uniform points, per stage; X 0 plain, 1 the stresslets'
# column, 2 the pressure's row, 3 both (`bb_stokes_ext.jl`: on a device).
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t 16 bench/method_comparison/bb_stokes_ext_host.jl
using FlexibleFMM, StaticArrays, LinearAlgebra, Random, Printf
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype
rng = MersenneTwister(1)
N = 200_000
pts = [rand(rng, SVector{3,Float64}) for _ in 1:N]
τ = [randn(rng, SVector{3,Float64}) for _ in 1:N]
K = Stokeslet3D()
for p in (6, 8), ppl in (100, 300), X in 0:3
    m = BlackBox(K; p=p, stresslets=isodd(X), pressure=X >= 2)
    tb = @elapsed f = FMM(m, pts; ppl=ppl, bbox=(zero(SVector{3,Float64}), 1.0))
    st = FMMState(f, Float64, Float64, eltype(τ))
    st.sources[1] .= pts[f.tree.perm]; st.τ[1] .= τ[f.tree.perm]
    upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false); evaluate_at_sources(f, st)
    tu = minimum(@elapsed(upward_pass!(st, f)) for _ in 1:3)
    td = minimum(@elapsed(downward_pass!(st, f; empty_leaves=false)) for _ in 1:3)
    ts = minimum(@elapsed(evaluate_at_sources(f, st)) for _ in 1:3)
    tpr = X >= 2 ? minimum(@elapsed(evaluate_at_sources(f, st; output=Pressure())) for _ in 1:3) : NaN
    @printf "p%d ppl %3d X%d | build %5.1f s | up %6.1f | down %6.1f | self %6.1f | matvec %6.1f ms | pressure self %6.1f\n" p ppl X tb 1e3tu 1e3td 1e3ts 1e3(tu + td + ts) 1e3tpr
end
