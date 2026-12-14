# The black box's stresslets and pressure on a device: what the extended Stokeslet (`_BBStokes`)
# costs. 10⁶ points (uniform, clustered), the tree on the device, Float32 (PREC=64: Float64),
# 800 points per leaf, the fast kernel; per order the black box plain (X 0: stokeslets), with the
# stresslets' column (X 1: stresslets), the pressure's row (X 2: stokeslets, velocity and
# pressure) and both (X 3: stresslets, velocity and pressure). The errors against Float64 direct
# sums at 500 sources; the translations' ranks (ru × rv) of level 3.
#   julia --project=bench/cuda -t auto bench/method_comparison/bb_stokes_ext.jl
# env: PS (orders, "4,6"), N (1000000), PPL (800), DISTS ("uniform,clustered"), PREC (32)
using FlexibleFMM, StaticArrays, LinearAlgebra, Random, Printf, CUDA
include(joinpath(@__DIR__, "..", "common.jl"))
const T = get(ENV, "PREC", "32") == "64" ? Float64 : Float32
const N = parse(Int, get(ENV, "N", "1000000"))
const PPL = parse(Int, get(ENV, "PPL", "800"))
const PS = parse.(Int, split(get(ENV, "PS", "4,6"), ","))
const DISTS = split(get(ENV, "DISTS", "uniform,clustered"), ",")
mover(x) = T === Float64 ? CUDA.CuArray(x) : cu(x)
function direct_at(K, pts, τ, sub, out)
    r = Vector{typeof(FlexibleFMM.target_field(K, pts[1], pts[2], τ[1], out))}(undef, length(sub))
    Threads.@threads for q in eachindex(sub)
        i = sub[q]; acc = zero(eltype(r))
        @inbounds for j in eachindex(pts)
            j == i && continue
            acc += FlexibleFMM.target_field(K, pts[j], pts[i], τ[j], out)
        end
        r[q] = acc
    end
    return r
end
println(config_line())
rng = MersenneTwister(1)
K64 = Stokeslet3D(); K = fastmath(Stokeslet3D(T))
box = (zero(SVector{3,T}), one(T))
for dname in DISTS
    pts = SVector{3,T}.(GENERATORS[dname](rng, N, Val(3)))
    pts64 = SVector{3,Float64}.(pts)
    f64 = [randn(rng, SVector{3,Float64}) for _ in 1:N]
    s64 = [Stresslet(randn(rng, SVector{3,Float64}), normalize(randn(rng, SVector{3,Float64}))) for _ in 1:N]
    sub = 1:500
    ref = Dict()
    for p in PS, X in 0:3
        m = BlackBox(K; p=p, stresslets=isodd(X), pressure=X >= 2)
        to32(t) = t isa Stresslet ? Stresslet(SVector{3,T}(t.f), SVector{3,T}(t.ν)) : SVector{3,T}(t)
        dens = isodd(X) ? (("stokeslets", f64), ("stresslets", s64)) : (("stokeslets", f64),)
        local plan
        line = ""
        tops = @elapsed (c = get!(() -> FlexibleFMM.level_operators(m, 0.125).extra.comp, ref, (p, X, :comp)))
        for (dn, τ64) in dens
            τ = to32.(τ64)
            ds = (sources=mover(pts), τ=mover(τ))
            nw = 100_000
            fw = FMM(m, pts[1:nw]; ppl=PPL, bbox=box)
            pw = DevicePlan(m, mover(pts[1:nw]); ppl=PPL, bbox=box, cache=fw.cache)
            dw = (sources=mover(pts[1:nw]), τ=mover(τ[1:nw]))
            device_matvec!(mover(zeros(SVector{3,T}, nw)), pw, dw)
            X >= 2 && device_matvec!(mover(zeros(T, nw)), pw, dw; output=Pressure())
            DevicePlan(m, ds.sources; ppl=PPL, bbox=box, cache=fw.cache); GC.gc()
            tp = @elapsed plan = DevicePlan(m, ds.sources; ppl=PPL, bbox=box, cache=fw.cache)
            u = mover(zeros(SVector{3,T}, N))
            device_matvec!(u, plan, ds)
            tu = minimum(@elapsed(device_matvec!(u, plan, ds)) for _ in 1:5)
            ue = get!(() -> direct_at(K64, pts64, τ64, sub, Potential()), ref, (dn, :u))
            eu = maximum(norm.(Array(u)[sub] .- ue)) / maximum(norm.(ue))
            line *= @sprintf(" | %s u %6.2f ms %.0e", dn[1:6], 1e3tu, eu)
            if X >= 2
                pr = mover(zeros(T, N))
                device_matvec!(pr, plan, ds; output=Pressure())
                tpr = minimum(@elapsed(device_matvec!(pr, plan, ds; output=Pressure())) for _ in 1:5)
                pe = get!(() -> direct_at(K64, pts64, τ64, sub, Pressure()), ref, (dn, :p))
                epr = maximum(abs.(Array(pr)[sub] .- pe)) / maximum(abs.(pe))
                line *= @sprintf(" p %6.2f ms %.0e", 1e3tpr, epr)
            end
        end
        @printf "%-9s p%d X%d | operators %5.1f s ranks %3d×%3d%s\n" dname p X tops size(c.U, 2) size(c.Vt, 1) line
    end
end
