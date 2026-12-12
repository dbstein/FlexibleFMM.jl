# The self evaluation (L2P + near field) on KernelAbstractions 0.9's CPU backend, on one plan's locals, best of 5:
#   fallback      the plan's own (`_evaluate_leaves!`: on KA 0.9's CPU, `evaluate_at_sources!`, a work-item per target)
#   dealt 32×4    `leaves_cpu!`: a workgroup of 32 per pass of a leaf's targets (`_eval_items`), 4 targets a work-item,
#                 the colleagues' sources read from memory (no local memory, no barrier, so KA 0.9's CPU runs it), the
#                 items dealt round-robin over the threads (KA 0.9 cuts a launch's workgroups into nthreads contiguous
#                 chunks of equal count)
#   host loops    `leaves_hostloops!`: the same with the host's loops inside (`_direct_range4`), the items heaviest
#                 first as `_eval_items` orders them (sorted), then dealt round-robin (dealt)
#   host          FlexibleFMM's threaded evaluate_at_sources on the same points
# and each kernel's output against the fallback's (dealt 32×4, host loops sorted, host loops dealt). One group of sources.
# ARGS: kernel=laplace,stokes method=bb:6 dist=uniform,clustered ppl=800
# julia --project=. -t 12 bench/method_comparison/mac_leaves.jl (KernelAbstractions 0.9, whose CPU backend runs kernels
# without local memory as plain loops); log: logs/mac_leaves_m3max.log
using FlexibleFMM, StaticArrays, LinearAlgebra, Random, Printf, KernelAbstractions
const F = FlexibleFMM
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype
include(joinpath(pkgdir(FlexibleFMM), "bench", "common.jl"))

@kernel function leaves_cpu!(out, @Const(oidx), @Const(targets), @Const(ileaf), @Const(iq0), @Const(locals), far,
                             @Const(level), @Const(centers), @Const(colleagues), @Const(gplo), @Const(gphi), src, den,
                             Kk, cK, output, ::Val{D}, ::Val{nc}, ::Val{WG}, ::Val{TPT}) where {D,nc,WG,TPT}
    K = F._kernel_value(Kk)
    b = @index(Group, Linear)
    t = @index(Local, Linear)
    @inbounds begin
        i = Int(ileaf[b])
        hi = Int(gphi[1, i])
        qs = F._leaf_slots(Int(iq0[b]), Int(t), Val(WG), Val(TPT))
        if qs[1] <= hi
            xs = F._leaf_points(targets, qs, hi)
            accs = F._leaf_zeros(eltype(out), Val(TPT))
            accs = F._leaf_far(far, locals, i, level, centers, xs, accs, K, output, Val(D), Val(nc))
            for c in 1:3^D
                node = Int(colleagues[c, i])
                node == 0 && continue
                jlo = Int(gplo[1, node])
                jhi = Int(gphi[1, node])
                if node == i
                    for j in jlo:jhi
                        accs = F._near_own(accs, K, src[j], xs, F._prescale(cK, den[j]), output, j, qs)
                    end
                else
                    for j in jlo:jhi
                        accs = F._near_one(accs, K, src[j], xs, F._prescale(cK, den[j]), output)
                    end
                end
            end
            for a in 1:TPT
                qs[a] <= hi && (out[oidx[qs[a]]] = accs[a])
            end
        end
    end
end

# the same, the host's loops inside (`_direct_range4`: four targets a source where `_four_at_once`, else each
# target alone, `@simd` with reassociation, as evaluate_at_sources)
@kernel function leaves_hostloops!(out, @Const(oidx), @Const(targets), @Const(ileaf), @Const(iq0), @Const(locals), far,
                                   @Const(level), @Const(centers), @Const(colleagues), @Const(gplo), @Const(gphi), src, den,
                                   K, output, ::Val{D}, ::Val{nc}, ::Val{WG}) where {D,nc,WG}
    b = @index(Group, Linear)
    t = @index(Local, Linear)
    @inbounds begin
        i = Int(ileaf[b])
        hi = Int(gphi[1, i])
        qs = F._leaf_slots(Int(iq0[b]), Int(t), Val(WG), Val(4))
        if qs[1] <= hi
            xs = F._leaf_points(targets, qs, hi)
            accs = F._leaf_zeros(eltype(out), Val(4))
            accs = F._leaf_far(far, locals, i, level, centers, xs, accs, K, output, Val(D), Val(nc))
            accs = near_hostloops(K, src, den, colleagues, gplo, gphi, i, xs, qs, accs, output, Val(D))
            for a in 1:4
                qs[a] <= hi && (out[oidx[qs[a]]] = accs[a])
            end
        end
    end
end
@inline function near_hostloops(K, src, den, colleagues, gplo, gphi, i, xs, qs, accs, output, ::Val{D}) where {D}
    @inbounds for c in 1:3^D
        node = Int(colleagues[c, i])
        node == 0 && continue
        r = Int(gplo[1, node]):Int(gphi[1, node])
        accs = F._direct_range4(K, src, den, xs, r, node == i ? qs : (0, 0, 0, 0), accs, output)
    end
    return accs
end

kv = Dict(String(split(a, "=")[1]) => String(split(a, "=")[2]) for a in ARGS)
kerns = split(get(kv, "kernel", "laplace,stokes"), ","); methods = split(get(kv, "method", "bb:6"), ",")
dists = split(get(kv, "dist", "uniform,clustered"), ","); ppls = parse.(Int, split(get(kv, "ppl", "800"), ","))
N = 1_000_000
be = KernelAbstractions.CPU()
best(f) = (f(); minimum(_ -> @elapsed((f(); KernelAbstractions.synchronize(be))), 1:5))
println(Threads.nthreads(), " threads, KernelAbstractions ", pkgversion(KernelAbstractions))
for dname in dists, kn in kerns, ms in methods, ppl in ppls
    rng = MersenneTwister(1)
    pts = GENERATORS[dname](rng, N, Val(3))
    _, K = parse_kernel(kn, Val(3), Float64)
    mname, m = parse_method(ms, K, Val(3))
    τ = density(rng, kernel_kind(kn), K, N, Val(3))
    f = FMM(m, pts; ppl=ppl, bbox=(zero(SVector{3,Float64}), 1.0))
    st = FMMState(f, expansion_eltype(m, Float64, eltype(τ)), Float64, eltype(τ))
    st.sources[1] .= pts[f.tree.perm]; st.τ[1] .= τ[f.tree.perm]
    upward_pass!(st, f); downward_pass!(st, f; empty_leaves=false)
    th = minimum(_ -> @elapsed(evaluate_at_sources(f, st)), 1:5)
    plan = DevicePlan(f, identity)
    dev = plan.dev
    out = similar(τ, typeof(F.target_field(K, pts[1], pts[2], τ[1], Potential())))
    device_matvec!(out, plan, (sources=pts, τ=τ))
    ds = F._sorted_inputs(plan, (sources=pts, τ=τ))
    dsl = (locals=plan.locals, sources=ds.sources, τ=ds.τ)
    items = F._eval_items(plan, 1)
    tf = best(() -> F._evaluate_leaves!(out, dev, items, dsl, 1))
    ref = copy(out)
    nc = F.ncomp(dev.kernel, Val(3))
    Ku, cK = F._unit_kernel(dev.kernel, eltype(ds.τ[1]))
    il, iq = items
    nt = Threads.nthreads()
    deal = reduce(vcat, [k:nt:length(il) for k in 1:nt])
    ild, iqd = il[deal], iq[deal]
    run(il, iq, ::Val{WG}, ::Val{TPT}) where {WG,TPT} =
        leaves_cpu!(be, WG)(out, dev.gperm[1], ds.sources[1], il, iq, plan.locals, dev.far, dev.level, dev.centers, dev.colleagues,
                            dev.gplo, dev.gphi, ds.sources[1], ds.τ[1], Ku, cK, Potential(), Val(3), Val(nc), Val(WG), Val(TPT);
                            ndrange=WG * length(il))
    runh(il, iq) = leaves_hostloops!(be, 32)(out, dev.gperm[1], ds.sources[1], il, iq, plan.locals, dev.far, dev.level, dev.centers,
                                             dev.colleagues, dev.gplo, dev.gphi, ds.sources[1], ds.τ[1], dev.kernel, Potential(), Val(3),
                                             Val(nc), Val(32); ndrange=32 * length(il))
    fill!(out, zero(eltype(out)))
    td = best(() -> run(ild, iqd, Val(32), Val(4)))
    e2 = maximum(norm.(out .- ref)) / maximum(norm.(ref))
    fill!(out, zero(eltype(out)))
    tl = best(() -> runh(il, iq))
    e1 = maximum(norm.(out .- ref)) / maximum(norm.(ref))
    fill!(out, zero(eltype(out)))
    tH = best(() -> runh(ild, iqd))
    e3 = maximum(norm.(out .- ref)) / maximum(norm.(ref))
    @printf("%-9s %-7s %-4s ppl %4d | fallback %7.1f | dealt 32×4 %7.1f | host loops: sorted %7.1f dealt %7.1f | host %7.1f ms | host loops dealt/host %4.2f | vs fallback %.0e %.0e %.0e\n",
            dname, kn, mname, ppl, 1e3tf, 1e3td, 1e3tl, 1e3tH, 1e3th, tH / th, e2, e1, e3)
    flush(stdout)
end
