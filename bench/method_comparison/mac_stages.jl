# KernelAbstractions' CPU expansions by stage (a copy of `_device_passes!` for the compressed black box with timers,
# checked against `_device_build_expansions!`), best of 5 per stage, beside the host's up and down passes on the same
# points. Stages: zero (the GEMM outputs, multipoles, locals), S2M (+ scatter into the tree), M2M, M2L compress
# (Vt GEMMs), M2L groups (gather, GEMM, store), M2L lists, M2L expand (U GEMMs), L2L, leaf locals (gather + scatter).
# ARGS: kernel=laplace,stokes method=bb:6,bb:8 dist=uniform,clustered ppl=200,800 blas=openblas|accelerate
# julia --project=. -t 12 bench/method_comparison/mac_stages.jl blas=accelerate (KernelAbstractions 0.9; the copy
# follows `_device_passes!` at 416c375); log: logs/mac_stages_m3max.log
using FlexibleFMM, StaticArrays, LinearAlgebra, Random, Printf, KernelAbstractions
const F = FlexibleFMM
using FlexibleFMM: upward_pass!, downward_pass!, FMMState, expansion_eltype, nlevels
include(joinpath(pkgdir(FlexibleFMM), "bench", "common.jl"))
kv = Dict(String(split(a, "=")[1]) => String(split(a, "=")[2]) for a in ARGS)
kerns = split(get(kv, "kernel", "laplace,stokes"), ","); methods = split(get(kv, "method", "bb:6,bb:8"), ",")
dists = split(get(kv, "dist", "uniform,clustered"), ","); ppls = parse.(Int, split(get(kv, "ppl", "200,800"), ","))
get(kv, "blas", "openblas") == "accelerate" && (F.use_accelerate() || error("no Accelerate"))
N = 1_000_000
println(Threads.nthreads(), " threads, KernelAbstractions ", pkgversion(KernelAbstractions), ", BLAS ", BLAS.get_num_threads(), " ",
        join(map(l -> basename(l.libname), BLAS.get_config().loaded_libs), ","))

macro tm(t, k, ex)
    quote
        local a = time_ns()
        $(esc(ex))
        $(esc(t))[$(esc(k))] += (time_ns() - a) / 1e6
    end
end
function m2l_block!(t, b, plan, backend, l)
    r = F._bb_m2l_range(b, plan, l)
    r === nothing && return
    lo, hi, s = r
    n = size(plan.multipoles, 2)
    @tm t 4 begin
        if b.nb == 1
            F._gemm!(view(b.Mt, :, lo:hi), b.Vt[s], view(plan.multipoles, :, lo:hi))
            fill!(view(b.Lt, :, lo:hi), zero(eltype(b.Lt)))
        else
            N2 = size(b.Vt[s], 2)
            for a in 1:b.nb
                F._gemm!(view(b.Mt, :, (a-1)*n+lo:(a-1)*n+hi), b.Vt[s], view(plan.multipoles, (a-1)*N2+1:a*N2, lo:hi))
                fill!(view(b.Lt, :, (a-1)*n+lo:(a-1)*n+hi), zero(eltype(b.Lt)))
            end
        end
    end
    @tm t 5 begin
        grp = b.groups[l]
        ng = length(grp)
        if ng > 0
            nch = 8
            self = Int32(F.self_colleague_slot(Val(3)))
            dev = plan.dev
            csc = F._coupling_scales(dev.far, dev.level)
            for g0 in 1:b.gcap:ng
                nc = min(b.gcap, ng - g0 + 1)
                tl, gs, nr = F._column_tiles(nch * size(b.Mt, 1), b.nb * nc, F._tile_per(backend))
                @tm t 10 F._bb_group_gather!(backend, gs)(b.Bg, b.Mt, grp, b.cf, dev.colleagues, dev.level, plan.m2l_scale, g0, self,
                                                          Val(nch), Val(b.nb), nc, dev.centers, csc, tl; ndrange=nr)
                @tm t 11 F._gemm!(view(b.Yg, :, 1:b.nb*nc), b.fat[s], view(b.Bg, :, 1:b.nb*nc))
                tl, gs, nr = F._column_tiles(size(b.Yg, 1), b.nb * nc, F._tile_per(backend))
                @tm t 12 F._bb_group_store!(backend, gs)(b.Lt, b.Yg, grp, b.cf, g0, Val(b.nb), nc, dev.centers, csc, dev.level, tl; ndrange=nr)
            end
        end
    end
    @tm t 6 F._bb_lists!(b, b.lists[l], l, plan, backend)
    @tm t 7 begin
        N1 = size(b.U[s], 1)
        for a in 1:b.nb
            Pv = b.nb == 1 ? view(plan.plocals, :, lo:hi) : view(plan.plocals, (a-1)*N1+1:a*N1, lo:hi)
            Lv = view(b.Lt, :, (a-1)*n+lo:(a-1)*n+hi)
            b.merged ? F._gemm!(Pv, b.U[s], Lv) : F._gemm_add!(Pv, b.U[s], Lv)
        end
    end
end
function timed_passes!(plan, ds)
    backend = get_backend(plan.multipoles)
    L = plan.nlevels
    Nm, pll = plan.nm, plan.pll
    Mp, Pl = plan.multipoles, plan.plocals
    b = plan.blocks
    t = zeros(12)
    @tm t 1 begin
        fill!(plan.locals, zero(eltype(plan.locals)))
        fill!(Mp, zero(eltype(Mp)))
        F._zero_gemm_outputs!(plan)
        fill!(Pl, zero(eltype(Pl)))
    end
    for l in L:-1:3
        nq = length(plan.s2m_nodes[l])
        @tm t 2 if nq > 0
            F._device_s2m!(plan, ds, l, backend)
            tl, gs, nr = F._column_tiles(Nm, nq, F._tile_per(backend))
            F._scatter_cols!(backend, gs)(Mp, plan.Mup[l], plan.s2m_nodes[l], one(eltype(Mp)), tl; ndrange=nr)
        end
        @tm t 3 (l < L && F._m2m_level!(plan.dev.far, plan, l, backend))
    end
    @assert length(plan.mlog) <= 1 && all(isempty, plan.chunks) && all(isempty, plan.echunks)
    plan.merged && m2l_block!(t, b, plan, backend, 3)
    for l in 3:L
        @tm t 8 (l > 3 && F._l2l_level!(plan.dev.far, plan, l, backend))
        plan.merged || m2l_block!(t, b, plan, backend, l)
        nq = length(plan.leaf_nodes[l])
        @tm t 9 if nq > 0
            tl, gs, nr = F._column_tiles(pll, nq, F._tile_per(backend))
            F._gather_cols!(backend, gs)(plan.pLq[l], Pl, plan.leaf_nodes[l], tl; ndrange=nr)
            F._device_leaf_locals!(plan, l, backend)
        end
    end
    return t
end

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
    tu = minimum(_ -> @elapsed(upward_pass!(st, f)), 1:5)
    td = minimum(_ -> @elapsed(downward_pass!(st, f; empty_leaves=false)), 1:5)
    plan = DevicePlan(f, identity)
    plan.blocks isa F.BBCompressedM2L || error("not the compressed black box")
    ds = F._sorted_inputs(plan, (sources=pts, τ=τ))
    F._device_build_expansions!(plan, ds, false)
    M0, L0 = copy(plan.multipoles), copy(plan.locals)
    tw = timed_passes!(plan, ds)
    em = maximum(abs, plan.multipoles .- M0) / maximum(abs, M0)
    nanl = map(isnan, L0)
    el = maximum(abs, ifelse.(nanl, 0.0, plan.locals .- L0)) / maximum(abs, ifelse.(nanl, 0.0, L0))
    ts = fill(Inf, 12)
    for _ in 1:5
        ts .= min.(ts, timed_passes!(plan, ds))
    end
    tb = minimum(_ -> @elapsed(F._device_build_expansions!(plan, ds, false)), 1:5)
    fat = plan.blocks.fat[findfirst(!isnothing, plan.blocks.fat)]
    @printf("%-9s %-7s %-4s ppl %4d %2d lev | host up %6.1f down %7.1f | KA zero %5.1f S2M %6.1f M2M %6.1f | M2L compress %6.1f groups %7.1f (gather %6.1f GEMM %7.1f store %6.1f) lists %6.1f expand %6.1f | L2L %6.1f leaf %5.1f | KA sum %7.1f, whole %7.1f ms | fat %s gcap %d groups %d | copy vs real %.0e %.0e\n",
            dname, kn, mname, ppl, nlevels(f), 1e3tu, 1e3td, ts[1:5]..., ts[10:12]..., ts[6:9]..., sum(ts[1:9]), 1e3tb,
            size(fat), plan.blocks.gcap, sum(length, plan.blocks.groups), em, el)
    flush(stdout)
end
