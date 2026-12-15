# The black box's compressed translations in the device box code by sibling groups and lists (`pairs=false`), by
# part, on the planner's black box plans:
# the compression of the multipoles (Vt), the sibling groups (gather, GEMM, store), the lists by offset, the
# expansion (U); the groups' fill (the colleagues with children over 26) and the GEMMs' rates. Each part run as
# an application (a CUDA graph's replay), best of ≥ 3 and 0.2 s.
#   julia --project=bench/cuda -t 16 bench/method_comparison/bb_m2l_parts.jl cuda_f32_wisdom.toml
# CASES=name:tol,…; T=Float32|Float64
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf, Logging, CUDA, KernelAbstractions
using FlexibleFMM: _run_application!, _best_time, _device_volume_passes!, _device_volume_near!, _gemm!, _block_m2l!,
                   _m2l_finish!, _bb_m2l_range, _bb_group_gather!, _bb_group_store!, _bb_lists!, _column_tiles, _tile_per,
                   _coupling_scales, self_colleague_slot, _device_passes!, _device_volume_s2m!
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
const TO = get(ENV, "T", "Float32") == "Float32" ? Float32 : Float64
isempty(ARGS) || import_boxcode_wisdom(ARGS[1])
cases = [(String(s[1]), parse(Float64, s[2])) for s in split.(split(get(ENV, "CASES",
         "two:1e-5,many:1e-4,many:1e-5,flow:1e-3,flow:1e-4,flowmany:1e-3,flowmany:1e-4"), ","), ":")]
println("CUDA ", TO, " ", CUDA.name(CUDA.device()))
tf(fl, ms) = fl / (ms * 1e-3) / 1e12
for (name, tol) in cases
    K, F = PROBLEMS[name]
    pl = with_logger(NullLogger()) do
        plan_boxcode(K, F; bbox=box, tol=tol, device=CUDA.cu, eltype=TO, methods=[:bb])
    end
    bc = BoxCode(pl)
    d = DeviceBoxCode(bc, CUDA.cu; eltype=TO, pairs=false)
    fv = CUDA.cu(Matrix{TO}(bc.density))
    be = get_backend(d.F)
    sync() = KernelAbstractions.synchronize(be)
    stage(f) = (runs = Dict{Any,Any}(); () -> _run_application!(f, be, runs, ()))
    t(f) = 1e3 * _best_time(stage(f), sync, 0.2)
    u = similar(fv)
    plan = d.plan
    b = plan.blocks
    lo, hi, s = _bb_m2l_range(b, plan, 3)
    nb = b.nb
    D = 3; nch = 8
    rv, ru = size(b.Mt, 1), size(b.Lt, 1)
    N1, N2 = size(b.U[s], 1), size(b.Vt[s], 2)
    grp = b.groups[3]; ng = length(grp)
    fat = b.fat[s]
    # the groups' fill: per group parent, its colleagues (other than itself) that have children
    col = Array(plan.dev.colleagues); cf = Array(b.cf); g = Array(grp)
    self = self_colleague_slot(Val(D))
    have = 0
    for P in g, c in axes(col, 1)
        c == self && continue
        Q = col[c, P]
        Q > 0 && cf[Q] > 0 && (have += 1)
    end
    fill = ng == 0 ? 0.0 : have / (26 * ng)
    li = b.lists[3]; le = b.elists[3]
    npl = (li === nothing ? 0 : li.np) + (le === nothing ? 0 : le.np)
    ncols = hi - lo + 1
    tall = 1e3 * _best_time(() -> volume_potential!(u, d, fv), sync, 0.2)
    tpass = t(() -> _device_volume_passes!(d; sync=false))
    tm2l = t(() -> (_block_m2l!(b, plan, be, 3); _m2l_finish!(b, plan, be, 3, true)))
    tcomp = t(() -> _gemm!(view(b.Mt, :, lo:hi), b.Vt[s], view(plan.multipoles, :, lo:hi)))
    texp = t(() -> _gemm!(view(plan.plocals, :, lo:hi), b.U[s], view(b.Lt, :, lo:hi)))
    dev = plan.dev
    csc = _coupling_scales(dev.far, dev.level)
    gather() = for g0 in 1:b.gcap:ng
        nc = min(b.gcap, ng - g0 + 1)
        tl, gs, nr = _column_tiles(nch * rv, nb * nc, _tile_per(be))
        _bb_group_gather!(be, gs)(b.Bg, b.Mt, grp, b.cf, dev.colleagues, dev.level, plan.m2l_scale, g0, Int32(self), Val(nch),
                                  Val(nb), nc, dev.centers, csc, tl; ndrange=nr)
    end
    gemm() = for g0 in 1:b.gcap:ng
        nc = min(b.gcap, ng - g0 + 1)
        _gemm!(view(b.Yg, :, 1:nb*nc), fat, view(b.Bg, :, 1:nb*nc))
    end
    store() = for g0 in 1:b.gcap:ng
        nc = min(b.gcap, ng - g0 + 1)
        tl, gs, nr = _column_tiles(size(b.Yg, 1), nb * nc, _tile_per(be))
        _bb_group_store!(be, gs)(b.Lt, b.Yg, grp, b.cf, g0, Val(nb), nc, dev.centers, csc, dev.level, tl; ndrange=nr)
    end
    tga = ng == 0 ? 0.0 : t(gather); tgm = ng == 0 ? 0.0 : t(gemm); tst = ng == 0 ? 0.0 : t(store)
    tli = t(() -> (_bb_lists!(b, li, 3, plan, be); _bb_lists!(b, le, 3, plan, be)))
    fg = 2.0 * size(fat, 1) * size(fat, 2) * ng * nb
    @printf("%-8s %.0e: q %d n %s bb%d cut %.1e | leaves %d nodes %d | rv %d ru %d (N %d) | groups %d fill %.2f, list pairs %d (%.1f%% of the groups' far pairs)\n",
            name, tol, pl.order, string(pl.degree), pl.p, pl.cut, length(bc.leaves), ncols, rv, ru, N2, ng, fill, npl,
            100 * npl / max(1, 8 * 208 * ng * fill))
    @printf("   all %8.3f  passes %8.3f  M2L %8.3f ms = Vt %6.3f (%4.1f TF) + gather %6.3f + GEMM %7.3f (%4.1f TF, %.0f%% on zero colleagues) + store %6.3f + lists %6.3f + U %6.3f (%4.1f TF)\n",
            tall, tpass, tm2l, tcomp, tf(2.0 * rv * N2 * ncols * nb, tcomp), tga, tgm, tf(fg, tgm), 100 * (1 - fill), tst, tli,
            texp, tf(2.0 * N1 * ru * ncols * nb, texp))
    flush(stdout)
end
