# The black box's translations by pairs of parents (`DeviceBoxCode(…; pairs=true)`, the default) by part, on the
# planner's black box plans: the compression of the multipoles (Vt), the pairs' gather, their strided-batched GEMM,
# the per-target sum, the expansion (U); the batches' width and padding (columns over the pairs) and the GEMM's rate
# (on all its columns, and on the pairs alone). Each part run as an application (a CUDA graph's replay), best of
# ≥ 3 and 0.2 s.
#   julia --project=bench/cuda -t 16 bench/method_comparison/bb_pairs_parts.jl cuda_f32_wisdom.toml
# CASES=name:tol,…
using FlexibleFMM, StaticArrays, LinearAlgebra, Printf, Logging, CUDA, KernelAbstractions
using FlexibleFMM: _run_application!, _best_time, _gemm!, _bb_m2l_range, _bb_pair_gather!, _bb_pair_sum!, _batched_mul!, _block_m2l!, _m2l_finish!
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
const TO = Float32
isempty(ARGS) || import_boxcode_wisdom(ARGS[1])
println("CUDA ", TO, " ", CUDA.name(CUDA.device()))
tf(fl, ms) = fl / (ms * 1e-3) / 1e12
for (name, tol) in [(String(s[1]), parse(Float64, s[2])) for s in split.(split(get(ENV, "CASES", "two:1e-5,many:1e-4,many:1e-5,flow:1e-3,flow:1e-4,flowmany:1e-3,flowmany:1e-4"), ","), ":")]
    K, F = PROBLEMS[name]
    pl = with_logger(NullLogger()) do
        plan_boxcode(K, F; bbox=box, tol=tol, device=CUDA.cu, eltype=Float32, methods=[:bb])
    end
    bc = BoxCode(pl)
    d = DeviceBoxCode(bc, CuArray; eltype=TO)
    be = get_backend(d.F); plan = d.plan; b = plan.blocks; pr = b.pairs[3]
    pr === nothing && (@printf("%-8s %.0e: no pairs (fewer than `_BB_PAIR_MIN` a slot)\n", name, tol); continue)
    sync() = KernelAbstractions.synchronize(be)
    stage(f) = (runs = Dict{Any,Any}(); () -> _run_application!(f, be, runs, ()))
    t(f) = 1e3 * _best_time(stage(f), sync, 0.2)
    lo, hi, s = _bb_m2l_range(b, plan, 3)
    rv, ru = size(b.Mt, 1), size(b.Lt, 1); nch = 8
    lb = pr.lb; st = b.stack[3]
    gv = clamp(32 * cld(nch * rv, 32), 32, 256); gu = clamp(32 * cld(nch * ru, 32), 32, 256)
    nt = length(pr.tcf)
    batches = [(b0, pr.kb[ib]) for (ib, b0) in enumerate(0:lb:pr.lmax-1) if pr.kb[ib] > 0]
    gather() = for (b0, k) in batches
        _bb_pair_gather!(be, gv)(b.G, b.Mt, pr.src, pr.first, Int32(b0), Int32(lb), Val(nch); ndrange=gv * lb * k)
    end
    gemm() = for (b0, k) in batches
        G = reshape(view(b.G, 1:nch*rv*lb*k), nch * rv, lb, k); Y = reshape(view(b.Y, 1:nch*ru*lb*k), nch * ru, lb, k)
        A = reshape(view(vec(st), 1:nch*ru*nch*rv*k), nch * ru, nch * rv, k)
        _batched_mul!(Y, A, G)
    end
    sum!() = for (b0, k) in batches
        _bb_pair_sum!(be, gu)(b.Lt, b.Y, pr.tcf, pr.trank, plan.dev.level, plan.m2l_scale, Int32(k), Int32(b0), Int32(lb), Val(nch), Val(26); ndrange=gu * nt)
    end
    tm2l = t(() -> (_block_m2l!(b, plan, be, 3); _m2l_finish!(b, plan, be, 3, true)))
    tc = t(() -> _gemm!(view(b.Mt, :, lo:hi), b.Vt[s], view(plan.multipoles, :, lo:hi)))
    te = t(() -> _gemm!(view(plan.plocals, :, lo:hi), b.U[s], view(b.Lt, :, lo:hi)))
    tg = t(gather); tm = t(gemm); ts = t(sum!)
    cols = sum(lb * k for (_, k) in batches)
    fl = 2.0 * nch * ru * nch * rv * cols
    @printf("%-8s %.0e bb%d rv %d ru %d | pairs %d targets %d, lb %d, %d batches, columns %d (%.2f of the pairs) | translations %.3f = Vt %.3f + gather %.3f + GEMM %.3f (%.1f TF; %.1f on the pairs) + sum %.3f + U %.3f + rest %.3f ms\n",
            name, tol, pl.p, rv, ru, pr.np, nt, lb, length(batches), cols, cols / pr.np, tm2l, tc, tg, tm, tf(fl, tm),
            tf(fl * pr.np / cols, tm), ts, te, tm2l - tc - tg - tm - ts - te)
end
