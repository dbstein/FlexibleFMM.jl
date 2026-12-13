# The OpenCL builtins FlexibleFMM's kernels call on POCL (KernelAbstractions 0.10): each case's plan build and first
# device matvec (2·10⁴ uniform points, 100 per leaf) run under GPUCompiler's `@device_code dir=…`, which writes every
# kernel compiled, and each kernel's optimized LLVM is searched for calls to mangled OpenCL names (`_Z…`, e.g.
# `_Z4sqrtd` the double `sqrt`, `_Z3fmaddd` `fma`, `_Z3absl` the Int64 `abs`). The work-item queries and barriers are
# left out of the lists. A kernel compiled in an earlier case (the same types) is not compiled again, so a case lists
# only the kernels new to it. Most kernels also call an atomic max: KernelAbstractions' record of a throw
# (`exception_site` → `atomic_max_device!`, src/pocl/device/runtime.jl), reached only when a work-item throws; the
# last line counts the atomics and those from elsewhere.
# julia --project=$KA10 -t 12 bench/method_comparison/mac_pocl_builtins.jl [dir] (log: logs/mac_math_m3max.log)
using FlexibleFMM, KernelAbstractions, StaticArrays, Random
const F = FlexibleFMM
include(joinpath(pkgdir(FlexibleFMM), "bench", "common.jl"))
dir = isempty(ARGS) ? mktempdir() : ARGS[1]
cases = [("laplace", "bb:6", 3), ("stokes", "bb:6", 3), ("yukawa:10", "bb:6", 3), ("helmholtz:10", "bb:6", 3),
         ("laplace", "bb:12", 2), ("stokes", "bb:12", 2), ("laplace", "harmonics:8", 3), ("laplace", "cube:6", 3)]
println("KernelAbstractions ", pkgversion(KernelAbstractions), ", FlexibleFMM at ", basename(pkgdir(F)))
natomic, nother = Ref(0), Ref(0)
for (kn, ms, dim) in cases
    rng = MersenneTwister(1)
    N = 20_000
    pts = GENERATORS["uniform"](rng, N, Val(dim))
    _, K = parse_kernel(kn, Val(dim), Float64)
    _, m = parse_method(ms, K, Val(dim))
    τ = density(rng, kernel_kind(kn), K, N, Val(dim))
    f = FMM(m, pts; ppl=100, bbox=(zero(SVector{dim,Float64}), 1.0))
    sub = mkpath(joinpath(dir, replace("$(kn)_$(ms)_$(dim)D", ":" => "")))
    KernelAbstractions.POCL.@device_code dir = sub begin
        plan = DevicePlan(f, identity)
        out = similar(τ, typeof(F.target_field(K, pts[1], pts[2], τ[1], Potential())))
        device_matvec!(out, plan, (sources=pts, τ=τ))
    end
    println("== ", kn, " ", ms, " ", dim, "D")
    for file in sort(readdir(sub))
        endswith(file, ".opt.ll") || continue
        lines = readlines(joinpath(sub, file))
        names = Set{String}()
        for (i, l) in enumerate(lines)
            for mc in eachmatch(r"call [^@\n]*@(_Z\w+)\(", l)
                n = mc.captures[1]
                if occursin("AtomicSMax", n)
                    natomic[] += 1
                    any(j -> occursin("within `atomic_max_device!`", lines[j]), max(1, i - 6):i) || (nother[] += 1)
                elseif !occursin("__spirv_", n)
                    push!(names, n)
                end
            end
        end
        isempty(names) && continue
        println("   ", rpad(replace(file, r"^gpu_|_\d+\.opt\.ll$" => ""), 28), join(sort(collect(names)), " "))
    end
end
println("atomic max calls: ", natomic[], ", outside `atomic_max_device!` (the record of a throw): ", nother[])
