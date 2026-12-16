# The device box code's stages on KernelAbstractions' CPU backend (POCL under KernelAbstractions 0.10), for the
# planned cases of boxcode_stages_common.jl, to set against the host's (boxcode_stages.jl):
#   OPENBLAS_THREAD_TIMEOUT=4 julia --project=. -t N bench/method_comparison/ka_boxcode_stages.jl [names...]
# Stages (best of ≥ 3 and 0.5 s, each followed by a synchronize): all (an application), zero (the fills of the
# products' outputs, skipped where the backend's GEMM does not read them), dens, passes (S2M, translations, L2T),
# far, near, values. "products": the near field's products alone, as `_device_volume_near!` makes them, and the
# same products with each slice's columns split over Julia threads with BLAS on one (the host's arrangement).
# "GFlop": the near field's arithmetic on the device path, and the host's (one nq × nq product per pair). The near
# field is the kernels' (`near_kernels=true`), whose products these are.
include(joinpath(@__DIR__, "boxcode_stages_common.jl"))
using KernelAbstractions
using FlexibleFMM: DeviceBoxCode, _zero_gemm_outputs!, _to_coefficients!, _device_volume_densities!, _device_volume_passes!,
    _device_volume_far!, _device_volume_near!, _to_values!, _near_products!, _near_concatenated, _gemm!, _near_len, _fine_len

function best(g; mintime=0.5)
    g(); t, k, t0 = Inf, 0, time()
    while k < 3 || time() - t0 < mintime
        t = min(t, @elapsed g()); k += 1
    end
    return 1e3t
end
# the near field's products as the application makes them (mul3 for the slots' products, mul2 for the coarse
# classes); returns their arithmetic
function near_products!(dbc, mul3, mul2)
    f = 0.0
    ch = dbc.near_chunk; ncol = size(dbc.same_src, 1)
    for a in 1:ch:dbc.nleaves
        len = _near_len(ch, dbc.nleaves - a + 1)
        X = dbc.X[(ncol, len)]
        mul3(dbc.Y[(ncol, len)], dbc.same, X)
        f += 2.0 * size(dbc.same, 1) * size(dbc.same, 2) * size(X, 2) * size(X, 3)
    end
    pch = max(ch, ncol)
    for cl in eachindex(dbc.fine), (k, _) in enumerate(dbc.fine_chunks[cl])
        len = _fine_len(pch, dbc.fine_chunks[cl], k); m = size(dbc.fine_src[cl], 1)
        X = dbc.X[(m, len)]
        mul3(dbc.Y[(m, len)], dbc.fine[cl], X)
        f += 2.0 * size(dbc.fine[cl], 1) * size(dbc.fine[cl], 2) * size(X, 2) * size(X, 3)
    end
    for cl in eachindex(dbc.coarse), (k, _) in enumerate(dbc.coarse_chunks[cl])
        len = _fine_len(pch, dbc.coarse_chunks[cl], k)
        X = dbc.Xc[len]
        mul2(dbc.Yc[len], dbc.coarse[cl], X)
        f += 2.0 * size(dbc.coarse[cl], 1) * size(dbc.coarse[cl], 2) * size(X, 2)
    end
    return f
end
# Y[:, :, k] = A[:, :, k]·X[:, :, k], each slice's columns split over the Julia threads, BLAS on one thread
function split_mul!(Y, A, X)
    nb = BLAS.get_num_threads(); BLAS.set_num_threads(1)
    try
        cols, ns = size(X, 2), size(Y, 3)
        jobs = [(k, r) for k in 1:ns for r in Iterators.partition(1:cols, cld(cols, max(1, cld(Threads.nthreads(), ns))))]
        Threads.@threads :static for (k, r) in jobs
            mul!(view(Y, :, r, k), view(A, :, :, k), view(X, :, r, k))
        end
    finally
        BLAS.set_num_threads(nb)
    end
    return Y
end
split_mul2!(Y, A, X) = split_mul!(reshape(Y, size(Y)..., 1), reshape(A, size(A)..., 1), reshape(X, size(X)..., 1))
# the slots' products split so: per slot, or concatenated (`_near_concatenated`) one product
split_mul3!(cat) = (Y, A, X) -> cat ? split_mul2!(reshape(Y, size(Y, 1), :), reshape(A, size(A, 1), :), reshape(X, :, size(X, 2))) :
                                      split_mul!(Y, A, X)

names = isempty(ARGS) ? ["paper", "two", "many", "flow"] : ARGS
println(config_line())
for (name, tol, bc) in stage_cases(names)
    dbc = DeviceBoxCode(bc; near_kernels=true)
    be = get_backend(dbc.F)
    fv = randn(dbc.nv, dbc.nleaves); u = similar(fv)
    U = dbc.co ? dbc.C : u
    t = Dict{String,Float64}()
    t["all"] = best(() -> volume_potential!(u, dbc, fv))
    t["zero"] = best(() -> (_zero_gemm_outputs!(dbc); synchronize(be)))
    t["dens"] = best(() -> (dbc.co && _to_coefficients!(U, dbc, fv); _device_volume_densities!(dbc, dbc.co ? U : fv, be); synchronize(be)))
    t["passes"] = best(() -> _device_volume_passes!(dbc; sync=true))
    t["far"] = best(() -> (_device_volume_far!(U, dbc, be); synchronize(be)))
    t["near"] = best(() -> (_device_volume_near!(U, dbc, be); synchronize(be)))
    t["values"] = dbc.co ? best(() -> _to_values!(u, dbc, U)) : 0.0
    cat = _near_concatenated(be, eltype(dbc.F))
    np3 = (Y, A, X) -> _near_products!(Y, A, X, cat)
    f = near_products!(dbc, np3, _gemm!)
    t["prod"] = best(() -> near_products!(dbc, np3, _gemm!))
    t["split"] = best(() -> near_products!(dbc, split_mul3!(cat), split_mul2!))
    hf = 2.0 * dbc.nq^2 * sum(length(nl.tgt) for nl in bc.near)
    @printf("%-6s tol %.0e | leaves %6d nq %4d | all %8.2f ms = zero %6.2f dens %6.2f passes %7.2f far %6.2f near %8.2f values %6.2f | products %8.2f ms, split over threads %8.2f ms | GFlop %6.1f (host %6.1f)\n",
            name, tol, dbc.nleaves, dbc.nq, t["all"], t["zero"], t["dens"], t["passes"], t["far"], t["near"], t["values"],
            t["prod"], t["split"], f / 1e9, hf / 1e9)
    flush(stdout)
end
