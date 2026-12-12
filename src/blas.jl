const _ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"

"""
    use_accelerate(; verbose=false) -> Bool

Forwards BLAS and LAPACK to Apple's Accelerate (macOS 13.4 or later, for its ILP64
interface), with the libraries already loaded (OpenBLAS) kept for what Accelerate
lacks. On an M3 Max its DGEMM is 600 to 700 GFlop/s for one call and about 800 from
twelve threads, against OpenBLAS's 200 and 390; a 3D box-code application is 1.7 to
2.5 times faster (`docs/notes/volume_benchmarks.md`). The switch is for the whole Julia
session, as any `BLAS.lbt_forward` is, so the package never makes it itself. Returns
`false`, changing nothing, where Accelerate's ILP64 interface is not available.
AppleAccelerate.jl forwards the same way but also replaces AbstractFFTs' transforms
with vDSP's, which refuse the 3D transforms of `CubeKernelIndependent{3}`.
"""
function use_accelerate(; verbose::Bool=false)
    Sys.isapple() || return false
    h = Libc.Libdl.dlopen_e(_ACCELERATE)
    h == C_NULL && return false
    Libc.Libdl.dlsym_e(h, "dgemm\$NEWLAPACK\$ILP64") == C_NULL && return false
    BLAS.lbt_forward(_ACCELERATE; clear=false, verbose, suffix_hint="\x1a\$NEWLAPACK")
    BLAS.lbt_forward(_ACCELERATE; clear=false, verbose, suffix_hint="\x1a\$NEWLAPACK\$ILP64")
    return true
end

# whether BLAS's GEMM is Accelerate's (forwarded by `use_accelerate`)
_blas_accelerate() = any(lib -> occursin("Accelerate", lib.libname), BLAS.get_config().loaded_libs)
