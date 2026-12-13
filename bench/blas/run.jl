# Runs a bench script under the BLAS named first: openblas (Julia's own), mkl (MKL.jl) or aocl
# (AOCL.jl, AMD's BLIS-based library), loaded before FlexibleFMM and forwarded through
# libblastrampoline for this process only. The rest of the arguments go to the script.
#   julia --project=bench/blas -t N bench/blas/run.jl mkl bench/volume/bench.jl problem=many ...
#   julia --project=bench/blas -t N bench/blas/run.jl aocl bench/method_comparison/gemm_threads.jl
# BLAS_THREADS=n sets the library's threads after loading (default: the library's own default).
which, script = ARGS[1], ARGS[2]
if which == "mkl"
    @eval using MKL
elseif which == "aocl"
    @eval using AOCL
else
    which == "openblas" || error("the BLAS is openblas, mkl or aocl, not $which")
end
using LinearAlgebra
haskey(ENV, "BLAS_THREADS") && BLAS.set_num_threads(parse(Int, ENV["BLAS_THREADS"]))
println("BLAS: ", which, ", ", join((basename(l.libname) for l in BLAS.get_config().loaded_libs), ", "),
        ", threads ", BLAS.get_num_threads())
rest = ARGS[3:end]
append!(empty!(ARGS), rest)
include(abspath(script))
