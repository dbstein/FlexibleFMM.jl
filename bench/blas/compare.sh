#!/bin/bash
# The BLAS comparison on one machine, one Julia thread a core, under each library named (default: all three):
#   gemm:     bench/method_comparison/gemm_threads.jl, concurrent single-threaded GEMMs at the box code's shapes and
#             one BLAS-threaded product of the same columns;
#   stages:   bench/method_comparison/boxcode_stages.jl, the box code's stages on the planned cases, products by Julia
#             threads (the default) and on the library's threads (FLEXIBLEFMM_PRODUCTS=blas);
#   particle: bench/bench.jl, the particle black box at 10⁶ points, Laplace and Stokes, p = 4 and 6.
# OpenBLAS keeps Julia's default threads (half the hardware threads, as in a plain `julia -t auto` session); MKL and
# AOCL get the cores. MKL and AOCL thread with OpenMP, whose threads spin after a call (200 ms by default under MKL)
# on the cores Julia's threads need: MKL runs with KMP_BLOCKTIME=0 and AOCL with OMP_WAIT_POLICY=PASSIVE unless those
# are set (`none`: the library's own default, logs/omp_defaults_*.log). Each run is cut off after RUNTIME seconds
# (default 1200). The results are in docs/framework.md, "Other BLAS libraries", and the logs in bench/blas/logs.
#   [STEPS="gemm stages particle"] bash bench/blas/compare.sh ["openblas mkl aocl"]
cd "$(dirname "$0")/../.."
JL=${JL:-julia}
LIBS=${1:-"openblas mkl aocl"}
STEPS=" ${STEPS:-gemm stages particle} "
C=$($JL --project=bench/blas -e 'using FlexibleFMM; print(FlexibleFMM._physical_cores())' 2>/dev/null | tail -1)
echo "host $(hostname), cores $C, libraries: $LIBS, steps:$STEPS"
# run LIB [VAR=value ...] -- SCRIPT [arguments]
run() {
    local lib=$1; shift
    local vars=()
    while [ "$1" != "--" ]; do vars+=("$1"); shift; done; shift
    env "${vars[@]}" timeout ${RUNTIME:-1200} $JL --project=bench/blas -t $C bench/blas/run.jl $lib "$@" 2>&1 |
        grep --line-buffered -Ev 'Precompil|✓|dependenc|module: command'
    local s=${PIPESTATUS[0]}
    [ "$s" = 124 ] && echo "--- cut off after ${RUNTIME:-1200} s"
    return 0
}
for lib in $LIBS; do
    base=()
    [ "$lib" != openblas ] && base+=("BLAS_THREADS=$C")
    [ "$lib" = mkl ] && [ "${KMP_BLOCKTIME:-0}" != none ] && base+=("KMP_BLOCKTIME=${KMP_BLOCKTIME:-0}")
    [ "$lib" = aocl ] && [ "${OMP_WAIT_POLICY:-PASSIVE}" != none ] && base+=("OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}")
    echo "=== $lib: ${base[*]}"
    if [[ "$STEPS" == *" gemm "* ]]; then
        echo "=== $lib: GEMMs"
        run $lib "${base[@]}" -- bench/method_comparison/gemm_threads.jl
    fi
    if [[ "$STEPS" == *" stages "* ]]; then
        echo "=== $lib: box code stages, products by threads"
        run $lib "${base[@]}" -- bench/method_comparison/boxcode_stages.jl
        echo "=== $lib: box code stages, products on the library's threads"
        run $lib "${base[@]}" FLEXIBLEFMM_PRODUCTS=blas -- bench/method_comparison/boxcode_stages.jl
    fi
    if [[ "$STEPS" == *" particle "* ]]; then
        echo "=== $lib: particle black box"
        run $lib "${base[@]}" -- bench/bench.jl dim=3 N=1000000 ppl=800 kernel=laplace,stokes fast=true method=bb:4,bb:6
    fi
done
