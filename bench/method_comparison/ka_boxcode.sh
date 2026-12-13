#!/bin/bash
# The host box code against the device box code on KernelAbstractions' CPU backend (POCL), on one machine, all
# cores, memory interleaved over the sockets, OPENBLAS_THREAD_TIMEOUT=4:
#   A: bench/volume/bench.jl on the rule's plans (paper, two, many at tol 1e-4 and 1e-6), the host, then the
#      device box code with each BLAS thread count in NBS (the host's applications hold BLAS at one thread);
#   B: the stages of the planned cases (paper 1e-3, two, many and flow at 1e-5), the host's
#      (boxcode_stages.jl) and the device box code's (ka_boxcode_stages.jl, BLAS threads NB).
#   NBS="24 96" NB=24 bash bench/method_comparison/ka_boxcode.sh [A] [B]
cd "$(dirname "$0")/../.."
JL=${JL:-julia}
C=$($JL --project=. -e 'using FlexibleFMM; print(FlexibleFMM._physical_cores())' 2>/dev/null | tail -1)
NM=$(command -v numactl >/dev/null && echo "numactl --interleave=all" || echo "")
F='Precompil|✓|dependenc|module: command'
STEPS=" ${*:-A B} "
echo "host $(hostname), cores $C, $NM"
run() {   # BLAS threads, script and arguments
    local nb=$1; shift
    OPENBLAS_THREAD_TIMEOUT=4 OPENBLAS_NUM_THREADS=$nb $NM $JL --project=. -t $C "$@" 2>&1 | grep --line-buffered -Ev "$F"
}
if [[ "$STEPS" == *" A "* ]]; then
    echo "== A: host"
    run $C bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=cpu
    for nb in ${NBS:-$C}; do
        echo "== A: KernelAbstractions, BLAS threads $nb"
        run $nb bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=ka_cpu
    done
fi
if [[ "$STEPS" == *" B "* ]]; then
    echo "== B: host stages"
    MODE=stages run $C bench/method_comparison/boxcode_stages.jl
    echo "== B: KernelAbstractions stages, BLAS threads ${NB:-$C}"
    run ${NB:-$C} bench/method_comparison/ka_boxcode_stages.jl
fi
