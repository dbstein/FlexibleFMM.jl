#!/bin/bash
# boxcode_stages.jl under three settings, all Julia threads (-t auto): the defaults; OPENBLAS_THREAD_TIMEOUT=4;
# that and BLAS on one thread.   bash bench/method_comparison/boxcode_stages.sh
cd "$(dirname "$0")/../.."
JL=${JL:-julia}
run() { $JL --project=. -t auto bench/method_comparison/boxcode_stages.jl 2>&1 | grep -Ev 'Precompil|✓|dependenc|module: command'; }
echo "== defaults"; run
echo "== OPENBLAS_THREAD_TIMEOUT=4"; OPENBLAS_THREAD_TIMEOUT=4 run
echo "== OPENBLAS_THREAD_TIMEOUT=4, BLAS 1 thread"; OPENBLAS_THREAD_TIMEOUT=4 OPENBLAS_NUM_THREADS=1 run
