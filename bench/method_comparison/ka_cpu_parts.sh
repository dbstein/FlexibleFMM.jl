#!/bin/bash
# ka_cpu_parts.jl on the Genoa node: 96 Julia threads, memory interleaved, BLAS threads NB (default 24).
# bash bench/method_comparison/ka_cpu_parts.sh [case ...]   (case: KERN:P:DIST:PPL, e.g. laplace:6:uniform:800)
cd "$(dirname "$0")/../.."
JL=${JL:-julia}
cases=${@:-laplace:6:uniform:800 laplace:6:clustered:400 stokes:6:uniform:400 stokes:8:clustered:800}
for c in $cases; do
  IFS=: read k p d ppl <<< "$c"
  echo "== $c BLAS ${NB:-24}"
  KERN=$k P=$p DIST=$d PPL=$ppl OPENBLAS_NUM_THREADS=${NB:-24} numactl --interleave=all $JL --project=. -t 96 \
    bench/method_comparison/ka_cpu_parts.jl 2>&1 | grep -Ev 'Precompil|✓|dependenc|module: command'
done
