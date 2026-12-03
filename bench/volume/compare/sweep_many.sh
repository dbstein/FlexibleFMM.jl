#!/bin/zsh
# PVFMM and ours on the 60 Gaussians of many3.jl (Laplace); hand-picked grids for both, each run
# stopped after 300 s (a tree that runs away at a low order and a small tolerance)
# Environment (README.md): PVFMM_BUILD, a PVFMM build with vol_bench; OUT, where logs and PVFMM's
# precomputed operators go (default: the current directory)
H=${0:A:h}; R=${H:h:h:h}; OUT=${OUT:-$PWD}
cap() { perl -e 'alarm 300; exec @ARGV' "$@" }
julia $H/many3.jl $OUT/many3.txt
mkdir -p $OUT/run_ours && cd $OUT/run_ours
for mq in "6 8" "6 10" "8 10" "8 12" "10 12" "10 14"; do set -- ${=mq}
  for tol in 1e3 3e2 1e2 3e1 1e1 1e0 1e-1; do
    OMP_NUM_THREADS=12 cap ${PVFMM_BUILD:?}/examples/vol_bench -test 4 -g $OUT/many3.txt -m $1 -q $2 -tol $tol -l 2 -reps 3 2>&1 | grep -a -o 'pvfmm.*' >> $OUT/pvfmm_many.log
  done
done
cd $R
args=(); for tp in "1e-2 4" "1e-2 6" "1e-3 6" "1e-4 6"; do set -- ${=tp}; args+=("$1:6:$2"); done
for o in 8 10 12 14; do for tp in "1e-2 4" "1e-2 6" "1e-3 6" "1e-3 8" "1e-4 8" "1e-4 10" "1e-5 10"; do set -- ${=tp}; args+=("$1:$o:$2"); done; done
for a in ${args[@]}; do
  cap julia -t 12 --project=. $H/ours.jl file:$OUT/many3.txt accelerate $a 2>&1 | grep -a '^ours' >> $OUT/ours_many.log
done
echo done >> $OUT/ours_many.log
