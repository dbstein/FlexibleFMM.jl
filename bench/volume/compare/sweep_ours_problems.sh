#!/bin/zsh
# PVFMM and ours on FlexibleFMM's two3 (Laplace) and flow3 (Stokes); hand-picked grids for both
# Environment (README.md): PVFMM_BUILD, a PVFMM build with vol_bench; OUT, where logs and PVFMM's
# precomputed operators go (default: the current directory)
H=${0:A:h}; R=${H:h:h:h}; OUT=${OUT:-$PWD}
mkdir -p $OUT/run_ours && cd $OUT/run_ours
for t in 1 2; do
  for mq in "4 8" "6 10" "8 12" "10 14"; do set -- ${=mq}
    for tol in 1e1 1e0 1e-1 1e-2; do
      OMP_NUM_THREADS=12 ${PVFMM_BUILD:?}/examples/vol_bench -test $t -m $1 -q $2 -tol $tol -l 2 -reps 3 2>&1 | grep -a -o 'pvfmm.*' >> $OUT/pvfmm_ours_problems.log
    done
  done
done
cd $R
args=(); for o in 8 10 12 14; do for tp in "1e-2 4" "1e-2 6" "1e-3 6" "1e-3 8" "1e-4 8" "1e-4 10" "1e-5 10"; do set -- ${=tp}; args+=("$1:$o:$2"); done; done
for pr in two3 flow3; do
  julia -t 12 --project=. $H/ours.jl $pr accelerate 1e-2 1e-3 1e-4 1e-6 ${args[@]} >> $OUT/ours_problems.log 2>&1
done
echo done >> $OUT/ours_problems.log
