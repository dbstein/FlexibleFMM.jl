#!/bin/zsh
# PVFMM (Accelerate) on the papers' Gaussian, eps_tree of the papers times max|f| = 960 (today's tol is
# absolute, the papers' relative to max|f|): TOMS Table IV rows on 1 thread and on 12, a decade either side
# on 12; CiCP Table 7's (m, q) pairs on 12 threads over a range of eps_tree
# Environment (README.md): PVFMM_BUILD, a PVFMM build with vol_bench; OUT, where logs and PVFMM's
# precomputed operators go (default: the current directory)
H=${0:A:h}; R=${H:h:h:h}; OUT=${OUT:-$PWD}
mkdir -p $OUT/run_paper && cd $OUT/run_paper
run() { OMP_NUM_THREADS=$1 ${PVFMM_BUILD:?}/examples/vol_bench -test 3 -m $2 -q $3 -tol $4 -l 1 -reps 5 2>&1 | grep -a -o 'pvfmm.*' | sed "s/^/$5 /" >> $OUT/pvfmm_paper2.log; }
for row in "2 4 1.0e-1" "4 6 4.0e-3" "6 9 4.2e-4" "8 12 1.7e-5" "10 14 1.0e-6"; do
  set -- ${=row}; m=$1; q=$2; e=$3
  run 1 $m $q $(( e * 960 )) TOMS1
  for s in 0.1 1 10; do run 12 $m $q $(( e * 960 * s )) TOMS12; done
done
for row in "4 8 1e-3 1e-4 1e-5 1e-6" "6 10 1e-4 1e-5 1e-6 1e-7" "10 13 1e-6 1e-7 1e-8 1e-9" \
           "14 15 1e-8 1e-9 1e-10 1e-11" "18 17 1e-9 1e-10 1e-11 1e-12"; do
  set -- ${=row}; m=$1; q=$2; shift 2
  for e in $@; do run 12 $m $q $(( e * 960 )) CICP12; done
done
echo done >> $OUT/pvfmm_paper2.log
