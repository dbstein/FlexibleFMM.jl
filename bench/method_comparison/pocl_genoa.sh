#!/bin/bash
# The threaded host black box against KernelAbstractions 0.10's CPU backend (POCL) on a Genoa node
# (2x EPYC 9474F, 96 cores, 2 NUMA domains), Float64. BLAS threads = Julia threads on both paths.
#   A: the ccblin013 grid (pocl_grid.sh) at 96 threads, memory interleaved over the sockets, 10^6 points
#   B: 3D at 10^7 points, 96 threads, interleaved
#   C: 3D at 10^6 points, 16 and 48 threads on socket 0 (memory there too)
#   D: BLAS threads 1, 8, 24 against 96 (96 Julia threads): the box code, and two 3D cases
#   E: the box code at 16 and 48 Julia threads on socket 0 (BLAS threads 16 and 24)
# NB=n sets the BLAS threads (default: the Julia threads); A, B, C were rerun with NB=24 after D.
# bash bench/method_comparison/pocl_genoa.sh A|B|C|D|E
cd "$(dirname "$0")/../.."
JL=${JL:-julia}
F='Precompil|✓|dependenc|module: command'
run() {   # threads, numactl options, bench arguments...
  local t=$1 nm=$2; shift 2
  OPENBLAS_NUM_THREADS=${NB:-$t} numactl $nm $JL --project=. -t $t "$@" 2>&1 | grep -Ev "$F"
}
case $1 in
A)
  for ppl in 100 200 400 800; do for dev in cpu ka_cpu; do
    echo "== 3D N=1e6 t=96 ppl=$ppl device=$dev"
    run 96 --interleave=all bench/bench.jl dim=3 N=1000000 ppl=$ppl kernel=laplace,stokes method=bb:6,bb:8 dist=uniform,clustered cores=96 device=$dev
  done; done
  for ppl in 100 200 400; do for dev in cpu ka_cpu; do
    echo "== 2D N=1e6 t=96 ppl=$ppl device=$dev"
    run 96 --interleave=all bench/bench.jl dim=2 N=1000000 ppl=$ppl kernel=laplace method=bb:12 dist=uniform,clustered cores=96 device=$dev
  done; done
  for dev in cpu ka_cpu; do
    echo "== box code t=96 device=$dev"
    run 96 --interleave=all bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=$dev
  done ;;
B)
  for ppl in 400 800; do for dev in cpu ka_cpu; do
    echo "== 3D N=1e7 t=96 ppl=$ppl device=$dev"
    run 96 --interleave=all bench/bench.jl dim=3 N=10000000 ppl=$ppl kernel=laplace,stokes method=bb:6,bb:8 dist=uniform,clustered cores=96 device=$dev
  done; done ;;
C)
  for t in 16 48; do for ppl in 400 800; do for dev in cpu ka_cpu; do
    echo "== 3D N=1e6 t=$t socket 0 ppl=$ppl device=$dev"
    run $t "--cpunodebind=0 --membind=0" bench/bench.jl dim=3 N=1000000 ppl=$ppl kernel=laplace,stokes method=bb:6,bb:8 dist=uniform,clustered cores=$t device=$dev
  done; done; done ;;
D)
  for nb in 1 8 24 96; do for dev in cpu ka_cpu; do
    echo "== box code t=96 BLAS=$nb device=$dev"
    NB=$nb run 96 --interleave=all bench/volume/bench.jl problem=paper,two,many tol=1e-4 plan=rule device=$dev
    echo "== 3D N=1e6 t=96 BLAS=$nb device=$dev"
    NB=$nb run 96 --interleave=all bench/bench.jl dim=3 N=1000000 ppl=800 kernel=laplace,stokes method=bb:6,bb:8 dist=clustered cores=96 device=$dev
  done; done ;;
E)
  for t in 16 48; do for dev in cpu ka_cpu; do
    echo "== box code t=$t socket 0 BLAS=$(( t < 24 ? t : 24 )) device=$dev"
    NB=$(( t < 24 ? t : 24 )) run $t "--cpunodebind=0 --membind=0" bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=$dev
  done; done ;;
esac
echo "exit"
