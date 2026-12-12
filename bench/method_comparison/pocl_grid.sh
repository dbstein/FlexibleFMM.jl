#!/bin/bash
# the threaded host black box against KernelAbstractions 0.10's CPU backend (POCL), 16 threads each, ccblin013
cd "$(dirname "$0")/../.."
J="julia --project=. -t 16"
F='Precompil|✓|dependenc'
for ppl in 100 200 400 800; do
  for dev in cpu ka_cpu; do
    echo "== 3D ppl=$ppl device=$dev"
    $J bench/bench.jl dim=3 N=1000000 ppl=$ppl kernel=laplace,stokes method=bb:6,bb:8 dist=uniform,clustered cores=16 device=$dev 2>&1 | grep -Ev "$F"
  done
done
for ppl in 100 200 400; do
  for dev in cpu ka_cpu; do
    echo "== 2D ppl=$ppl device=$dev"
    $J bench/bench.jl dim=2 N=1000000 ppl=$ppl kernel=laplace method=bb:12 dist=uniform,clustered cores=16 device=$dev 2>&1 | grep -Ev "$F"
  done
done
for dev in cpu ka_cpu; do
  echo "== box code device=$dev"
  $J bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=$dev 2>&1 | grep -Ev "$F"
done
echo "exit"
