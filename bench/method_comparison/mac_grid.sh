#!/bin/zsh
# the threaded host black box against KernelAbstractions' CPU backend, 12 threads each (the performance cores), M3 Max:
# version 0.9 (no local-memory tiles) in this project's environment, and 0.10 (POCL) in $KA10, an environment with
# KernelAbstractions 0.10 (Metal.jl 1.12.1 or later requires it) and FlexibleFMM developed from this checkout
cd "$(dirname "$0")/../.."
: ${KA10:?set KA10 to an environment with KernelAbstractions 0.10}
F='Precompil|✓|dependenc'
for ppl in 100 200 400 800; do
  for env dev in . cpu . ka_cpu $KA10 ka_cpu; do
    echo "== 3D ppl=$ppl device=$dev env=$env"
    julia --project=$env -t 12 bench/bench.jl dim=3 N=1000000 ppl=$ppl kernel=laplace,stokes method=bb:6,bb:8 dist=uniform,clustered cores=12 device=$dev 2>&1 | grep -Ev "$F"
  done
done
for ppl in 100 200 400 800; do
  for env dev in . cpu . ka_cpu $KA10 ka_cpu; do
    echo "== 2D ppl=$ppl device=$dev env=$env"
    julia --project=$env -t 12 bench/bench.jl dim=2 N=1000000 ppl=$ppl kernel=laplace method=bb:12 dist=uniform,clustered cores=12 device=$dev 2>&1 | grep -Ev "$F"
  done
done
for env dev in . cpu . ka_cpu $KA10 ka_cpu; do
  echo "== box code device=$dev env=$env"
  julia --project=$env -t 12 bench/volume/bench.jl problem=paper,two,many tol=1e-4,1e-6 plan=rule device=$dev 2>&1 | grep -Ev "$F"
done
echo "exit"
