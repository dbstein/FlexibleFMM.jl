#!/bin/bash
# The particle FMM's matvec on a CPU three ways: the host's (device=cpu), the device code on the CPU backend with its
# self evaluation on Julia threads (device=ka_cpu, the default, `_evaluate_leaves_threads!`), and the same with the
# kernel by tiles through POCL (`FlexibleFMM._CPU_LEAVES[] = false`). 10⁶ points, the black box and the cube at p = 6,
# Laplace and the Stokeslet, uniform and clustered, 400 and 800 points a leaf, Float64, all of the node's threads.
#   OPENBLAS_THREAD_TIMEOUT=4 bash bench/method_comparison/ka_cpu_leaves_matvec.sh
cd "$(dirname "$0")/../.."
J=${JULIA:-julia}
A="dim=3 N=1000000 ppl=400,800 dist=uniform,clustered fast=true method=bb:6,cube:6"
for k in laplace stokes; do
    echo "=== host, $k"
    $J --project=. -t auto bench/bench.jl $A kernel=$k device=cpu 2>&1 | grep "matvec .* ms"
    echo "=== KernelAbstractions, Julia threads, $k"
    $J --project=. -t auto bench/bench.jl $A kernel=$k device=ka_cpu 2>&1 | grep "matvec .* ms"
    echo "=== KernelAbstractions, POCL, $k"
    $J --project=. -t auto -e 'using FlexibleFMM; FlexibleFMM._CPU_LEAVES[] = false; include("bench/bench.jl")' $A kernel=$k device=ka_cpu 2>&1 | grep "matvec .* ms"
done
