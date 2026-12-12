#!/bin/bash
# a copy of a commit's code (BASE, default 416c375) in the node's /tmp, with this checkout's manifest and
# ka_cpu_parts.jl/.sh, to time the baseline while the checkout changes: bash ka_cpu_base.sh [case ...]
R=/mnt/home/dstein/repos/FlexibleFMM.jl
B=/tmp/claude-ffmm-base
rm -rf $B && mkdir -p $B && git -C $R archive ${BASE:-416c375} | tar -x -C $B
cp $R/Manifest.toml $B/ && cp $R/bench/method_comparison/ka_cpu_parts.{jl,sh} $B/bench/method_comparison/
bash $B/bench/method_comparison/ka_cpu_parts.sh "$@"
