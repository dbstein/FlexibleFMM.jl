#!/bin/zsh
# Environment (README.md): VENV, volumential's conda environment; VOLUMENTIAL_DIR, its checkout;
# OUT, where the log and the table cache go (default: the current directory)
H=${0:A:h}; OUT=${OUT:-$PWD}; P=${VENV:?}
mkdir -p $OUT/vcache && cd $OUT
eval "$(mamba shell hook -s zsh 2>/dev/null)" 2>/dev/null; mamba activate $P
export OCL_ICD_VENDORS=$P/etc/OpenCL/vendors PYOPENCL_CTX='portable:0' POCL_MAX_PTHREAD_COUNT=12 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
run() { python $H/vol2d.py --cache vcache/table.sqlite "$@" 2>> vol_sweep.err | grep '^{' >> vol_sweep.jsonl; }
for l in 4 5 6 7 8; do run --geometry uniform --level $l; done
for l in 4 5 6 7; do run --geometry graded --level $l; done
for q in 6 8; do for l in 5 6; do run --geometry uniform --level $l --q-order $q --fmm-order 16; done; done
echo done >> vol_sweep.jsonl
