# The box code against PVFMM and volumential

The scripts and logs behind `docs/notes/volume_benchmarks.md`. Commands run from the
repository root; the `.sh` scripts write to `$OUT` (default: the current directory).

## Our side

    julia -t 12 --project=. bench/volume/compare/ours.jl <problem> <blas> <case>...
    julia -t 12 --project=. bench/volume/compare/ours2d.jl <blas> <case>...
    julia -t 12 --project=. bench/volume/compare/stages.jl

- `<problem>`: `paper` (PVFMM's `exp(-160|x|²)`), `two3`, `flow3`, `paper2d`, or
  `file:<path>`, Gaussians written by `many3.jl <path> [n [seed]]` (`vol_bench -test 4 -g <path>`).
- `ours_metal.jl <path> <case>...` (`--project=bench/gpu`): the file's Gaussians in Float32,
  the host against the device.
- `total_degree/`: the total-degree leaf basis (`degree`) against the tensor basis (its
  README).
- `<blas>`: `openblas` or `accelerate` (`use_accelerate()`).
- A case is `tol`, or `tol:order:p[:min_level]`; with `p` the cube method's order is
  fixed and `tol` sets only the tree. `ours2d.jl` takes `tol` or `tol:order:level` (a
  uniform tree).

The logs `ours_paper.log` and `ours_paper_grid.log` came from:

    ours.jl paper accelerate 1e-2 1e-3 1e-4 1e-5 1e-6 1e-7 1e-8 1e-9 1e-3:4 1e-3:8 1e-4:8 \
        1e-5:8 1e-5:10 1e-6:10 1e-6:12 1e-7:10 1e-7:12 1e-8:12          # and with openblas
    ours.jl paper accelerate $(for o in 8 10 12 14 16; do for tp in 1e-1:4 1e-1:6 1e-2:4 \
        1e-2:6 1e-3:6 1e-3:8 1e-4:8 1e-4:10 1e-5:10 1e-5:12 1e-6:12 1e-6:14; do \
        echo ${tp%%:*}:$o:${tp##*:}; done; done)

The log `ours2d.log` came from:

    ours2d.jl <blas> 1e-9:4:4 1e-9:4:5 1e-9:4:6 1e-9:4:7 1e-9:4:8 1e-9:6:5 1e-9:6:6 \
        1e-9:8:5 1e-9:8:6 1e-3 1e-5 1e-7 1e-9

on Chebyshev leaf nodes, the default then; `ours2d_legendre.log` from the same cases with
`accelerate` on Gauss–Legendre ones, the default since.

## PVFMM

`vol_bench.cpp` is a driver built as one of PVFMM's examples:

- `-test 1` is `two3`, `-test 2` is `flow3`, and `-test 3` is the papers' Gaussian;
- `-l` is the depth of the uniform starting tree;
- `-tol` is the absolute refinement tolerance (the papers' `ε_tree` times `max|f|`).

It reports the maximum error at each leaf's Chebyshev points with no mean subtracted
(PVFMM's `CheckChebOutput` subtracts it).

    git clone https://github.com/dmalhotra/pvfmm && cd pvfmm && git checkout 610ce2c && git submodule update --init
    cp <repo>/bench/volume/compare/vol_bench.cpp examples/src/
    cat >> examples/CMakeLists.txt <<'EOF'
    add_executable(vol_bench ./src/vol_bench.cpp)
    target_link_libraries(vol_bench PRIVATE pvfmmStatic "${example_DEPS}")
    target_include_directories(vol_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    EOF
    CC=gcc-15 CXX=g++-15 cmake -S . -B build_Apple -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=Apple
    cmake --build build_Apple -j 12 --target vol_bench

Then:

    PVFMM_BUILD=<pvfmm>/build_Apple bench/volume/compare/sweep_paper_pvfmm.sh
    PVFMM_BUILD=<pvfmm>/build_Apple bench/volume/compare/sweep_ours_problems.sh
    PVFMM_BUILD=<pvfmm>/build_Apple bench/volume/compare/sweep_many.sh

The logs `ours_odd.log` and `metal_many.log` came from:

    ours.jl file:many3.txt accelerate 1e-2:7:6 1e-3:7:6 1e-2:9:6 1e-3:9:6 1e-4:9:8
    ours_metal.jl many3.txt 1e-2:6:4 1e-2:6:6 1e-3:6:6 1e-2:8:4 1e-2:8:6 1e-3:8:6 \
        1e-4:8:6 1e-2:10:6 1e-3:10:6 1e-4:6:6

Use Accelerate (`-DBLA_VENDOR=Apple`). With Homebrew's OpenBLAS (`-DBLA_VENDOR=OpenBLAS`),
PVFMM slows down beyond 8 threads. PVFMM writes its precomputed operators to the working
directory, so only a case's first run pays for them.

## volumential

Its macOS environment file, then pyopencl built against the environment's ICD loader (its
docs). On this machine three more steps were needed:

- conda's linker cannot read the current SDK, so use Apple's clang;
- Apple's clang rejects `-fopenmp`, which pytential's build passes, so use a wrapper
  that turns it into `-Xpreprocessor -fopenmp` with conda's `libomp` (`clang_openmp`,
  installed as `<wrapper>/clang` and `<wrapper>/clang++`);
- pyopencl's extension was left with an invalid signature, so its import was killed:
  re-sign it with `codesign -f -s -`.

    git clone https://github.com/xywei/volumential && cd volumential && git checkout e4cf98c
    mamba env create -p <venv> -f .test-conda-env-py3-macos.yml && mamba activate <venv>
    export OCL_ICD_VENDORS=<venv>/etc/OpenCL/vendors CC=<wrapper>/clang CXX=<wrapper>/clang++
    pip install --no-binary pyopencl -e .
    codesign -f -s - <venv>/lib/python3.12/site-packages/pyopencl/_cl*.so

    VENV=<venv> VOLUMENTIAL_DIR=<volumential> bench/volume/compare/sweep_vol.sh

`vol2d.py` is volumential's `scripts/benchmark_laplace_volume.py` with three changes:

- no Linux check;
- peak RSS read in bytes on Darwin;
- the best warm time and the maximum error relative to `max|u|` added.
