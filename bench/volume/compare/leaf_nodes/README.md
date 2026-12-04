# Gauss–Legendre leaf nodes against Chebyshev ones

    julia -t 12 --project=. bench/volume/compare/leaf_nodes/measure.jl <problem> <nodes> <case>...

- `<problem>`: `two3`, `paper`, or `many3:<path>` (Gaussians written by `../many3.jl`).
- `<nodes>`: `legendre`, `chebyshev`, or `chebyshev,legendre` (each case on both, one
  after the other, so that a change in the machine's load falls on both alike).
- A case is `tol:q:p[:n]`, where `n` is the total degree (`BoxCode(…; degree=n)`); omit
  it for the tensor basis.
- Each line gives the application time (best of 3), the downward pass and the near field
  alone, and the maximum error relative to `max|u|`.
- Accelerate, 12 threads.

The logs `many3.log`, `two3.log` and `paper.log` came from:

    measure.jl many3:many3.txt chebyshev,legendre 1e-2:6:4 1.5e-2:6:4 2e-2:6:4 1e-3:8:6 \
        1.5e-3:8:6 2e-3:8:6 3e-3:8:6 1e-4:8:6 1e-4:6:6 1e-3:10:6 1e-2:6:4:5 1e-2:7:6:8 \
        1e-3:7:6:8 1e-2:8:6:9 1e-3:8:6:9 1e-2:8:6:10 1e-3:8:6:10 2e-3:8:6:10 3e-3:8:6:10 \
        1e-4:8:6:10 1e-2:10:6:12 1e-3:10:6:12 1e-4:8:8:11
    measure.jl two3 chebyshev,legendre 1e-3:8:6 1e-4:8:8 1e-5:8:8 1e-3:8:8:10 1e-4:8:8:10 \
        1e-4:8:8:11 1e-3:10:8:12 1e-4:10:10:13
    measure.jl paper chebyshev,legendre 1e-2:10:6 1e-3:8:8 3e-3:8:8 1e-2:8:8 3e-2:8:8 \
        1e-4:8:8 1e-2:10:6:11 1e-2:10:8:12 1e-2:11:10:14

The machine was not quiet: a load of about 9 from other processes. A first run that
took all the Chebyshev cases and then all the Gauss–Legendre ones gave the latter
downward passes 5 to 25% slower on the same trees, which the order of the runs
explains; hence the alternation.

The result is in `docs/notes/volume_benchmarks.md`.
