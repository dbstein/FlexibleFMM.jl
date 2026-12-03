# The total-degree leaf basis against the tensor basis

    julia -t 12 --project=. bench/volume/compare/total_degree/measure.jl <problem> <case>...

- `<problem>`: `two3`, `paper`, or `many3:<path>` (Gaussians written by `../many3.jl`).
- A case is `tol:q:p[:n]`, where `n` is the total degree (`BoxCode(…; degree=n)`); omit
  it for the tensor basis.
- Each line gives the application time (best of 3), the downward pass and the near field
  alone, and the maximum error relative to `max|u|`.
- Accelerate, 12 threads, the near field's loops on threads (`4ccec0b`).

The logs `many3.log`, `two3.log` and `paper.log` came from:

    measure.jl many3:many3.txt 1e-2:6:4 1e-3:8:6 1e-4:8:6 1e-4:6:6 1e-3:10:6 1e-2:6:4:5 \
        1e-2:7:6:8 1e-3:7:6:8 1e-2:8:6:9 1e-3:8:6:9 1e-2:8:6:10 1e-3:8:6:10 1e-4:8:6:10 \
        1e-2:10:6:12 1e-3:10:6:12 1e-4:8:8:11
    measure.jl two3 1e-3:8:6 1e-4:8:8 1e-5:8:8 1e-3:8:8:10 1e-4:8:8:10 1e-4:8:8:11 \
        1e-3:10:8:12 1e-4:10:10:13
    measure.jl paper 1e-2:10:6 1e-3:8:8 1e-4:8:8 1e-2:10:6:11 1e-2:10:8:12 1e-2:11:10:14

The machine was not quiet: a load of about 9 from other processes. The tensor case
`1e-3:8:6` matched a separate run within 1%.

The result is in `docs/notes/volume_benchmarks.md`.
