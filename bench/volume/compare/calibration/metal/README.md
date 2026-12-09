# The calibration on Metal

    julia --project=bench/gpu -t 12 bench/volume/compare/calibration/metal/sweep3d_metal.jl <problem> bench/volume/compare/logs/many3.txt
    julia bench/volume/compare/calibration/metal/rules3d_metal.jl <host logs> -- <Metal logs>
    julia --project=bench/gpu -t 12 bench/volume/compare/calibration/metal/floor.jl
    julia --project=bench/gpu -t 12 bench/volume/compare/calibration/metal/sweep2d_metal.jl <problem> <ki|sq>
    julia --project=. bench/volume/compare/calibration/metal/rules2d_metal.jl <logs/*2_*_metal.log, decompressed>

The device is reached through the package's Metal extension: `bench/gpu`'s Manifest
must list it (`julia --project=bench/gpu -e 'using Pkg; Pkg.resolve()'`).

- `<problem>`: the densities of `../README.md` (3D: `paper`, `two3`, `multi`,
  `packet`, `flow3`, `many3`) and of `../2d/README.md` (2D: `paper2`, `two2`,
  `multi2`, `packet2`, `flow2`, `many2`).
- `sweep3d_metal.jl`: Float64 plans applied in Float32
  (`DeviceBoxCode(bc, MtlArray; eltype=Float32)`), so below the `6e-5` of a Float32
  plan. The runs `t_ref = c·T`, `c = 10^(k/2)`, `k = 0 … 6`, `T` on half-decades from
  `1e-2` to `1e-6`, `p` the calibrated `p(T)`, orders 5 to 12; each line as
  `../sweep.jl`'s, with the device's error and application (best of at least 3 and
  0.2 s). A `(q, p)` stops after an application over 2 s.
- `rules3d_metal.jl`: the same order rules scored on the host's logs (`../logs`) and
  on the device's, over the same `T` and `p`: the slowdown against each problem's
  fastest run within `T`, the gain over the host's rule, the cases over `T`.
- `floor.jl`: the error at order 8, `p = 8` (and 6, 6) of a Float32 plan and of a
  Float64 plan lowered to Float32, each on the host and on the device.
- `sweep2d_metal.jl`: Float32 plans (`T ≥ 1e-4`), the calibrated parameter, orders 4
  to 16 and `c = 1 … 1000`; `rules2d_metal.jl` scores rules against the host's
  (`s + 4` within 8:16, `c = √10`) and compares the circles with the squares.
- Accelerate, 12 threads, an M3 Max.

The logs: `<problem>_metal.log.gz` from `sweep3d_metal.jl` on e353850, `flow3` also
with the lower peak of the device box code's construction (the commit after it,
which changes no value). Before e353850 the device's buffers leaked: a first sweep
was 6 to 42% slower and its Stokes run was killed at 77 GB; it is not kept. `<problem>_<ki|sq>_metal.log.gz` from `sweep2d_metal.jl` on 9404708,
before the near field was batched by slot. `floor.log` from `floor.jl`.
`anomaly.log`: `../../ours_metal.jl` on the sixty Gaussians at the commit of
`../../logs/metal_many.log` (81f7f9c) and before and after the batching. Gunzip the
sweep logs (`gunzip -k`) before the rules scripts. The machine was not quiet: a
backup process took one to two cores.

The result is in `docs/notes/volume_benchmarks.md`, "The calibration on Metal".
