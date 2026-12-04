# The tolerance in 2D: order and the refinement constant

    julia -t 12 --project=. bench/volume/compare/calibration/2d/sweep2d.jl <problem> <ki|sq> [<qs>]
    julia --project=. bench/volume/compare/calibration/2d/rules2d.jl <ki|sq> <c> logs/*.log
    julia --project=. bench/volume/compare/calibration/2d/qrule2d.jl <ki|sq> logs/*.log
    julia -t 12 --project=. bench/volume/compare/calibration/2d/verify2d.jl <problem> <ki|sq> <c>
    julia -t 12 --project=. bench/volume/compare/calibration/2d/ordertable.jl <c>

- `<problem>`: `paper2` (the papers' Gaussian), `two2` (widths 0.06 and 0.03),
  `multi2` (widths 0.09 and 0.008), `packet2` (a Gaussian wave packet), `flow2`
  (the tests' two-Gaussian Stokes flow) or `many2` (sixty Gaussians, widths 0.005 to
  0.04). `ki` is `KernelIndependent`, `sq` `SquareKernelIndependent`.
- `sweep2d.jl`: for `T` on half-decades from `1e-2` to `1e-12`, the method's parameter
  calibrated for `T` and one step either side, the refinement's tolerance `c·T` for
  `c = 10^(k/2)`, `k = 0 … 6`, and every order in `<qs>` (default `4:16`). Each
  (order, parameter) runs coarse to fine and stops after an application over 2 s or
  at more than 3e7 unknowns. Each line gives the leaves and unknowns, the error over
  all nodes relative to `scale` and to `max|u|`, one application (best of at least 3
  and 0.2 s) and the build.
- `rules2d.jl`: (1) per `T` and `c`, the best single order over the problems, its
  worst and geometric-mean slowdown against each problem's fastest run within `T`,
  and the problems over `T` at some order; (2) the old order rule with a constant
  `c`; (3) the parameter one step either side, at the old rule and `c`.
- `qrule2d.jl`: smooth order rules at `c = 1` and `√10`, and a list of candidates,
  against the old plan (old rule, `c = 1`).
- `verify2d.jl`: per `T` on decades, the old plan against the new (`s + 4` within
  8:16, `c`), alternating, best of 5.
- `ordertable.jl`: the order table of `docs/boxcode.md`.
- The scripts undo `BoxCode`'s own factor (`_refinement_slack`), so `c·T` is the
  refinement's tolerance on either side of the change; the old order rule is written
  out (`old_order`).
- Accelerate, 12 threads.

The logs: `<problem>_<ki|sq>.log.gz` from `sweep2d.jl` (gzipped: `gunzip -k` them
before `rules2d.jl` and `qrule2d.jl`), `verify_<ki|sq>.log` from
`verify2d.jl … 3.1623` on each problem and `ordertable.log` from `ordertable.jl` at 1
and 3.1623, all before the change (the sweep with the workspace fix of the same
change). The machine was not quiet: a backup process took one to two cores
throughout, and the test suite ran for 5 minutes during the sweep of `ki`.

The result is in `docs/notes/volume_benchmarks.md`, "The refinement constant and the
order in 2D".
