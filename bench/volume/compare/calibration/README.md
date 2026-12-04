# The tolerance in 3D: order, `p` and the refinement constant

    julia -t 12 --project=. bench/volume/compare/calibration/sweep.jl <problem> <many3.txt> <qs> [<ps>] [<ks>]
    julia -t 12 --project=. bench/volume/compare/calibration/sweep_fill.jl <problem> <many3.txt> <log>,<log>,…
    julia bench/volume/compare/calibration/rules.jl logs/*.log
    julia bench/volume/compare/calibration/qrule.jl logs/*.log
    julia -t 12 --project=. bench/volume/compare/calibration/verify.jl <problem> <many3.txt> <c>

- `<problem>`: `paper` (the papers' Gaussian), `two3` (our two Gaussians), `multi` (widths
  0.09 and 0.008), `packet` (a Gaussian wave packet), `flow3` (the two-Gaussian Stokes
  flow) or `many3` (the Gaussians of `<many3.txt>`, written by `../many3.jl`; the argument
  is read for every problem).
- `sweep.jl`: every order in `<qs>` (e.g. `5:12`), every `p` in `<ps>` (default `4:2:12`),
  and the refinement's tolerance `t_ref = 10^(-k/2)` for `k` in `<ks>` (default `2:18`,
  so `1e-1` … `1e-9`). For each `(q, p)` only the values within `[floor(p)/4, floor(p)·1e6]`
  are run, `floor(p)` being the far field's calibrated floor. A `(q, p)` stops when its
  tree grew by more than 10% over two steps while the error fell by less than half, or
  when an application takes more than 6 s.
- `sweep_fill.jl`: the runs the rules below need (`t_ref = c·T` with `p` the calibrated
  `p(T)`) that the given logs do not hold.
- Each line gives the leaves and unknowns, the error over all nodes relative to `scale`
  and to `max|u|`, one application (best of 3) and the build.
- `rules.jl`: for each `T` on half-decades from `1e-2` to `1e-8` and `c` in 1, 3.16, 10,
  31.6, 100, 316, 1000, the best order with `t_ref = c·T`. A rule is feasible when the
  error is at most `T` on every problem; the line also gives its worst and
  geometric-mean slowdown against each problem's fastest run within `T`, and the
  problems that go over `T` at some order.
- `qrule.jl`: smooth order rules `q = clamp(round(a + b·log₁₀(1/T)), lo, 12)` at a fixed
  `c`, and their speedup over the current rule.
- `verify.jl`: per `T` in `1e-2` … `1e-8`, the plan at `c = 1` and at `c`, with the same
  order and `p`, alternating (best of 5).
- The scripts undo `BoxCode`'s own factor (`_refinement_slack`), so `t_ref` is the
  refinement's tolerance on either side of the change.
- Accelerate, 12 threads.

The logs: `<problem>.log` came from `sweep.jl <problem> many3.txt 5:12`. `<problem>_fill.log`
came from `sweep_fill.jl` on that log; `flow3` and `many3` were cut short there and resumed
into `_fill2.log`, with the limits now in the script (orders ≤ 6 only down to `1e-4`,
applications to 3 s). `verify.log` came from `verify.jl … 10` on each problem, run on
`faab947`, before the change. The machine was not quiet: a backup process took one to two
cores throughout.

The result is in `docs/notes/volume_benchmarks.md`, "The refinement constant in 3D".
