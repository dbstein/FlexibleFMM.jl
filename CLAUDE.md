# FlexibleFMM

## Testing

Follow the julia-tests skill, with these differences.

- **Budget:** 560 s (9 min 20 s), set in the first comment of `test/runtests.jl`. Pass it to
  the clean run: `clean_test --budget 560`.
- **Run the extended tests of what you change.** The main suite checks a smoke set only, so
  these paths are not covered at commit:
  - device code (`src/device*.jl`, `src/tree/device_builder.jl`, `src/volume/device_*.jl`):
    `test/extended/device_*.jl`;
  - the calibration and its stage timers (`src/volume/calibrate.jl`):
    `test/extended/boxcode_calibration*.jl`;
  - the planner's error model and choices (`src/volume/plan.jl`):
    `test/extended/boxcode_error_model*.jl` and `boxcode_planner*.jl`;
  - the black box's operators (`src/operators/bbfmm.jl`): `test/extended/3d_bb_stokes_extensions.jl`
    (its Stokeslet with one extension, the non-square translations).
- **Threads:** all cores. The threaded paths are compared with the serial ones, bitwise.
  - On macOS, a full run at 12+2 threads once crashed with heap corruption (the old suite,
    December 2026).
  - If it recurs, rerun with `clean_test -t 1` and report the crash.
- **The device on the CPU:** KernelAbstractions 0.10's CPU backend is POCL. Kernels that call
  C Bessel functions (Yukawa 2D, Helmholtz 2D) cannot compile there, so they are not tested on
  the device.
- **Known broken:** the device M2L's low-rank workspace (`Zc` in `_device_m2l!`), marked
  `@test_broken` in `test/extended/device_passes.jl`.
