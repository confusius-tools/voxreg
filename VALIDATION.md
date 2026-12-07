# Validation and known limits

This file states what the test suite and benchmarks establish today, and what
they do not. Measurements and their hosts are in [PERFORMANCE.md](PERFORMANCE.md);
the protocol is in [BENCHMARK.md](BENCHMARK.md).

## Checks

```bash
uv run pytest
uv run prek run --all-files
```

The shared device fixture collects CPU and CUDA cases on every host; CUDA cases
skip without a device. To enable the CUDA Actions job, set the repository
variable `CUDA_RUNNER` to the label of a Linux x64 runner with a compatible NVIDIA
driver. On pushes to main, release tags and manual runs, the job executes a CUDA
kernel before running the CUDA cases and CPU comparisons; without a configured
runner the job is skipped.

## What the suite covers

- **Geometry.** Unequal, oblique, cropped, strided and reversed grids, large world
  origins, every VoxelData length unit, mixed-unit fixed/moving/mask grids, native
  output geometry, input immutability and invalid or mismatched unit metadata.
- **Interpolation.** Public `register` and `resample` against independent SciPy
  `map_coordinates` (linear, nearest, and cubic with `mode="mirror"`) and native
  SimpleITK B-spline samples in 2D/3D: short and singleton axes, float16/32/64
  and integer intensities, large DC contrast, exact knots, integer half ties,
  overshoot and range failures, chunk boundaries, and shared or per-frame matrix
  and dense-field pulls. Nearest-neighbour ties pick the even index in
  registration outputs, replays and on both devices.
- **Linear models.** Known rigid/affine/translation recovery on anisotropic
  grids, rotation conventions and pivots, staged handoff, initialization once per
  pipeline, failure isolation, reference preservation and batch compaction.
- **SyN.** Nonlinear truth recovery, field composition, inverse residuals,
  Jacobians, float32 fitting with float64 finalization, chunked exports, an
  inverse/forward world round trip on distinct grids, and rejection of axes
  that pinned boundaries cannot deform.
- **Pyramids.** Anisotropic/sheared/reversed physical smoothing against
  independent convolution, field interpolation in mm, per-level counts and
  statuses, batching and native-grid output resampling.
- **Masks.** ITK physical-cell rounding against a world-cell oracle, masked global
  and local NCC, both SyN halfway pulls, per-frame motion masks and empty ROIs.
- **Metrics.** Mattes MI against ITK and an independent histogram oracle,
  including moving-side finite differences; global and local NCC against naive
  references, including float32 local NCC under large intensity offsets.
- **Intensity conditioning.** log1p/power transforms and winsorization against
  independent NumPy calculations, across NCC/MI, every model, staged pyramids,
  masks, signed inputs, zeros, overflow and low contrast; native moments and output
  resampling stay untouched.
- **Convergence.** The window monitor against native ITK outputs
  ([oracle](tests/data/itk_convergence_oracle/README.md)), independent frames,
  pre-update stopping and fixed-budget controls.
- **Devices.** `device="auto"` against explicit devices, unavailable CUDA rejection
  and propagation of CUDA runtime/OOM errors without CPU retry.
- **Lazy execution.** Eager agreement for all models, staged pyramids, masks,
  seeds and intensity options; deferred reads; one fit per source task across
  images, maps and diagnostics; synchronous, threaded, multiprocessing and
  distributed schedulers; DataTree Zarr round trips that keep output dtypes;
  bounded live source volumes during incremental writes; cumulative progress
  counts; and graph sizes that do not grow with per-frame maps.

## Tolerances

Batch comparisons of float32 fits allow a maximum physical pull difference of
0.01 minimum-spacing voxels over the full grid. This is a reproducibility
tolerance, not an accuracy threshold: float32 NCC rounding can select different
nearly tied best iterations, and CUDA kernels round differently for different
batch sizes. Reference transforms remain exact across batch sizes; failed-frame
exports allow only float64 finalization roundoff (1e-12 in matrix entries or mm).
Registered intensities use a per-frame relative RMS difference below 1e-5.

## Acceptance

[BENCHMARK.md](BENCHMARK.md) defines the measurement boundaries:

- Registration: worst fitted-frame physical pull RMS **≤ 0.30 minimum-spacing
  voxels** against analytic truth over the full grid, for every model.
- Resampling: worst-frame relative intensity RMSE **< 1e-5** against independent
  float64 SciPy interpolation, with physical support checks.
- Timing: five complete calls, first included. Separate memory and accuracy
  workers use identical inputs and the same effective backend batching.

Analytic truth defines acceptance, not agreement between backends. Passing unit
tests or improving NCC does not establish correct correspondence.

## Current benchmark status

The fixed-200 run at `9107b0e` passes every voxreg registration and resampling
case on CPU and CUDA, including 3D SyN pairs and 100-frame recordings (worst
0.232 voxels); FireANTs 3D SyN fails (0.304–0.362). The lazy 1/4 GiB rigid
registration and known-map resampling sweeps pass every frame (registration
worst 0.0154 voxels; resampling relative RMSE below 2.52e-8) with zero support
mismatches. See [PERFORMANCE.md](PERFORMANCE.md#coruscant-fixed-200-run).
Later float32-roundoff changes have not been rerun through the full matrix.

On CPU diagnostics of the frozen 3D pair (rate 0.1, no early stopping), SyN truth
RMS falls from 0.508 at identity to 0.400 at 25 updates, 0.306 at 100 and 0.184
at 300, with the best state at the last update: 100 updates is under-converged,
which is why the benchmark uses 200. Rates 0.2/0.4/0.8 gave mixed results across
held-out seeds, spacing and obliquity, and 0.8 raised the inverse residual from
about 0.010 to 0.124 voxels; the default rate was not changed.

## Real-data comparisons (historical)

These October–November 2026 checks used earlier engines and settings (including
the removed dB fitting option). They are diagnostics, not qualification, and the
comparator output is a reference, not truth.

- **Same-subject slice pair (rat75 slice 32).** At the 100-update default, voxreg
  under-captured the between-session shift (common-domain NCC² 0.55/0.64 for
  rigid/affine versus ConfUSIus 0.80/0.84). At 400 updates both libraries were
  similar (0.83/0.87). Real-pair budgets remain unqualified.
- **Motion correction (120 frames).** Median NCC² matched ConfUSIus (0.961), and
  batched voxreg was several times faster than per-frame calls. On the paper
  Figure 2 window (frames 220–339), restricting the brain ROI to voxels supported
  in every frame gave mean DVARS of 191.67 raw, 154.26 voxreg and 154.94
  ConfUSIus. Smaller DVARS alone does not demonstrate better registration.
- **Slice-to-atlas.** Every voxreg variant differed from ConfUSIus by about 6–8
  native pixels RMS while CPU/CUDA results agreed. ConfUSIus replicates the slice
  into a thin slab with zero through-plane gradient, keeping the manual plane
  depth and tilt; voxreg can move the plane. Agreement with ConfUSIus cannot
  validate plane refinement, and atlas registration remains unqualified. Long
  atlas runs improved the metric while the template left about 80% of the field
  of view: report coverage with any objective.
- **Comparator caveats.** With a matrix seed, ConfUSIus 0.8.0 optimizes an ITK
  `AffineTransform` even for `transform_type="rigid"`. FireANTs' 3D `Image`
  rejects single-slice volumes.

## Limits

- Positive sampled Jacobians do not prove global invertibility; sampled inverses
  have nonzero residuals, reported in diagnostics.
- On synthetic SyN, about 0.25-voxel RMS can coexist with about 1-voxel maximum
  errors in weakly textured foreground, where CPU/CUDA differences also
  concentrate. RMS gates and visual alignment do not bound local error.
- Float32 fitting loses precision that double export cannot recover.
- Mattes MI uses full native min/max ranges, unlike ITK's mask- or
  sample-dependent ranges. Outliers, sparse ROIs and overly fine bins can lead to
  misleading estimates. CUDA histogram reductions can differ at floating-point
  roundoff scale. MI convergence thresholds and performance need real-data
  qualification.
- Initialization, overlap and budgets affect capture. The default convergence
  threshold was calibrated on rigid slices only. Benchmarks disable native
  metric-convergence stopping on every backend.
- Pyramid schedules are explicit, without a qualified automatic preset. Coarse
  striding can omit trailing samples; small axes retain at least two samples,
  and SyN rejects levels where an axis has exactly two. Coarse field boundaries
  are fixed, and residuals outside their support are zero.
- Masks gate metric samples without altering interpolation or smoothing; ROI
  boundary values can include neighbouring intensities. Small ROIs can vanish at
  coarse levels. Soft masks and stage-specific ROIs are not implemented.
- Eager batching does not bound full CPU inputs/outputs or optional dense exports.
  Lazy execution bounds fitting tasks, but complete-volume working state,
  storage blocks and scheduler prefetch must fit worker memory. Larger-than-RAM,
  multi-GPU and multi-host execution are unqualified.
- Synthetic results do not establish anatomical accuracy.
