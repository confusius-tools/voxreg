# Validation and known limits

What the test suite and benchmarks establish today, and what they do not.
Measurements are in [PERFORMANCE.md](PERFORMANCE.md) and the protocol in
[BENCHMARK.md](BENCHMARK.md).

## Checks

```bash
just test
just pre-commit
```

CPU and CUDA cases are collected on every host; CUDA cases skip without a
device. The CUDA Actions job runs when the repository variable `CUDA_RUNNER`
names a Linux x64 runner with an NVIDIA driver.

## What the suite covers

- **Geometry.** Unequal, oblique, cropped, strided and reversed grids, large
  origins, every length unit, mixed-unit inputs and input immutability.
- **Interpolation.** `register` and `resample` against SciPy `map_coordinates`
  (linear, nearest, cubic with `mode="mirror"`) and SimpleITK B-spline samples:
  short and singleton axes, float and integer dtypes, large DC contrast, ties,
  overshoot, chunk boundaries and per-frame transforms, on both devices.
- **Transforms.** `BSpline` evaluation against SimpleITK's `BSplineTransform`
  inside and outside its domain; composites, inverses and subtree round trips.
- **Linear models.** Known recovery on anisotropic grids, rotation conventions
  and pivots, staged handoff, failure isolation and batch compaction.
- **SyN and B-spline.** Nonlinear truth recovery, exported transforms reproducing
  the fitted images, inverse residuals, Jacobian guards, pyramids, MI and
  lazy/eager agreement. SyN also covers float64 finalization, chunked exports and
  axes that pinned boundaries cannot deform.
- **Metrics.** Mattes MI against ITK and a histogram oracle, including moving-side
  finite differences; global and local NCC against naive references; local NCC
  recovering rigid and B-spline truth under a depth gain that misleads global NCC.
- **Pyramids, masks and preprocessing.** Physical smoothing against independent
  convolution, ITK cell rounding, masked NCC on both SyN halfway pulls, and
  log1p/power/winsorization against NumPy across models and stages.
- **Convergence.** The window monitor against native ITK outputs
  ([oracle](tests/data/itk_convergence_oracle/README.md)).
- **Devices and lazy execution.** `device="auto"`, CUDA error propagation, eager
  agreement for every model and option, one fit per task across outputs, every
  Dask scheduler, Zarr round trips and bounded live volumes during writes.

## Tolerances

Batch comparisons of float32 fits allow a maximum pull difference of 0.01
minimum-spacing voxels: float32 NCC rounding can select different nearly tied
best iterations, and CUDA kernels round differently per batch size. This is a
reproducibility tolerance, not accuracy. Reference frames stay exact; registered
intensities differ by a relative RMS below 1e-5.

## Acceptance

- Registration: worst fitted-frame physical pull RMS **≤ 0.30 minimum-spacing
  voxels** against analytic truth over the full grid.
- Resampling: worst-frame relative RMSE **< 1e-5** against float64 SciPy.

Analytic truth defines acceptance, not agreement between backends. A better NCC
does not establish correct correspondence.

## Benchmark status

The fixed-200 run at `9107b0e` passes every voxreg registration and resampling
case on CPU and CUDA, including 3D SyN recordings (worst 0.232 voxels), while
FireANTs 3D SyN fails (0.304–0.362); the lazy 1/4 GiB rigid and resampling sweeps
pass every frame ([results](PERFORMANCE.md#coruscant-fixed-200-run)). B-spline
and later float32-roundoff changes are not benchmarked yet.

On the frozen 3D pair, SyN truth RMS falls from 0.508 at identity to 0.306 after
100 updates and 0.184 after 300, so the benchmark uses 200. Rates 0.2–0.8 gave
mixed results, and 0.8 raised the inverse residual from 0.010 to 0.124 voxels.

## Real-data comparisons

These are diagnostics against other software, not truth.

**ConfUSIus B-spline example (December 2026).** rat75 slice 32, sessions
2022-05-23/24, 112 × 128 pixels, 100 updates and a window of 10 as in the
ConfUSIus example. Squared global NCC on a shared mask:

| Method | NCC² | Time after rigid (CPU) |
| --- | ---: | ---: |
| None | 0.190 | |
| ConfUSIus rigid / voxreg rigid | 0.794 / 0.828 | |
| ConfUSIus (SimpleITK) B-spline, mesh 10 | 0.884 | 7.4 s |
| voxreg B-spline, mesh 6 | 0.900 | 0.18 s |
| voxreg SyN, defaults | 0.907 | 0.64 s |

- **Step size.** Adam moves each parameter by about the rate per update until
  it nears the optimum. At the former default of 0.1, the 8.5-voxel offset needed
  about 135 updates and rigid stopped at NCC² 0.54 after 100, which explains the
  earlier under-capture on this pair. At the current 1.0 it converges in 58
  updates (NCC² 0.828). A B-spline at 0.25 or more folds (minimum Jacobian near
  0) and stops early, so nonlinear models keep 0.1.
- **B-spline.** Seeded with the same rigid matrix, voxreg's field differs from
  SimpleITK's by 0.05 mm on average (about half a pixel), largest at the right
  border. SimpleITK is not deterministic here (32–34 iterations across runs).
- **SyN smoothness.** Default SyN is patchy (mean field gradient 94‰, minimum
  Jacobian 0.28, against 37‰ and 0.73 for the B-spline). Global NCC with
  `syn_update_sigma=3`, `syn_total_sigma=2` and `learning_rate=0.25` matches the
  B-spline's smoothness (29‰, 0.59) at NCC² 0.897; total sigmas of 4 or more
  stop early and underfit (0.84–0.88).
- **Local NCC.** A full-resolution local-NCC rigid fit cannot see the 8.5-voxel
  offset (0.179); a 4/2/1 pyramid recovers it (0.79–0.82), and a local-NCC
  B-spline after a global rigid fit scores 0.89–0.90.

**Earlier checks (October–November 2026, older engines).**

- **Motion correction (120 frames).** Median NCC² matched ConfUSIus (0.961). On
  frames 220–339 of the paper's Figure 2, mean DVARS in an always-supported brain
  ROI was 191.67 raw, 154.26 voxreg and 154.94 ConfUSIus.
- **Slice-to-atlas.** voxreg differed from ConfUSIus by 6–8 pixels RMS.
  ConfUSIus replicates the slice into a thin slab and keeps the manual plane
  depth and tilt; voxreg can move the plane, so agreement cannot validate it.
  Long runs improved the metric while the template left about 80% of the field
  of view: report coverage with any objective.
- **Comparator caveats.** With a matrix seed, ConfUSIus 0.8.0 optimizes an ITK
  `AffineTransform` even for `transform_type="rigid"`. FireANTs' 3D `Image`
  rejects single-slice volumes.

## Limits

- Positive sampled Jacobians do not prove global invertibility; sampled inverses
  have nonzero residuals, reported in diagnostics.
- On synthetic SyN, 0.25-voxel RMS can coexist with 1-voxel maximum errors in
  weakly textured regions. RMS gates and visual alignment do not bound local error.
- Float32 fitting loses precision that double export cannot recover.
- Mattes MI uses full native ranges; outliers, sparse ROIs and fine bins can
  mislead it. Its convergence and performance are not qualified on real data.
- The default convergence threshold was calibrated on rigid slices only.
- Pyramids have no qualified preset. Coarse striding can drop trailing samples,
  coarse field boundaries are fixed, and small ROIs can vanish at coarse levels.
- Masks gate metric samples only; ROI boundary values include neighbouring
  intensities. Soft and stage-specific masks are not implemented.
- Eager batching does not bound full outputs or dense exports. Lazy tasks need
  complete volumes in worker RAM; larger-than-RAM, multi-GPU and multi-host
  execution are unqualified.
- Synthetic results do not establish anatomical accuracy.
