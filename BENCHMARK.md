# Registration and resampling benchmarks

Compare the **Python APIs** of voxreg, FireANTs, ANTsPy and, for B-spline,
SimpleITK; ANTsPy calls the ANTs library in process, without command-line
executables.

## Commands

Run one benchmark at a time into fresh output directories, on an otherwise idle
machine kept awake on AC power. Defaults are five timed calls and eight threads.

```bash
just benchmark-register artifacts/register-eager
just benchmark-resample artifacts/resample-eager
just benchmark-register artifacts/register-lazy --lazy --size-gib 1 4 --devices cuda
just benchmark-resample artifacts/resample-lazy --lazy --size-gib 1 4 --devices cuda
just benchmark-register artifacts/lazy-syn --lazy --model syn --size-gib 1 4 --devices cuda
just benchmark-register artifacts/lazy-bspline --lazy --model bspline --size-gib 1 4 --devices cuda
just benchmark-report artifacts/report.html artifacts/*/results.json
```

Eager recipes create or reuse an isolated Python 3.13 environment with ANTsPy
0.6.3, needed only for ANTsPy cases; FireANTs and SimpleITK come from the `dev`
dependency group. Without `--size-gib`, lazy mode runs an eight-frame smoke case.
Select eager cases with configuration ID globs, for example
`--configs 'resident-2d+t-*'` or `--configs '*-antspyx'`. Other options are
`--runs`, `--threads`, `--batch-size` and `--devices`; `--list` and `--help`
(with `--lazy` for lazy options) describe the rest. A one-call run is diagnostic.
Failures and partial runs are recorded, never retried or hidden.

### Comparing commits on CPU

```bash
uv run python benchmarks/benchmark_cpu.py --baseline HEAD^ --revision HEAD --output artifacts/cpu.json
```

This runs both revisions on the same machine and dependencies (four threads by
default): rigid motion correction on four slices, SyN on a small volume, and
linear resampling of a float32 and an int64 volume at fractional positions,
each checked against its known transform first. It reports medians of five calls,
in both revision orders to reduce drift. `--full-size-syn` instead checks 3D SyN
accuracy on the standard pair and the first three recording frames.

After each push to `main`, **Actions → CPU performance** compares the tips before
and after the push on one two-thread runner. Timing changes are informational; a
failed accuracy check fails the job. Compare timings only within a run.

## Workloads

The analytic phantom is not anatomy. Workloads are a `(1, 150, 128)` planar
recording, an `(80, 150, 80)` volume pair and a 100-frame volume recording, with
z/y/x spacing `[0.2, 0.1, 0.1]` mm. Recordings keep frame 0 and fit the other 99
frames against it. Known analytic pulls are the truth.

The registration matrix has **54 configurations**: three workloads × rigid/affine/SyN
× voxreg CPU/CUDA, FireANTs CPU/CUDA and ANTsPy, plus B-spline × voxreg CPU/CUDA
and SimpleITK. FireANTs and ANTsPy have no comparable B-spline registration.
B-spline cases use the SyN cases' warp. The resampling matrix keeps the first 45;
its SyN case applies a known displacement field.

The supervisor stages identical float32 images, float64 geometry, time labels and
truth once per workload and model; every worker verifies the input hash. voxreg
and FireANTs share one batch size, resolved by voxreg's policy or `--batch-size`
and pinned across phases; ANTsPy and SimpleITK fit one frame at a time. CUDA workers disable
cuDNN and matmul TF32 for both backends.

### Registration settings

All fits use the fixed image, identity initialization, one resolution and
**200 outer updates** with metric-convergence stopping disabled, since native
monitors differ: FireANTs fits a slope to the summed batch loss, so its stopping
depends on batch composition. Exhausting the budget is expected.

- **Metrics.** Linear models use masked squared global NCC; SyN uses radius-2
  local CC with update and total sigmas 1.5 and 0.5 voxels; B-spline uses global
  NCC on a mesh of 10 cells per axis.
- **Learning rates** stay native, with different meanings: voxreg's defaults;
  FireANTs Adam 0.01 linear and 0.1 SyN; ANTsPy 0.25 linear and 0.2 SyN.
- **SimpleITK** follows ConfUSIus's B-spline defaults: `ImageRegistrationMethod`
  with correlation, linear interpolation, gradient descent with the learning rate
  estimated each iteration and physical-shift scales, and a
  `BSplineTransformInitializer` mesh of 10. Slices register as 2D images. Unlike
  ConfUSIus's default, the metric samples 10,000 fixed voxels at random with a
  fixed seed: about 1% of a volume and half of a slice.
  ITK's correlation gradient handles all 6,591 coefficients at every voxel,
  although only 192 affect it, so a full-sample 3D update takes 7.3 s, about
  35 minutes per frame and weeks for the 3D recording. At 1% an update takes
  0.09 s, and a 3D frame takes about 200 s, still with a 0.24-voxel error. A 1%
  sample of a slice is only 192 pixels, which raises its error from 0.14 to 0.24.
  Estimating the rate once instead would take 31 s but leaves 0.34 voxels after
  200 updates.
- **ANTsPy** uses `ants.registration` with `Rigid[0.25]`/`Affine[0.25]` and
  global correlation, or `SyN[0.2,2.25,0.25]` with dense `CC` radius 2 (variances
  nominally matching voxreg's sigmas), shrink 1, no smoothing, single precision
  and a convergence window of 201. Accuracy-phase logs must show every update
  for every frame. Transform files it writes are part of the timed call.

Equal outer counts are not equal work: FireANTs optimizes its inverse separately
and ANTs refines inverses within iterations. FireANTs builds geometry in float32.
Complete fixed→moving pulls are scored at every fixed-grid centre, outside timing;
ANTsPy pulls go through `ants.apply_transforms_to_points`, SimpleITK pulls through
`TransformToDisplacementField`.

### Resampling settings

Every engine applies the same known map with linear interpolation; ANTsPy uses
`ANTsTransform.apply_to_image` in float32 with support computed in float64.

## Scorecard

| Metric | Registration | Resampling |
| --- | --- | --- |
| Runtime | Median **[min–max]** of five complete calls, first included | Same |
| Accuracy | Worst fitted-frame physical pull RMS **≤ 0.30 minimum-spacing voxels** | Worst-frame RMSE / reference RMS **< 1e-5** against float64 SciPy |
| Memory | Peak process-group RSS and Torch-allocated CUDA memory | Same |

Timing, memory and accuracy run in separate fresh workers. Imports and CUDA
context setup are outside timing, with no warm-up. Memory is polled every 20 ms
and can miss short peaks; CUDA figures exclude driver, context and reserved
memory.

The registration gate is the worst error of a matched single-resolution ANTsPy
0.6.3 SyN reference, rounded up to one decimal: 0.227 voxels planar and 0.282
volume (identity: 0.695 and 0.508). Its settings and per-pose errors are in
`benchmarks/_benchmark_syn_reference.py`.

Protocols are `voxreg-benchmark-v4` (200 fixed updates; v3 used 100 with ANTs
convergence) and `voxreg-resample-benchmark-v3`. A changed measurement policy
needs new results, never relabelled old ones; historical artifacts reflect the
API they were produced with.

## Lazy streaming

Lazy mode measures voxreg alone: rigid, SyN or B-spline registration, or known rigid-map
resampling, on Linux disk-backed stores. Fresh processes time **open → graph →
read → compute → one DataTree Zarr write**. Sized inputs use **128 MiB** temporal
chunks; chunk size, fitting batch, threads and worker limits stay fixed across
sizes, so `--size-gib 1 4` compares memory growth under one policy. SyN and
B-spline store float64 forward and inverse fields, so their output is about 13.5×
the input. Lazy B-spline uses a mesh of 6, which fits the 24 × 32 smoke
slice as well as the sized volumes.

Inputs must be cold before every pass: the runner fsyncs its input files,
requests `POSIX_FADV_DONTNEED` and verifies zero resident pages with `mincore`,
outside timing. Incomplete eviction fails the case. tmpfs is not a cold store.
This covers input file pages, not directory metadata or storage caches.

Every stored frame is checked against truth (≤ 0.30 voxels) or SciPy (< 1e-5),
with support, geometry and time checks. Successful outputs are deleted; sources,
settings, logs, `results.json` and `report.html` remain. Protocol
`voxreg-lazy-benchmark-v3` uses 200 updates; v2 used 100, and buffered-input v1
results are not cold-input measurements.

## Reports

Each output directory holds `results.json`, a self-contained `report.html`,
frozen sources and inputs, and per-configuration logs.
`just benchmark-report OUTPUT RESULT...` combines eager and lazy results into one
offline HTML file without pooling hosts, revisions or protocols. Speed ratios
require accuracy-passing cases with identical inputs and matched batches.
