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

## Results

A failed accuracy gate never counts as a speedup. Raw results stay in the benchmark
host's unversioned `artifacts/` directory.

### Coruscant fixed-200 run

Run `coruscant-fixed200-20261112-182802` (i9-14900K, RTX 5070, eight threads,
`9107b0e`, protocol v4, 200 updates, five calls) passes **41/45** registration
and **45/45** resampling cases, plus all lazy cases. Every voxreg case passes; the
four failures are FireANTs 3D SyN on CPU and CUDA (0.304–0.362 voxels). ANTsPy
passes every case.

| SyN workload | Backend | Median s | Peak RAM GiB | Peak VRAM GiB | Worst RMS (vox) |
| --- | --- | ---: | ---: | ---: | ---: |
| 2D+t, 100 frames | voxreg CUDA | 2.56 | 2.07 | 0.32 | 0.173 |
| | FireANTs CUDA | 2.21 | 2.22 | 0.17 | 0.218 |
| | voxreg CPU | 25.5 | 1.06 | | 0.170 |
| | ANTsPy | 97.7 | 0.27 | | 0.135 |
| 3D pair | voxreg CUDA | 1.94 | 1.95 | 0.64 | 0.232 |
| | FireANTs CUDA | 2.31 | 2.18 | 0.31 | 0.304 (fail) |
| | voxreg CPU | 44.6 | 1.41 | | 0.232 |
| | ANTsPy | 188 | 0.50 | | 0.183 |
| 3D+t, 100 frames | voxreg CUDA | 195 | 3.53 | 0.70 | 0.232 |
| | FireANTs CUDA | 229 | 3.20 | 0.34 | 0.304 (fail) |
| | voxreg CPU | 3,648 | 22.0 | | 0.232 |
| | ANTsPy | 18,562 | 1.22 | | 0.183 |

Planar CUDA SyN is about 16% slower than FireANTs; volume CUDA SyN is faster and
passes where FireANTs fails. CPU 3D+t SyN peaks at 22 GiB, about twice FireANTs,
because recording-wide float64 exports and fitting batches are resident together.

### Lazy sweeps

Revision `2b1c787` (lazy protocol v2, 64-frame 128 MiB tasks, fitting batches of
16, one 4 GiB worker, CUDA). Times include graph construction, cold reads,
compute and one buffered write.

| Operation | Input GiB | Median s | Peak RAM GiB | GPU allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| Rigid registration | 1 | 41.1 | 3.57 | 0.744 |
| Rigid registration | 4 | 164.9 | 3.97 | 0.744 |
| Known-map resampling | 1 | 1.77 | 2.32 | 0.676 |
| Known-map resampling | 4 | 6.75 | 2.38 | 0.676 |

Baseline RSS is about 1.45 GiB. Four times the input costs 4.0×/3.8× runtime and
11%/2.5% more peak RAM for registration/resampling, with unchanged GPU memory:
bounded working state over this range, not a larger-than-RAM qualification.

### B-spline versus SyN

December 2026, RTX 5080 Laptop and Core Ultra 9 275HX, 200 updates without early
stopping, default SyN, B-spline mesh 6 for the slice pair and 10 otherwise, best
of repeated calls:

| Workload | SyN CUDA | B-spline CUDA | SyN CPU | B-spline CPU |
| --- | ---: | ---: | ---: | ---: |
| ConfUSIus slice pair, 112 × 128 | 0.66 s | 0.43 s | 0.93 s | 0.32 s |
| Synthetic 2D+t, 100 frames | 3.49 s | 1.79 s | 38.9 s | 6.4 s |
| Synthetic 3D pair, 80 × 150 × 80 | 2.77 s | 0.76 s | 72 s | 17 s |

On the ConfUSIus example with its own settings, SimpleITK's B-spline took 7.4 s
against 0.18 s for voxreg on CPU ([details](#real-data-comparisons)).

### Real-data comparisons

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
