[![PyPI version](https://img.shields.io/pypi/v/voxreg?style=flat-square&color=d93a54&label=PyPI)](https://pypi.org/project/voxreg/)
[![Python versions](https://img.shields.io/pypi/pyversions/voxreg?style=flat-square&color=0099e5&logo=python&logoColor=white)](https://pypi.org/project/voxreg/)
[![License](https://img.shields.io/github/license/confusius-tools/voxreg?style=flat-square&color=3ad9a4)](https://github.com/confusius-tools/voxreg/blob/main/LICENSE)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?style=flat-square&logo=discord&logoColor=white)](https://discord.gg/mZd87tgmy2)

# voxreg

> [!NOTE]
> **Research prototype.** Anatomical registration quality is not yet validated.

Batched physical-space image registration with **PyTorch** and
[VoxelData](https://github.com/confusius-tools/voxeldata) arrays.

- Translation, rigid, affine, symmetric nonlinear (SyN) and cubic B-spline registration.
- Single image pairs or motion correction of recordings, on CPU or CUDA.
- Independent fixed/moving grids, with original intensities and dtype retained.
- Dask recordings processed in bounded time chunks.

## Installation

Requires **Python 3.12–3.14**. CUDA requires a compatible GPU and PyTorch build.

```bash
pip install voxreg
```

For development, clone the repository and run `uv sync`.

## Quick start

```python
import voxeldata as vd
import voxreg

recording = vd.load_array("recording.zarr", chunks={})
result = voxreg.register(recording)

corrected = result["images/registered"]
valid = result["images/valid"]
print(result["diagnostics"])
vd.save(result, "registration.zarr")
```

A recording is registered to its first frame by default, which is preserved
exactly. For an image pair, call `voxreg.register(moving, fixed)`. `register` and
`resample` default to `device="auto"`: CUDA when available, otherwise CPU. CUDA
errors, including out-of-memory errors, propagate; there is no CPU retry.

## Result tree

`register` returns an `xarray.DataTree`:

```text
/
├── images       registered, valid (VoxelData on the fixed grid)
├── diagnostics  per-frame fit and execution diagnostics
├── forward      fixed→moving transform (with return_transforms=True)
├── inverse      moving→fixed transform (with return_transforms=True)
└── stages       0, 1, ... per-stage diagnostics (pipelines only)
```

`valid` marks output samples supported by the moving image; outside samples hold
the frame's minimum. Outputs keep the moving dtype and time labels. Read a node's
Dataset with `result["diagnostics"].to_dataset()`.

## `voxreg.register`

| Argument | Purpose |
| --- | --- |
| `moving`, `fixed` | VoxelData with physical length units: `(k, j, i)` pairs or NumPy/Dask `(time, k, j, i)` recordings. `fixed` is spatial-only. Slices use `k=1`. |
| `transform` | `"translation"`, `"rigid"` (default), `"affine"`, `"syn"`, `"bspline"`, a `Stage`, or a sequence of them. |
| `initialization` | `"center_geometry"`, `"center_moments"`, `"align_planes"` or a fixed→moving world matrix. Defaults to identity. |
| `initial_transform` | Starting transform: a 4 × 4 matrix, one matrix per frame, or an affine `Transform` such as a previous fit's `result.vr.forward`. |
| `fixed_mask`, `moving_mask` | Boolean ROI VoxelData on their own grids; see [ROI masks](#roi-masks). |
| `metric` | `"ncc"`, `"local_ncc"` or `"mi"`; see [metrics](#metrics). |
| `moving_intensity_scaling`, `fixed_intensity_scaling` | Fitting-only `"log1p"`, `"sqrt"` or a positive power. |
| `moving_winsorize_percentiles`, `fixed_winsorize_percentiles` | Fitting-only percentile clipping, e.g. `(1, 99)`. |
| `learning_rate`, `max_iterations` | Step size, roughly in voxels per update (defaults `1.0` for translation and rigid, `0.5` for affine, `0.1` for SyN and B-spline), and per-level update limit (default `100`). |
| `shrink_factors`, `smoothing_sigmas` | Coarse→fine pyramid; see [stages and pyramids](#stages-and-pyramids). |
| `cc_radius` | Local NCC window radius in voxels (default `2`, a width-5 window). |
| `syn_update_sigma`, `syn_total_sigma` | SyN Gaussian smoothing of each update and of the accumulated field, in voxels (defaults `1.5`, `0.5`). Larger values give smoother fields. |
| `bspline_mesh_size` | B-spline mesh cells per axis, as ITK's `transformDomainMeshSize` (default `10`). |
| `resample_interpolation` | Final resampling: `"linear"` (default), `"nearest"` or cubic `"bspline"`. Fitting is always linear. |
| `return_transforms` | Whether to add the `forward`/`inverse` transforms. |

Other options cover batching, convergence, progress and callbacks; see
`help(voxreg.register)`. Inputs are never modified.

## Transforms

With `return_transforms=True`, `result.vr.forward` maps fixed world points to
moving world points (**z/y/x, mm**), and `result.vr.inverse` the reverse:

| Model | `forward` | `inverse` |
| --- | --- | --- |
| Linear | `Affine(A)`: `moving = A @ fixed` | `Affine(A⁻¹)` |
| SyN | `Composite((Affine(A), DisplacementField(u)))`: `p ↦ A(p + u(p))` | `Composite((DisplacementField(v), Affine(A⁻¹)))` |
| B-spline | `Composite((Affine(A), BSpline(c)))` | Same form as SyN |

Composites list members in ITK order, last applied first. Residual fields and
B-spline lattices live on the fixed grid. Fields have dimensions
`([time,] world_component, k, j, i)`. `vd.save` and `vd.load_tree` round-trip
the transforms, and `voxreg.sample_displacement(transform, grid)` evaluates any
of them as one dense field.

Apply transforms without fitting with `voxreg.resample`:

```python
result = voxreg.register(moving, fixed, return_transforms=True)
resampled, valid = voxreg.resample(moving, fixed, result.vr.forward)
reverse, reverse_valid = voxreg.resample(fixed, moving, result.vr.inverse)
```

Use `interpolation="nearest"` for labels or masks. Nearest ties pick the even
index. Cubic `"bspline"` interpolation keeps overshoot for floating outputs and
rounds to nearest-even, then clips, for integer outputs.

## Metrics

| Metric | Default for | Use |
| --- | --- | --- |
| `"ncc"`: global squared NCC | Linear, B-spline | Same contrast, uniform gain. |
| `"local_ncc"`: squared NCC in `cc_radius` windows | SyN | Smoothly varying gain, such as depth attenuation. |
| `"mi"`: Mattes mutual information | — | Different contrasts. Linear and B-spline only. |

Global NCC can only absorb a smooth intensity gain by misaligning, and a
B-spline even warps to imitate it. Local NCC avoids this but only captures
offsets of about `cc_radius` voxels per pyramid level: seed it with a global fit
or use a pyramid for large offsets. MI uses ITK's Mattes binning (`mi_bins`,
default 32) over each image's full min/max range; objectives are negative MI in
nats. Lower objectives are better for every metric.

### Intensity preprocessing

Fitting images can be clipped and transformed independently for moving and
fixed images; outputs always resample the original intensities.
`*_winsorize_percentiles=(lower, upper)` clips each image or frame to its own
percentiles, computed over the whole image, then `*_intensity_scaling` applies
`ln(1 + |x|)` (`"log1p"`) or `|x| ** p` (`"sqrt"` or a power `p`). Fixed options
require an explicit fixed image. With `center_moments`, pass linear intensities:
the centroid uses the original images.

## Physical units

World coordinates may use `m`, `cm`, `mm`, `um`/`µm` or `nm`, independently for
each image and mask. Geometry is converted to mm internally; image outputs keep
the fixed grid's coordinate unit. Matrices, displacements, `smoothing_sigmas` and
motion diagnostics are in **mm**; `cc_radius`, SyN sigmas and B-spline meshes
are in **voxels**. Labelled transforms may declare another unit through
`spatial_units`. `voxreg.position_to_world(data)` returns the array-position
affine in mm. Unknown units are rejected.

## ROI masks

```python
result = voxreg.register(
    moving, fixed,
    fixed_mask=fixed_brain_mask,
    moving_mask=moving_brain_mask,
)
```

Masks are boolean VoxelData with their own shape, spacing and orientation. The
fixed mask is spatial-only; a moving mask is shared across frames or has the
recording's time labels. A sample contributes only if it lies in both ROIs and
in the image support, with ITK's physical cell membership. Masks apply to every
stage and pyramid level, unlike ANTsPy's final-stage default. They restrict the
metric only: they don't crop images, clip outputs or confine deformation.
`diagnostics.roi_valid_fraction` reports the final ROI coverage.

## Stages and pyramids

Pass a sequence to run a pipeline. Shared arguments apply to every stage, and
`Stage` overrides options for one stage:

```python
result = voxreg.register(
    moving, fixed,
    transform=("rigid", "affine", voxreg.Stage("syn", max_iterations=(50, 25))),
    shrink_factors=(2, 1),
    smoothing_sigmas=(0.1, 0.0),  # Gaussian standard deviations in mm
    max_iterations=(100, 50),
)
```

Stages follow translation → rigid → affine → SyN or B-spline, skipping models as
needed; the nonlinear model must be last. Each stage starts from the previous
complete transform and fits the original images. A frame that fails keeps its
best valid transform and skips later stages. `result["stages/0"]`, ... hold each
stage's diagnostics; `result["diagnostics"]` summarizes the final stage.

Every model accepts a coarse→fine pyramid: `shrink_factors` are nonincreasing
integers and `smoothing_sigmas` Gaussian standard deviations in mm, one per level.
`max_iterations` can be one value or one per level. Choose sigmas for your voxel
spacing; there is no preset. Output is always resampled on the original fixed
grid. Per-level counts, statuses and objectives are in the diagnostics; objectives
from different levels or stages are not comparable.

## Lazy recordings

Dask-backed recordings, masks or seeds make `register` lazy. Spatial image pairs
stay eager. `resample` also accepts lazy images and transforms.

```python
result = voxreg.register(recording.chunk(time=16), fixed, return_transforms=True)
write = vd.save(result, "registration.zarr", compute=False)
write.compute(scheduler=voxreg.bounded_threads, num_workers=4)
```

- **Tasks.** Each task loads one complete temporal source chunk, runs the whole
  pipeline and picks its own fitting batch inside the worker. The chunk and its
  outputs must fit worker RAM; only the fitting batch must fit VRAM. Very small
  chunks make graphs slow to build: group storage chunks, for example
  `vd.load_array(path, chunks={"time": 300})`.
- **Compute outputs together.** Images, maps and diagnostics share one fit. Save
  the whole tree in one write; separate `.compute()` calls or writes repeat the
  registration.
- **Scheduling.** Synchronous, threaded, multiprocessing and distributed
  schedulers work. Fitting runs one task per host CPU or GPU at a time, coordinated
  by file leases under `~/.cache/voxreg/execution` (`VOXREG_EXECUTION_LOCK_DIR`
  overrides it) or distributed semaphores. `voxreg.bounded_threads` limits how
  far reads run ahead of fitting on one machine.
- **Checks and callbacks.** Geometry, options and time labels are checked when
  the graph is built; data checks run in tasks and can fail at compute time.
  Callbacks run in workers with global frame indices. `execution_device`,
  `execution_task_size`, `execution_batch_size` and `execution_batch_start`
  diagnostics record what ran.

Complex IQ data and distributed fitting of one volume are unsupported.

## Development

```bash
just test        # pytest
just pre-commit  # ruff, ty, codespell and numpydoc validation
just docs        # build the documentation
```

- [Design](DESIGN.md): conventions and implementation.
- [Validation](VALIDATION.md): what the tests and benchmarks establish.
- [Performance](PERFORMANCE.md) and [benchmarks](BENCHMARK.md).
- [Motion-correction example](examples/motion_correction.py), which needs a
  single-slice 4D NIfTI recording of your own.
