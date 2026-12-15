# Registration design

`voxreg.register` fits physical fixed→moving pulls with PyTorch; VoxelData
provides geometry and I/O. The [README](README.md) describes usage and the
[docstring](src/voxreg/registration.py) every option. This file records the
conventions and the decisions behind them.

## Geometry

- Moving data is `(k, j, i)` or `(time, k, j, i)`; fixed data is spatial-only.
  Slices have `k=1` and at least two samples on `j`/`i`; volumes have at least
  two samples on every axis.
- Eager inputs are finite, real, NumPy-backed VoxelData. voxreg adds to
  `voxeldata.validate_voxeldata` a single affine, supported length units, exact
  integer spacing and coordinate/index consistency.
- Fixed and moving shapes, spacings, origins and orientations may differ.

Transforms use **world z/y/x in mm**. With `G` the array-position-to-world map
of each grid (`voxreg.position_to_world`, which includes native coordinate
offsets and strides), a linear model is

```text
moving_world = T @ fixed_world
moving_position = inverse(G_moving) @ T @ G_fixed @ fixed_position
```

so identity world motion resamples unequal grids without treating geometry as
motion. Units are converted to mm once at import; conversion cannot recover
precision already lost in an input affine.

## Transforms

`Affine`, `DisplacementField`, `BSpline` and `Composite` form a closed set that
evaluation dispatches on; there is no registry. Composites are in ITK order,
last member applied first. In a result tree each transform is a subtree whose
node names its type in `attrs["transform"]`: affine nodes hold `matrix`,
displacement nodes `displacement`, B-spline nodes `coefficients`, and composite
nodes members `0`, `1`, ....

`voxreg.resample` applies matrices directly and evaluates other transforms one
frame batch at a time on the reference lattice, eagerly or inside each lazy
task; `voxreg.sample_displacement` returns that evaluation as a dense field.
Fields interpolate linearly and contribute zero beyond half a voxel outside their
lattice. B-splines are cubic and contribute zero outside the control region where
ITK's `BSplineTransform` evaluates them (continuous control index in
`[1, n - 2]`).

## Models

| Model | Slice pair | Volume pair | Mixed slice/volume |
| --- | ---: | ---: | ---: |
| Translation | 2 | 3 | 3 |
| Rigid | 3 | 6 | 6 |
| Affine | 6 | 12 | 9 |
| SyN | Two 2-component halfway fields | Two 3-component halfway fields | Unsupported |
| B-spline | 2-component single-slice lattice | 3-component lattice | Unsupported |

**Linear models** optimize centered parameters with per-frame Adam.
Translations are scaled by the minimum spacing and linear coefficients by the
minimum spacing over the fixed grid's RMS lever arm, so one parameter unit moves
points by about one voxel, as ITK's `RegistrationParameterScalesFromPhysicalShift`
intends. Volume rotations are rotation vectors. Centered parameters and the
exported translation column are not interchangeable.

Slice pairs optimize an orthonormal in-plane frame without fitting unobservable
normal motion; noncoplanar planes need a compatible seed or `align_planes`. Mixed
fits always use the caller's fixed grid. `register(moving=volume, fixed=slice)`
samples the volume at slice centres and has a through-plane gradient;
`register(moving=slice, fixed=volume)` sees a constant singleton cell (the affine
voxel cell, not a point-spread function) with no through-plane gradient. The two
directions are different problems, not inverses. Mixed affine keeps nine
identifiable parameters.

**SyN** optimizes two compositive midpoint-to-image fields for masked squared
local NCC by default, with normalized updates and Gaussian smoothing of each
update (`syn_update_sigma`) and of the accumulated field (`syn_total_sigma`), in
voxels. The complete pull composes one halfway map with the numerical inverse of
the other. An orientation-preserving affine seed stays fixed during fitting.
Both halfway fields are fixed on the first and last sample of every axis, so an
axis with exactly two samples at any level cannot deform and is rejected.

**B-spline** follows ITK's `BSplineTransform` registration as ConfUSIus used it
through SimpleITK: one cubic B-spline behind a fixed affine seed. The control
lattice spans the fixed image's voxel edges with `bspline_mesh_size` cells and
`mesh + 3` points per axis, as `BSplineTransformInitializer` builds it without
its small margin; planes use one control slice. The mesh is the same at every
pyramid level, so coefficients carry over unchanged. Fitting grids are
axis-aligned with the lattice, so displacements are three small per-axis weight
matrices applied to the coefficients. Coefficients use per-frame Adam in native
fixed voxels rather than ITK's gradient descent, without a regularizer.

The B-spline inverse is the fixed-grid numerical inverse of the dense field,
from SyN's solver. Like ITK's, the B-spline is zero outside the fixed domain, so
the forward map jumps at the border and points within |u| of it can lack a
preimage; only the forward B-spline is validated, and `inverse_error` includes
that band. SimpleITK returns no inverse.

**Jacobian guard.** Sampled Jacobians of SyN halfway and final fields and of
B-splines must be finite and positive; a frame whose update would fold stops at
its best valid state. This voxreg policy rejects collapse, orientation reversal
and nonfinite derivatives; it does not prove global invertibility.

### Relation to ITK/ANTs and FireANTs SyN

Checked against pinned sources (ITK `5859e27`/`090ded2`, ANTs `73b37ce`,
FireANTs `f8a9cc2`); no code was copied.

- **Update normalization:** voxreg scales each update by its maximum norm
  through the full inverse lattice; ITK's `ScaleUpdateField` divides by spacing
  only. They agree on axis-aligned grids, not on oblique anisotropic ones.
- **Derivatives:** one joint halfway local-NCC objective is differentiated
  through both pulls, as in FireANTs. ITK swaps image roles and uses a
  window-centre approximation.
- **Inverses:** ITK re-inverts both halfway fields every iteration. voxreg
  inverts once at finalization (80 fixed-point iterations, fewer under a
  certified CPU contraction bound). FireANTs does not export a SyN inverse.
- **Learning rates** have different units in each library; equal nominal rates
  are not equal steps.

## Optimization

Each frame has its own parameters, Adam state, convergence window and status.
Adam moves every parameter by about the learning rate per update until it nears
the optimum, whatever the gradient size, so the rate is a step length in voxels.
Defaults are 1.0 for translation and rigid, as ITK's maximum physical step. Affine
uses 0.5: it moves 12 coefficients at once, and at 1.0 a coarse 3D synthetic level
flipped orientation within three updates and CUDA batch sizes disagreed by 0.035
voxels. SyN and B-spline keep 0.1, since larger steps fold their fields.
The returned transform is the best valid trial, or the seed if none was valid.
Invalid metrics, insufficient overlap and invalid transforms are explicit
statuses; two supported samples make a metric computable, not reliable.

Convergence reproduces ITK v4's `WindowConvergenceMonitoringFunction<double>`:
the window is normalized by the absolute energy accumulated since it started and
fitted with a float32 first-order B-spline whose endpoint is shifted by 1e-4.
`tests/data/convergence_itk.json` holds native ITK outputs, regenerated by the
[C++ oracle](tests/data/itk_convergence_oracle/README.md). The default window
of 50 and threshold 1e-6 (ITK uses 1e-8) come from a 120-frame real-slice
calibration on rigid slices: frames stopped at a median of about 78 updates,
within 0.007 px RMS of 400-update controls. A window longer than a level's budget
disables convergence there.

A linear batch drops stopped frames once at most half of it is still active, so
a few slow frames do not make finished ones pay for every update. Untransformed
ROI samples are computed once per level.

**Initialization** runs once per pipeline. Identity is the default; a matrix
`initialization` is an alias for `initial_transform`. `center_moments` uses
original nonnegative intensities, with the fixed centroid as native-pair pivot.
`align_planes` aligns centres and unoriented normals. Rigid seeds must be proper
rotations; affine seeds must be nonsingular and fitting keeps their determinant
sign, so a reflected seed works for affine but not SyN or B-spline. An implicit
first-frame reference starts at identity.

**Stages** must increase in complexity, with at most one nonlinear stage, last.
All effective configurations are validated before fitting. Intermediate linear
stages return only matrices and their physical pivot; the next stage recovers its
parameters from them. Nonlinear stages hold the affine seed fixed. Every stage
fits the original images, and only the final stage resamples. A frame that fails
keeps its best map and is `skipped` by later stages. The summary keeps the
originating failure, sums updates and timings, and records orchestration
overhead separately.

## Pyramids

Each level derives directly from the native fitting images: physical Gaussian
smoothing (separable on orthogonal grids, an FFT physical-distance kernel on
sheared grids, replicated edges), then striding. Singleton axes stay singleton,
strides keep at least two samples on active axes, and every level keeps the
native offsets and orientation. Linear fits carry complete world matrices and
the native pivot between levels and recompute parameter scales. SyN carries both
halfway fields in mm, with zero residual outside coarse support; invalid
transferred fields are replaced by zero. Optimizer, convergence and best-state
restart at every level, including for frames stopped earlier. Inversion,
composition, safety checks and output sampling run once on native grids.

## Metrics

A metric receives moving and fixed samples and a shared boolean support mask and
returns a per-frame differentiable loss and a usability flag. Geometry, ROIs,
best-state selection and stopping stay outside it.

- **Global NCC** scales each image by its largest absolute value and, for double,
  integer or transformed inputs, subtracts an offset first.
- **Local NCC** window moments are raw sums, as in FireANTs, so inputs are mapped
  to [0, 1] per image; a per-frame mean shift instead put flat backgrounds at the
  float32 variance guard and made SyN depend on batch rounding. Masked neighbours
  are excluded from window statistics, not just masked centres. Any model can use
  it; SyN uses it by default.
- **Mattes MI** follows [ITK's binning](https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1MattesMutualInformationImageToImageMetricv4.html):
  a padded coordinate `u * (B - 4) + 2`, a fixed boxcar and a moving cubic
  B-spline over four bins, marginals from the same joint histogram, and negative
  MI in nats. Ranges are each native image's full min/max, set before pyramid
  smoothing, unlike ITK's mask- or sample-dependent ranges. Histograms accumulate
  in checkpointed chunks of at most 4096 samples per frame, without subsampling.
  MI is not available for SyN: the fixed boxcar has no derivative for the fixed
  halfway pull.

Intensity conditioning, winsorization and log1p/power scaling run per image in
float64 before pyramids, never across time or between moving and fixed images.
They affect fitting only; moments and final resampling use the originals.

## ROI masks

Masks are evaluated on their own grids at every level and candidate transform,
with origin-free float64 queries and ITK's binary cell membership (half-integer
ties rounded upwards); they are never blurred or resampled into soft weights.
Fixed ROI, moving ROI and image support intersect before the metric. Linear fits
pull the moving ROI through the complete matrix; SyN moves each ROI through its
halfway map. Membership has no derivative, and outside intensities still enter
through interpolation and smoothing. FireANTs weights its local-CC loss map
after computing statistics and allows fractional masks; voxreg excludes masked
neighbours and uses binary membership. `roi_valid_fraction` is an endpoint
diagnostic, separate from `valid`.

## Precision

| Computation | Precision |
| --- | --- |
| Fitting images and metrics | Float32; double metric inputs keep double for checks |
| Geometry and linear parameters | Float64 |
| SyN and B-spline fitting | Float32 fields with native `grid_sample`; support checks use float64 queries |
| Nonlinear finalization | Float64 inversion, composition, validation and export |
| Final interpolation | Original images, once; float64 and integer inputs use double, cubic always does |

Float32 fields saved about 30% of SyN time: composition, Jacobians, inversion
and backward passes dominated float64 cost, not NCC. CPU SyN applies the default
1.5/0.5 smoothing kernels in scaled float32. SyN rejects lattices that become
singular in float32 rather than corrupting fields.

**Final cubic interpolation** uses a tensor-product cubic B-spline in 2D and 3D,
with a separable tridiagonal prefilter and whole-sample mirror boundaries, as in
[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.map_coordinates.html)
and [ITK](https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1BSplineInterpolateImageFunction.html).
Coefficients are prepared once per source batch in float64, with per-frame
offsets and scales that keep small contrast on large DC values. Integer samples
within `4 * eps * max(1, |sample|)` of a half-integer snap to it before
nearest-even rounding, so exact ties survive coefficient roundoff. Integer inputs
outside `[-2**53, 2**53]` are rejected.

Offline linear resampling samples double images at double coordinates. Single
CPU volumes partition query points; CUDA affine queries use separable
coordinates.

## Execution

`device="auto"` resolves once per eager call, or within each lazy task. Eager
outputs stay NumPy-backed on CPU.

**Batching.** Eager automatic batches use a CPU cap and conservative CUDA memory
estimates; `batch_size` overrides them. On an RTX 5080 Laptop GPU with 1,024
real 1×145×80 slices, rigid and affine ran about 4× faster at batch 256 than 32,
while SyN ran 1.36× slower; a 32×40×48 volume was fastest at 32 for every model.
Linear slice batches therefore cap at 256, and nonlinear models or volumes at 32.
CUDA budgets are half of free plus reusable memory, at 512 B/voxel for linear
models and 1,536 or 3,072 B/voxel for planar or volume nonlinear fits. Dense
exports are evaluated in chunks of about 256 MiB device memory into one
preallocated host float64 array; outputs are not bounded by the batch size.

**Lazy execution.** `lazy.py` builds one task per temporal source chunk: it
assembles complete volumes, masks and maps, runs the eager dispatcher and picks a
fitting batch inside the worker. Raw delayed blocks keep graph keys shared across
images, maps and diagnostics; optimizing xarray collections separately would
clone fits. A shared reference dependency preserves first-frame behaviour.
Task-local devices, batches, centres and timings are lazy diagnostic variables.
Local file leases and distributed semaphores allow one fitting task per host CPU
or GPU.

**Callbacks** receive a `RegistrationUpdate` with frame indices, update counts,
objectives and on-demand trial images; they can add CUDA synchronization and do
not change the returned best state.

## Code ownership

`register` builds an immutable `RegistrationSettings`, dispatches pipelines to
`stages.py` and single models through `run_stage`, which prepares inputs and
calls `run_linear`, `run_syn` or `run_bspline`. Those workers never call the
public API.

| Module | Responsibility |
| --- | --- |
| [geometry.py](src/voxreg/geometry.py) | VoxelData validation and array-position geometry |
| [parameterization.py](src/voxreg/parameterization.py) | Linear parameterization, scaling and seed constraints |
| [transforms.py](src/voxreg/transforms.py) | `Affine`, `DisplacementField`, `BSpline` and `Composite` types and their result-subtree storage |
| [resampling.py](src/voxreg/resampling.py) | Offline world-pull application and transform evaluation on CPU/CUDA |
| [lazy.py](src/voxreg/lazy.py) | Shared bounded Dask tasks, diagnostic projections and execution limits |
| [interpolation.py](src/voxreg/interpolation.py) | Final-image cubic coefficients, evaluation and dtype restoration |
| [sampling.py](src/voxreg/sampling.py) | Physical pull sampling and matrix conversion |
| [registration.py](src/voxreg/registration.py) | Public API, validation, preparation and single-model/stage dispatch |
| [preparation.py](src/voxreg/preparation.py) | Shared settings, prepared native inputs, intensity conditioning and batch policy |
| [results.py](src/voxreg/results.py) | Registration results, the `.vr` result accessor, shared status labels and native-grid output assembly |
| [linear.py](src/voxreg/linear.py) | Translation/rigid/affine optimizer, pyramid refinement and output diagnostics |
| [fields.py](src/voxreg/fields.py) | Field interpolation, composition, smoothing, inversion and Jacobians |
| [deformable.py](src/voxreg/deformable.py) | Recording loop shared by SyN and B-spline: batches, output sampling, composites and diagnostics |
| [syn.py](src/voxreg/syn.py) | Symmetric field fitting |
| [bspline.py](src/voxreg/bspline.py) | Control lattices and cubic B-spline coefficient fitting |
| [convergence.py](src/voxreg/convergence.py) | Independent window convergence |
| [pyramid.py](src/voxreg/pyramid.py) | Physical image smoothing, pyramid lattices, field transfer and level diagnostics |
| [stages.py](src/voxreg/stages.py) | Stage specifications, shared-option inheritance and per-frame pipeline execution |
| [masks.py](src/voxreg/masks.py) | Physical binary ROI membership and metric-domain mask intersections |
| [metrics.py](src/voxreg/metrics.py) | Per-frame objective selection, global/local NCC and chunked differentiable MI |
| [progress.py](src/voxreg/progress.py) | Rich frame progress bars for eager calls and local Dask graphs |
| [storage.py](src/voxreg/storage.py) | `bounded_threads` scheduler limiting read-ahead during local writes |

[Tests](tests/) own mathematical contracts and [BENCHMARK.md](BENCHMARK.md) owns
measurement policy. Older design narratives and research reports are in the Git
history: the pre-cleanup
[design](https://github.com/confusius-tools/voxreg/blob/b396107a903fae62201594e38a54ee51fe11e7e5/DESIGN.md),
[validation](https://github.com/confusius-tools/voxreg/blob/b396107a903fae62201594e38a54ee51fe11e7e5/VALIDATION.md)
and [performance](https://github.com/confusius-tools/voxreg/blob/b396107a903fae62201594e38a54ee51fe11e7e5/PERFORMANCE.md)
guides, and the [research reports](https://github.com/confusius-tools/voxreg/tree/a914700/research)
last present at `a914700`.
