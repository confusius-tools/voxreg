# Registration design

`voxreg.register` fits physical fixed→moving pulls with PyTorch. VoxelData
provides spatial geometry and I/O; voxreg owns its Rich progress display.
See the [public API](README.md#voxregregister) for usage and the function's
[docstring](src/voxreg/registration.py) for all options.

## Geometry and inputs

- Moving data is `(k, j, i)` or `(time, k, j, i)`; fixed data is spatial-only.
  A recording without explicit fixed uses its first frame, preserved exactly.
- Eager fitting inputs are finite real NumPy-backed VoxelData with supported
  length units. Dask recordings execute as bounded eager time tasks; metadata
  validation remains eager and data-dependent checks are deferred.
  Native spatial coordinates
  are uniform, monotonic integers; offsets, crops, strides and reversal are supported.
- Fixed/moving shapes, spacings, origins and orientations may differ. Geometry
  comes from VoxelData's lazy world index, not mutable metadata shortcuts.
- Slices have `k=1` and at least two samples on `j/i`; volumes have at least two
  samples on every axis. Unsupported singleton layouts and extra dimensions fail.

Public transforms use **world z/y/x in mm**. For linear models:

```text
moving_world = T @ fixed_world
moving_position = inverse(G_moving) @ T @ G_fixed @ fixed_position
```

VoxelToWorldIndex may declare m, cm, mm, um/µm or nm independently on each
image/mask. `position_to_world` converts the full physical affine (top three
rows, including its origin) to mm by default; its explicit `units` keyword can
request another supported output unit. Native indices and input metadata are
preserved. Geometry validation requires world-coordinate units to agree with
the index and delegates supported length conversions to VoxelData. General model
checks use `voxeldata.validate_voxeldata`; voxreg adds backend, single-affine,
length-unit, exact integer-spacing and coordinate/index consistency restrictions.

Matrix translations and displacement components are in mm for exported maps;
linear coefficients remain dimensionless. Labelled inputs may declare another
`spatial_units` unit and are copied/converted once on import. Bare matrices use
mm. Displacement grid coordinates and component units are independent, with
physical grid equivalence checked after normalization. Field value `units`,
when present, must agree with `spatial_units`. Unknown units are errors.
Image outputs retain the reference grid's native length units and moving
intensity metadata. Physical smoothing arguments and motion diagnostics remain
in mm; CC radii and field smoothing remain in voxels. Unit conversion cannot
recover physical precision already lost in an input affine's float64 values.

`G` maps zero-based array positions to world coordinates, including the native
coordinate offset and stride. It is not necessarily the stored voxel-to-world
affine; `voxreg.position_to_world(data)` supplies this map. Identity world motion
can therefore resample unequal grids without estimating geometry as motion.

Opt-in `forward` and `inverse` result groups store both directions for all
models as transform subtrees: each node names its type in `attrs["transform"]`,
affine nodes hold `matrix`, displacement nodes hold `displacement`, B-spline
nodes hold `coefficients`, and composite nodes hold members `0`, `1`, ... in ITK order (last applied first).
`result.vr.forward`/`inverse` rebuild `Affine`, `DisplacementField`, `BSpline`
and `Composite` objects. `voxreg.resample` applies any of them to original
intensities on CPU/CUDA without fitting: matrices directly, other transforms
evaluated one frame batch at a time on the reference lattice, eagerly or inside
each lazy task; `voxreg.sample_displacement` returns the same evaluation as a
dense field. Fields are interpolated linearly and contribute zero displacement
beyond half a voxel outside their lattice; B-splines are cubic and contribute
zero outside the control region where ITK's `BSplineTransform` evaluates them.

## Models

| Model | Slice pair parameters | Volume pair parameters | Mixed slice/volume parameters |
| --- | ---: | ---: | ---: |
| Translation | 2 | 3 | 3 |
| Rigid | 3 | 6 | 6 |
| Affine | 6 | 12 | 9 |
| SyN | Two 2-component halfway fields | Two 3-component halfway fields | Unsupported |
| B-spline | 2-component coefficients on a single-slice lattice | 3-component coefficients on a 3D lattice | Unsupported |

**Linear models** share preprocessing, per-frame metrics (global squared NCC by default), Adam,
convergence and final resampling. Translations are physically scaled center shifts;
rotations/affine coefficients use fixed-grid RMS lever arms and minimum spacing.
Volume rotations are rotation vectors, not Euler angles. Centered parameters and
the exported matrix's translation column are not interchangeable.

Slice pairs optimize an orthonormal intrinsic plane, without fitting unobservable
normal motion. Noncoplanar planes require a compatible seed or explicit
`align_planes`, which assumes corresponding sections. Mixed fitting always uses
the caller's fixed grid: no role reversal or replicated slab. Mixed affine retains
nine identifiable parameters with a unit orthogonal normal completion. Singleton
source support has finite half-voxel extent, not zero thickness.

The two mixed directions are different fitting problems, not inverse-equivalent
runs. `register(moving=volume, fixed=slice)` samples the volume at native slice
centres and has a through-plane gradient. `register(moving=slice, fixed=volume)`
evaluates a constant-intensity singleton cell at volume centres: it has no
measured through-plane gradient and covers only centres inside that cell. The
singleton extent is the affine voxel cell, not an acquisition point-spread function.

**SyN** optimizes two compositive midpoint-to-image fields using masked squared
local NCC by default (radius 2), normalized updates and Gaussian regularization
(default update sigma 1.5, total sigma 0.5 voxels). The public `cc_radius`,
`syn_update_sigma` and `syn_total_sigma` options control these values. CC windows
are rectangular; field sigmas are standard deviations in voxel units, with zero
disabling the corresponding smoothing. Complete pulls compose one halfway map
with the numerical inverse of the other. An orientation-preserving affine seed is fixed
during field fitting and included in the returned displacements.

Sampled halfway and final residual Jacobians must be
finite and positive; inversion is approximate. These checks do not prove global
invertibility or anatomical correctness. The guard rejects sampled collapse
(det = 0), orientation reversal (det < 0), and nonfinite derivatives; it is a
voxreg safety policy, not a required FireANTs optimizer step. It was introduced
with native SyN (`2a65a6d`) from the local orientation-preserving requirement
for diffeomorphisms, not copied from a vendor acceptance rule.
See [validation limits](VALIDATION.md).

Both halfway fields are fixed at the first and last sample of every axis. SyN
therefore requires one or at least three fixed samples along each axis at every
pyramid level; an axis with two samples could not deform and is rejected.

**B-spline** follows ITK's `BSplineTransform` registration as ConfUSIus used it
through SimpleITK: one asymmetric cubic B-spline behind a fixed affine seed,
optimized for global squared NCC (default), local NCC or Mattes MI. The control lattice
spans the fixed image's voxel edges with `bspline_mesh_size` cells per axis and
`mesh + 3` points, as `BSplineTransformInitializer` builds it without its small
margin; planes use one control slice. The mesh is the same at every pyramid level,
like ConfUSIus's default, so coefficients carry across levels unchanged. Fitting
grids are axis-aligned with the lattice, so displacements are three small
per-axis weight matrices applied to the coefficients. Coefficients use per-frame
Adam in native fixed voxels, like linear parameters, rather than ITK's gradient
descent with estimated scales. There is no regularizer; like SyN, sampled
Jacobians must stay positive, and frames that would fold stop at their best
valid state. The inverse is the fixed-grid numerical inverse of the native dense
field, from SyN's solver, and only the forward B-spline is validated: like ITK's,
it is zero outside the fixed domain, so the forward map jumps at the border and
target points within |u| of it can lack a preimage. The inverse is exact inside
that band and approximate in it; `inverse_error` includes the band. SimpleITK
returns no inverse at all. `deformable.py` holds the recording loop both models
share.

### Relation to ITK/ANTs and FireANTs SyN

Checked against pinned sources (ITK `5859e27`/`090ded2`, ANTs `73b37ce`,
FireANTs `f8a9cc2`, Apache-2.0 since 2026-09-13); no code was copied.

- **Update normalization:** voxreg scales each update by its maximum norm
  through the full inverse lattice, so orientation and shear count. ITK's
  `ScaleUpdateField` divides by spacing only. They agree on axis-aligned grids,
  not on oblique anisotropic ones.
- **Derivatives:** one joint halfway local-NCC objective is differentiated
  through both pulls, as in FireANTs. ITK swaps image roles and uses a
  window-centre approximation.
- **Inverses:** ITK re-inverts both halfway fields every outer iteration.
  voxreg inverts once at finalization (80 fixed-point iterations, fewer under a
  certified CPU contraction bound). FireANTs optimizes an inverse-consistency
  loss and does not export a SyN inverse.
- **Learning rates:** the ANTs step is constant, and step units differ between
  libraries, so equal nominal rates are not equal steps.

## Image pyramids

All models support explicit `shrink_factors`, `smoothing_sigmas` in mm, and scalar
or per-level `max_iterations`. The default `(1,)` / `(0.0,)` schedule retains the
original native fitting path and diagnostics. Each nondefault level derives
directly from normalized native fitting images, without cumulative image
interpolation. Physical Gaussian smoothing precedes striding; orthogonal grids
use separable kernels, sheared grids use a full physical-distance kernel and FFT
convolution. Edges are replicated. Singleton axes remain singleton; strides are
capped to retain at least two samples on active axes. All levels share index zero
and preserve the original coordinate offsets, orientation and native strides.

Linear fitting transfers complete world matrices and retains the native physical
pivot while recalculating level-specific parameter scaling. SyN transfers both
halfway fields in mm through physical interpolation, without voxel-size magnitude
scaling. Interpolation uses zero residual outside coarse field support and fixes
the destination boundary. Interpolated fields must pass finite/positive sampled
Jacobian checks; invalid seeds are marked and replaced by zero residuals. Fresh
optimizer, convergence and best-loss state starts at every level, including a
retry for frames stopped at coarser levels. Losses are never compared across
levels. Per-level status, objective and actual update counts remain in diagnostics.

SyN inversion/composition and safety checks run once on the native fixed grid
after the final level. Final original-intensity sampling and optional world-field
export use the original fixed/moving grids, even with a coarse final level.
Pyramid preparation and transfer are included in optimization timings; runtime
and anatomical benefits require separate measurements.

## Initialization and failure handling

`register(transform=("rigid", "affine", "syn"))` runs explicit ordered stages;
`Stage` supplies immutable per-stage overrides of shared fitting arguments.
Only increasing model complexity is accepted, with optional skipped models and
at most one terminal SyN. Single-model string calls retain the existing path.
Workflow presets and automatic stage selection are not implemented.

All effective fitting configurations are validated before optimization begins.
Initialization runs once. Intermediate linear stages return matrices, their
native physical pivot and diagnostics through a private fit-only path; they do
not allocate resampled original intensities. Subsequent stages recover their own
parameters from those complete matrices, retaining the pivot. Terminal SyN holds
the affine seed fixed and includes it in its complete fields. Output resampling
runs only for the final stage. All stages fit the original inputs.

Per-frame stage failure freezes that frame for subsequent stages (status skipped,
zero updates), retaining its best valid map, while companions continue. Converged
and max_iterations outcomes permit the next stage. The final summary preserves
the originating failure status and sums update counts and phase timings across
stages; validation/orchestration overhead is recorded separately. Independent
stage datasets retain model-specific variables and differing pyramid schedules
without padding or comparing their losses. Callback `n_iterations` restart per
stage/level; progress counts completed stage/frame work units.

Identity is the default. Matrix-valued `initialization` aliases
`initial_transform`; supplying both is an error. Seeds are copied and returned
transforms describe the complete fit, not an increment. Linear fitting refines
the full seed rather than freezing a pre-transform.

- `center_geometry` aligns physical grid centers.
- `center_moments` uses original nonnegative intensities with positive mass.
  Native-pair rotation pivots follow the fixed intensity centroid; mixed fits
  retain the fixed geometric pivot. Do not supply manually logged images.
- `align_planes` aligns centers and unoriented normals before in-plane fitting;
  ordinary centering does not correct tilt.

Rigid seeds require proper rotations; affine seeds must be numerically
nonsingular and fitting preserves their determinant sign. A reflected affine
seed is permitted for linear affine fitting, not SyN. An implicit reference must
start at identity; use explicit fixed to fit every frame from a nonidentity seed.

State, optimizer clocks and stopping decisions are independent per frame. The
returned pose is the best valid trial, or the seed if no trial was valid. Invalid
metrics, insufficient overlap and invalid transforms are explicit statuses.
There is no minimum coverage percentage: two supported samples only make a metric
mathematically possible, not a reliable registration. Coverage is not confidence.

## Metric interface and mutual information

The metric boundary accepts moving/fixed samples and a shared boolean support
mask, returning a per-frame differentiable loss and usability flag. Geometry,
ROI construction, best-state selection, callbacks and stopping remain outside it.
Defaults retain global NCC for linear models and B-spline and local NCC for SyN.
Local NCC is available to every model with the shared `cc_radius`: global NCC
fits a smooth intensity gain, such as ultrasound depth attenuation, by
misaligning, and a B-spline even warps to imitate it. Its capture range is
about the window radius per pyramid level: on the ConfUSIus example a
full-resolution local-NCC rigid fit stalls at an 8.5-voxel offset, while a
4/2/1 pyramid or a global-NCC seed recovers it. Explicit global NCC also
operates on SyN's two halfway images. Mattes MI is linear-only:
its fixed-image kernel has no usable derivative for the fixed halfway pull.

MI maps each native fitting image's min/max to [0, 1] after its optional transform.
These full-image ranges include values outside masks and are fixed before pyramid
smoothing. Native offset subtraction precedes division for high-offset double
or integer images; an overflow-safe path handles opposite extreme intensities.
Original image values and final interpolation are independent of this conditioning.

The histogram follows [ITK Mattes MI](https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1MattesMutualInformationImageToImageMetricv4.html):
for `B` bins the padded coordinate is `u * (B - 4) + 2`. The fixed boxcar
assigns each sample to a single bin; the moving cubic B-spline weights four
neighboring bins. The joint histogram counts only supported sample pairs and
its marginals come from the same joint. The loss is negative MI in natural
logarithms. Nonconstant supported intensities are required on both sides.
The binning matches ITK for matched ranges and samples, not ITK's mask- or
sample-dependent range selection or its image-gradient and optimizer policies.

Histograms accumulate in spatial chunks of at most 4096 samples per frame.
Each sample generates four joint-bin entries regardless of the number of bins;
checkpointing recomputes those weights during backward. The estimator does not
randomly subsample the ROI. Diagnostics record bins, kernels, range policy and
objective units. Metric-specific stopping calibration, outlier handling and
real-data performance remain qualification work.

## ROI masks

`fixed_mask` and `moving_mask` are boolean VoxelData in independent physical grids.
Fixed masks are spatial-only; moving masks can be spatial/shared or follow the
recording's exact time labels. Physical queries use origin-free float64 geometry
and binary cell membership, with ITK-style half-integer rounding upwards. Masks
are evaluated on their original grids at each level and candidate transform;
they are not blurred or repeatedly resampled. Fixed ROI, moving ROI and image
support intersect before the metric calculation. Local CC uses that intersection
for all neighbourhood sums and for eligible window centres.

Linear fitting holds the fixed ROI stationary and pulls the moving ROI through
the complete physical matrix. SyN moves both ROIs through the two halfway maps,
including affine prealignment on the moving side. Hard ROI membership has no
autograd derivative. Image interpolation/smoothing and intensity conditioning
remain independent of the masks; outside-ROI intensities can influence smoothed
or interpolated boundary values. Initialization still uses the original images.

Masks apply to every stage and level. Frame isolation and skipped-stage rules
remain unchanged. Geometric output validity is not replaced by ROI support:
`roi_valid_fraction` reports native fixed-grid endpoint ROI/support intersection
separately, while `valid` continues to cover the complete resampled output.
Regularization can carry deformation outside the ROI; whole-field Jacobian
checks still apply. Empty/coarsely vanished ROIs fail explicitly and pyramid
fitting can retry at finer levels under its existing rules.

Reference choices were checked against
[ITK physical mask membership](https://github.com/InsightSoftwareConsortium/ITK/blob/main/Modules/Core/SpatialObjects/include/itkImageMaskSpatialObject.hxx)
and native masked global correlation. This is not a claim of full optimizer or
local-CC equivalence. FireANTs' inspected masked-CC path weights the loss map after
computing neighbourhood statistics; voxreg excludes masked neighbours from those
statistics. FireANTs also permits interpolated fractional mask channels, whereas
voxreg uses explicit binary membership. ANTsPy defaults to masks on the final
stage; voxreg deliberately applies shared masks throughout its explicit pipeline.

## Precision, output and execution

| Computation | Precision/policy |
| --- | --- |
| Fitting images and NCC/MI metrics | Float32; explicit double metric inputs retain double for checks |
| Physical geometry and linear pose parameters | Float64 |
| SyN fitting | Float32 working fields, origin-free field arithmetic and native PyTorch `grid_sample`; support checks retain float64 physical queries |
| SyN finalization | Float64 inversion, composition, validation and world displacement export; casting does not recover fitting precision |
| Smoothing | PyTorch in field dtype; CPU SyN regularizers use scaled float32, restoring the field dtype |
| Final interpolation | Original images, once; float64/integer inputs retain double; cubic always uses double until original-dtype restoration |

Float32 SyN fields were adopted because field composition, Jacobians, inversion
and backward passes, not NCC, dominated float64 cost (about 30% saved). Exact
axis permutations/reversals skip packed derivative tensors. CPU scaled-float32
smoothing applies only to the default sigma 1.5/0.5 kernels on nondifferentiable
calls; other sigmas use the field dtype.

Float32 NCC uses aligned global reductions and local pooling sums with
roundoff-aware variance guards. Local NCC window moments are raw sums, as in
FireANTs; preparation maps its inputs to [0, 1] so they do not cancel for bright
backgrounds. A per-frame mean shift made flat backgrounds sit at the float32 variance
guard, so batch-dependent rounding changed SyN results. SyN rejects lattices that become nonfinite or
singular in float32 working arithmetic rather than silently corrupting fields.
Independent moving/fixed intensity transforms affect fitting only; original
inputs are never modified. Preparation evaluates magnitude log1p/power in float64
before per-image metric conditioning and pyramids. Optional moving/fixed
winsorization uses native signed per-image NumPy linear percentiles before these
transforms; bounds include the full image outside masks and never affect native
moment weights or final resampling. Clipping is disabled by default and shared
across stages. No intensity reductions span
time or couple moving/fixed images; an implicit target copies the first transformed
moving frame. Explicit fixed scaling defaults independently to no transform.
Initialization precedes conditioning and stages always start from originals.
See [scaling semantics](README.md#fitting-intensity-scaling).
Integer results are rounded nearest-even and clipped;
integer inputs outside `[-2**53, 2**53]` are rejected.

Offline linear resampling uses native double-image/double-coordinate sampling on
CPU/CUDA, without fitting-only coordinate round trips. Single CPU volumes partition
query points over shared image storage; CUDA affine queries use separable coordinates
instead of a dense skinny matrix product. Fitting sampling is unchanged.

Optional final cubic B-spline interpolation uses a tensor-product cardinal
basis, degree three, in both 2D and 3D. A separable tridiagonal solve recovers
coefficients from `f[i] = (c[i-1] + 4*c[i] + c[i+1])/6`, with whole-sample mirror
boundaries `c[-1] = c[1]`, `c[n] = c[n-2]`. Singleton axes are constant. This
independent coefficient prefilter is neither image blurring nor an extra spatial
resampling; the mirror convention matches the documented
[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.map_coordinates.html)
and [ITK](https://docs.itk.org/projects/doxygen/en/stable/classitk_1_1BSplineInterpolateImageFunction.html)
B-spline boundary policy.

Coefficients are prepared once per native source batch. Per-frame offsets and
scales preserve small contrast around large DC values and protect intermediate
solves from overflow. Preparation and evaluation stay in torch float64 on the
selected device. Source-sized coefficient storage and bounded query chunks
limit temporary gather storage within each eager frame batch. There is no CUDA-to-CPU
interpolation fallback. Integer knots return original samples exactly.

Cubic stencil extension does not change geometric support or outside fills.
Floating overshoot is retained and checked against the original dtype's finite
range. Integer cubic samples, offset by the even background level and scaled,
within `4 * float64_epsilon * max(1, abs(sample))` of a half-integer are snapped to that half-integer before nearest-even rounding
and dtype clipping; this stabilizes exact ties against coefficient roundoff.
Floating outputs are not snapped. Fitting and displacement-field interpolation
remain linear. CPU/CUDA interpolation oracle checks pass; performance remains
unqualified. See [current validation](VALIDATION.md).

Output uses the fixed grid and moving intensity dtype/units/time labels. Spatial
pairs acquire no synthetic time axis. Out-of-bounds output is filled with the
original frame's minimum; `valid` identifies supported samples. Transform export
is opt-in: linear matrices or complete forward/inverse SyN displacement fields
on the fixed/moving grids, respectively.

Registration returns a native `xarray.DataTree`: `images` holds `registered` and
`valid`, `diagnostics` holds the summary, optional `forward`/`inverse` leaves
hold `transform`, and explicit pipelines add diagnostic leaves `stages/0`, etc.
Spatial geometry is node-local, allowing different image and map grids.
Displacement fields use canonical VoxelData order `(world_component, [time,] k, j, i)`;
resampling normalizes labelled component axes at its boundary for the sampler.
`voxeldata.save(result, path)` serializes the complete tree in one shared write.

Public registration and resampling default to `device="auto"`. A shared
preparation helper resolves that choice once per eager public call, or within each
lazy task, using CUDA availability before device allocations. Explicit CPU does not
query CUDA availability; unavailable explicit CUDA raises. Prepared registration
settings carry only a concrete CPU/CUDA choice, shared across all stages. Eager
linear/SyN diagnostics record that choice in `attrs["device"]`; lazy summary/stage
datasets expose per-frame `execution_device`. Resampling retains its image/mask
return contract.
CUDA execution errors and out-of-memory failures propagate; there is no retry or
implicit CPU migration. Eager outputs remain NumPy-backed on CPU; lazy results
project Dask blocks from one shared eager task per bounded time batch. Existing
benchmark adapters retain explicit devices.

`lazy.py` assembles complete source volumes, masks and maps without whole-recording
conversion, then reuses the eager model/stage dispatcher. Raw delayed array blocks
preserve shared graph keys through chained resampling; independently optimizing
xarray collections would clone fits. A shared reference dependency preserves
global first-frame behavior. Geometry/labels/options are validated before task
creation; numeric seeds, finite scans, moments and conditioning run within tasks.
Task-local devices, batch sizes, centers and timings are lazy diagnostic variables,
not prematurely computed attributes. Callbacks run on workers with global indices.

Lazy tasks follow the moving image's temporal chunks, falling back to time-chunked
maps/masks/seeds or an explicit batch size/one frame without temporal chunks.
Worker-local eager batching uses the existing CPU/CUDA policy unless explicitly
overridden, independently of task size. Auxiliary chunks cannot exceed the largest
primary task chunk; storage/prefetch memory remains scheduler-dependent.
Local file leases and distributed scheduler semaphores conservatively serialize
work per host CPU/physical GPU. One DataTree Zarr write shares images, masks, maps
and diagnostics without persisting the recording. Independent deferred Zarr writes
can clone fitting graphs. See [execution and storage contracts](README.md#lazy-recordings-and-resampling);
larger-than-RAM peak-memory qualification remains pending.

Eager automatic batching uses a CPU cap and conservative CUDA memory estimates;
`batch_size` overrides it. It is not an autotuner or an OOM retry. Full CPU outputs
and optional dense exports are not bounded by the batch size. Two equal-grid
float64 SyN world fields alone cost 12× float32 image storage.

The caps come from a CUDA sweep on an RTX 5080 Laptop GPU. On 1,024 real
1×145×80 slices, rigid and affine ran about 4× faster at batch 256 than at 32,
whereas SyN ran 1.36× slower at 256; a 32×40×48 volume control was fastest at 32
for every model, and SyN ran out of memory at 256. Linear slice pairs therefore
cap at 256, and SyN or volumes at 32. CUDA budgets are half of free plus reusable
memory, at 512 B/voxel for linear models and 1,536 or 3,072 B/voxel for planar
or volume SyN: conservative bounds from those controls, not allocator formulas.

Within a linear fitting batch, frames that stop (converged, failed or skipped)
keep their best state and leave the evaluated batch once at most half of it is
still active, so a few slow frames do not make finished frames pay for every
remaining update. Untransformed ROI samples, such as a linear fit's fixed mask,
are computed once per level. Dense SyN exports are evaluated in flat C-order
chunks of about 256 MiB device working set (240 B per voxel-frame budgeted),
written into one preallocated host float64 array.

Convergence uses a device-resident ITK-style window calculation, defaulting to
50 values and threshold `1e-6`. A window greater than a level's iteration budget
disables window-based convergence there. A batch stops before the next update
when all frames are finished. In mixed batches, only active frames advance.
Matching ITK's monitor does not mean matching its optimizer or final pose.

The monitor reproduces ITK v4's `WindowConvergenceMonitoringFunction<double>`:
it normalizes the window by the absolute energy accumulated since it started and
uses a float32 first-order B-spline fit with an endpoint shifted by 1e-4, so a
constant nonzero loss yields a small nonzero trend. `tests/data/convergence_itk.json`
stores native ITK outputs for windows 2/10/20/50; the
[C++ oracle](tests/data/itk_convergence_oracle/README.md) regenerates it.
The 1e-6 default replaced ITK's 1e-8 after a 120-frame real-slice calibration
(two recordings, CPU and CUDA, on the earlier float64-NCC rigid engine). It
stopped frames at a median of about 78 updates, within 0.007 px RMS and 1e-5
NCC² of 400-update controls. Windows of 10 or 20 lost up to 2e-4 NCC², and 1e-7
rarely stopped before 100 updates. The calibration covers rigid slices only, not
3D, affine or SyN. The window measures a recent objective trend, not pose
stationarity, so the best valid trial is returned.

Frame progress reports completed batches. The optional `callback` receives a
`RegistrationUpdate` with owned NumPy frame indices, update counts and trial
objectives, plus `get_images()` for on-demand trial images; it can add CUDA
synchronization and does not change best-valid return semantics.

## Registration entry and engine boundaries

`voxreg.register` is defined in registration.py. It creates an immutable internal
RegistrationSettings record, dispatches
explicit pipelines to stages.py, and validates/prepares single-model calls through
`run_stage`. This record is an execution detail, not a public reusable preset API.

Preparation hands a typed PreparedRegistration to `linear.run_linear` or
`syn.run_syn`. These workers consume resolved native images, geometry, seeds,
metrics and settings; they do not invoke the public registration API. The linear
optimizer remains module-private. Stage overrides use dataclasses.replace and
per-frame eligibility and the physical pivot pass explicitly between stages.
Results and shared status labels live in results.py; resampling reuses result
assembly and the batch policy without depending on an optimizer or public dispatcher.

Shared geometry, metric, ROI, sampling, field and pyramid helpers have explicit
module interfaces in their owning modules. Leading-underscore helpers remain
owned by the module implementing them; top-level public exports remain minimal.
This structural change does not alter interpolation, boundary support, physical
precision, optimizers, masks, convergence or output conventions.

## Code ownership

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

No backend registry or public precision/compiler switch is needed; the transform
types form a closed set that evaluation dispatches on. [Tests](tests/) own mathematical contracts;
[BENCHMARK.md](BENCHMARK.md) owns measurement policy. The long milestone
narratives and research reports remain in Git history: see the pre-cleanup
[design](https://github.com/confusius-tools/voxreg/blob/b396107a903fae62201594e38a54ee51fe11e7e5/DESIGN.md),
[validation](https://github.com/confusius-tools/voxreg/blob/b396107a903fae62201594e38a54ee51fe11e7e5/VALIDATION.md)
and [performance](https://github.com/confusius-tools/voxreg/blob/b396107a903fae62201594e38a54ee51fe11e7e5/PERFORMANCE.md)
guides, and the [research reports](https://github.com/confusius-tools/voxreg/tree/a914700/research)
last present at `a914700`.
