"""Public registration entry point, validation and model/stage dispatch."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from time import perf_counter
from typing import Literal

import dask
import numpy as np
import numpy.typing as npt
import torch
import xarray as xr

from voxreg.geometry import (
    VOXEL_DIMS,
    compute_center_positions,
    compute_plane_alignment,
    position_to_world,
    validate_registration_geometry,
)
from voxreg.interpolation import Interpolation
from voxreg.masks import (
    validate_masks,
)
from voxreg.metrics import Metric, validate_metric
from voxreg.parameterization import (
    configure_transform,
    validate_initial_transform_metadata,
    validate_matrices,
)
from voxreg.preparation import (
    IntensityScaling,
    PreparedRegistration,
    RegistrationSettings,
    choose_batch_size,
    get_learning_rate,
    prepare_fitting_images,
    resolve_device,
    validate_intensity_scaling,
    validate_winsorize_percentiles,
)
from voxreg.results import LinearFit, RegistrationUpdate
from voxreg.sampling import (
    Plane,
    SpatialGrid,
    make_grid,
    recover_initial_parameters,
)
from voxreg.stages import Stage
from voxreg.transforms import (
    Affine,
    Composite,
    Transform,
    get_time_coordinate,
    label_matrices,
)


def _fold_affines(transform: Transform) -> xr.DataArray:
    """Fold an affine or an all-affine composite into one matrix stack.

    Parameters
    ----------
    transform : Transform
        Initial fixed-world-to-moving-world pull.

    Returns
    -------
    xarray.DataArray
        Millimetre matrices, per frame when any member is.

    Raises
    ------
    TypeError
        If the transform has a nonlinear member.
    """
    if isinstance(transform, Affine):
        return transform.matrix
    members = transform.transforms if isinstance(transform, Composite) else ()
    if not members or not all(isinstance(m, Affine) for m in members):
        raise TypeError(
            "initial_transform must be an Affine or a Composite of Affines; "
            "nonlinear initial transforms are not supported."
        )
    matrices = [m.matrix for m in members if isinstance(m, Affine)]
    time = get_time_coordinate(matrices)
    count = 1 if time is None else len(time)
    folded = np.broadcast_to(np.eye(4), (count, 4, 4))
    for matrix in matrices:
        folded = folded @ validate_matrices(matrix, count)
    return label_matrices(folded if time is not None else folded[0], time)


def register(
    moving: xr.DataArray,
    fixed: xr.DataArray | None = None,
    *,
    transform: Literal["translation", "rigid", "affine", "syn", "bspline"]
    | Stage
    | Sequence[str | Stage] = "rigid",
    fixed_mask: xr.DataArray | None = None,
    moving_mask: xr.DataArray | None = None,
    initial_transform: Transform | npt.ArrayLike | xr.DataArray | None = None,
    initialization: Literal["center_geometry", "center_moments", "align_planes"]
    | npt.ArrayLike
    | xr.DataArray
    | None = None,
    moving_intensity_scaling: IntensityScaling = None,
    fixed_intensity_scaling: IntensityScaling = None,
    moving_winsorize_percentiles: Sequence[float] | None = None,
    fixed_winsorize_percentiles: Sequence[float] | None = None,
    metric: Literal["ncc", "local_ncc", "mi"] | None = None,
    mi_bins: int = 32,
    resample_interpolation: Interpolation = "linear",
    return_transforms: bool = False,
    batch_size: int | None = None,
    max_iterations: int | Sequence[int] = 100,
    shrink_factors: Sequence[int] = (1,),
    smoothing_sigmas: Sequence[float] = (0.0,),
    learning_rate: float | None = None,
    cc_radius: int = 2,
    syn_update_sigma: float = 1.5,
    syn_total_sigma: float = 0.5,
    bspline_mesh_size: int | Sequence[int] = 10,
    convergence_window_size: int = 50,
    convergence_minimum_value: float = 1e-6,
    device: Literal["auto", "cpu", "cuda"] = "auto",
    progress: Literal["auto"] | bool | Callable[[int, int], None] | None = "auto",
    callback: Callable[[RegistrationUpdate], None] | None = None,
    callback_interval: int = 10,
) -> xr.DataTree:
    """Register a volume or independent frames onto a fixed physical VoxelData grid.

    Parameters
    ----------
    moving : xarray.DataArray
        Finite real VoxelData: NumPy-backed (k, j, i) image pairs or NumPy/Dask
        (time, k, j, i) recordings. Dask-backed images/masks/seeds return lazy
        recording results; Dask inputs of a spatial pair are computed and the
        pair is registered eagerly.
        World coordinates may use VoxelData length units (m, cm, mm, um/µm, nm);
        fixed, moving and masks may use different units. Geometry is normalized
        to mm. Output images retain the fixed grid's native coordinates and units.
        Slice pairs use k=1; volume pairs require all spatial axes >= 2.
        Integer values must lie within [-2**53, 2**53] for exact float conversion.
    fixed : xarray.DataArray, optional
        Spatial-only VoxelData with independent shape, spacing, origin and
        orientation. Required for spatial-only moving input. For recordings,
        omission uses the first frame and preserves that reference exactly.
        Noncoplanar slice pairs require a plane-compatible seed or align_planes.
        Mixed slice/volume inputs sample the moving image on the native fixed grid.
    transform : str, Stage or sequence of str or Stage, default: "rigid"
        Translation/rigid/affine use 2/3/6 in-plane parameters for slice pairs,
        3/6/12 for volume pairs, and 3/6/9 for mixed slice/volume inputs.
        Euler belongs to the rigid family; the rigid model uses rotation vectors,
        not ITK's Euler optimizer parameterization. Affine refines the full linear
        map, including scale and shear, rather than freezing an affine prefix.
        SyN uses two smoothed compositive midpoint-to-image fields, with
        configurable local NCC and Gaussian field smoothing.
        It supports two k=1 planes or two volumes, not mixed-dimensional
        deformation. Its forward/inverse outputs are composites of the affine
        seed and a residual displacement field on the fixed grid. Working fields
        use float32; physical geometry, final inversion and exported
        displacements retain float64.
        B-spline fits a cubic `BSpline` on a control lattice spanning the
        fixed image (see `bspline_mesh_size`), with ITK `BSplineTransform`
        semantics, behind the affine seed, which stays fixed. Coefficients use
        per-frame Adam and the same mesh at every pyramid level; sampled
        Jacobians must stay positive. It has the same dimensional rules as SyN,
        and its forward output composes the affine seed and the B-spline.
        A nonempty sequence runs increasing-complexity stages (translation,
        rigid, affine, then syn or bspline), skipping models as needed. Repeated
        or reversed stages are rejected; SyN or B-spline must be last. Stage specifications override
        shared fitting options, while strings inherit them. Shared syn_ settings
        apply only to SyN in pipelines containing it. No preset is selected.
    fixed_mask : xarray.DataArray, optional
        Spatial-only boolean ROI VoxelData in its own physical grid. Only
        included sample centers contribute to fitting statistics. Does not
        modify output intensities, output validity or automatic initialization.
    moving_mask : xarray.DataArray, optional
        Boolean ROI VoxelData sampled through the complete moving pull. A
        spatial mask broadcasts over frames; a time-dependent mask must match
        moving time labels exactly. Its grid may differ from the moving image.
        Both masks restrict every stage/level. Masks are evaluated in physical
        space at each level without Gaussian smoothing. Image interpolation,
        intensity scaling and image-pyramid smoothing retain their usual rules;
        image values outside an ROI can influence interpolation near its boundary.
    initial_transform : Transform or array-like or xarray.DataArray, optional
        Model-compatible fixed-world-to-moving-world pull matrix in world z/y/x,
        such as a previous linear fit's `result.vr.forward`. Composites must
        contain only affines and are folded into one matrix per frame. Bare
        arrays use translations in mm. Labelled spatial_units may
        declare any supported length unit; translations are converted to mm.
        Shape (4, 4) broadcasts to all frames;
        (N, 4, 4) follows moving frame order. SyN accepts an orientation-preserving
        affine seed as its global prealignment, held fixed while the residual
        field is fitted; the result composite keeps it as its affine member.
        Nonlinear seeds are not supported. Labeled arrays must use
        (time, world_out, world_in) or (world_out, world_in); supplied axis/time
        labels must match. Copied, never modified, like ITK InitialTransform
        with InPlaceOff: initializes the optimized linear transform, not a frozen
        pre-transform. For SyN the global affine is fixed during field fitting,
        following the usual affine-then-SyN workflow. Rigid seeds require proper rotations (float32 roundoff
        within 1e-6 is normalized); translation seeds require an identity linear
        part. Affine seeds must pass the normalized determinant guard. Negative
        determinant affine seeds are supported, but fitting preserves their
        orientation sign. For two slices, seeds must map the fixed plane into the
        moving plane with the supported normal completion. Mixed affine seeds
        require unit orthogonal normal completion.
        For an implicit first-frame reference its initial transform must be identity;
        use explicit fixed to optimize every frame from a shared nonidentity pose.
    initialization : {"center_geometry", "center_moments", "align_planes"} or array-like, optional
        Named centering mode or model-compatible matrix seed, mutually exclusive
        with initial_transform. Matrices alias initial_transform with the same
        shape, world-coordinate, label and model requirements.
        Geometry aligns physical grid centers. Moments aligns
        original-intensity centers of gravity and uses the fixed centroid as the
        rotation center, including physical lever-arm scaling, following ITK.
        Moments requires nonnegative original values with positive mass in every
        image. Named modes estimate no rotation; the implicit reference stays
        exactly identity.
    moving_intensity_scaling : {"log1p", "sqrt"} or float, optional
        Fitting-only transform; not provided means no nonlinear transform.
        log1p uses ln(1 + abs(x)), preserving zeros without a floor or reference.
        Its compression depends on the absolute intensity scale. sqrt and
        positive finite numeric exponents use abs(x)**exponent.
        Signed input is allowed; magnitude transforms discard its sign.
        Transforms are evaluated in float64 before metric conditioning and
        float32 fitting. Power overflow raises ValueError; underflow rounds to zero.
        Numerical conditioning is independent per image/frame before batching,
        including outside masks; there is no recording-wide intensity reference.
        Original intensities drive initialization and final resampling.
        Pass native intensities rather than pretransformed moment weights.
    fixed_intensity_scaling : {"log1p", "sqrt"} or float, optional
        Independent transform of an explicit fixed image, with the same rules.
        Not provided means no transform, not inheritance from moving scaling.
        Without explicit fixed, the first-frame reference uses moving scaling;
        specifying this argument then is invalid.
        The implicit reference output remains exactly the original first frame.
    moving_winsorize_percentiles : sequence of float, optional
        Lower/upper percentiles on the 0-100 scale, with lower < upper; not
        provided disables clipping. For example (1, 99) clips each moving frame
        independently to its native signed-intensity percentiles, using NumPy's
        linear interpolation. Clip before magnitude/intensity transforms, metric
        conditioning and pyramids. Bounds include the full image outside ROIs.
        Native moment initialization and original-intensity resampling are unchanged.
        Constant clipped moving frames retain the usual invalid-metric handling.
    fixed_winsorize_percentiles : sequence of float, optional
        Independent clipping of an explicit fixed image; not provided disables
        clipping, without inheriting moving bounds. An implicit first-frame
        reference uses moving clipping; specifying fixed bounds then is invalid.
        A constant clipped fixed image raises ValueError. Percentile interpolation
        overflow raises ValueError rather than producing nonfinite fitting values.
        Both controls are shared across stages and do not modify input data.
    metric : {"ncc", "local_ncc", "mi"}, optional
        Fitting objective. If not provided, SyN uses rectangular local squared
        NCC and the other models global squared NCC. Explicit ncc selects global
        squared NCC and local_ncc local squared NCC with `cc_radius`, for any
        model. Local NCC tolerates intensities that vary smoothly across the
        image, such as depth attenuation, which global NCC can only fit by
        misaligning, but its capture range is about `cc_radius` voxels per
        pyramid level: seed it with a global fit or use a pyramid for large
        offsets. mi selects Mattes mutual information for translation,
        rigid, affine and bspline.
        MI maps each native fitting image's min/max to [0, 1] after intensity
        preprocessing and before pyramid smoothing. Ranges include intensities
        outside ROIs and stay fixed during fitting. Original intensities and
        final interpolation remain unchanged.
    mi_bins : int, default: 32
        Histogram bins for Mattes MI, from 5 through 256, including padding.
    resample_interpolation : {"linear", "nearest", "bspline"}, default: "linear"
        Final original-image resampling only; fitting always uses linear sampling.
        bspline uses prefiltered cubic B-splines with mirror boundaries in 2D and
        3D,
        computed on the selected device with float64 coefficients and queries.
        Floating outputs may overshoot the input intensity range. Integer outputs
        are rounded nearest-even and clipped to their dtype range. Unsupported
        points keep the existing frame-minimum fill and support mask. Nearest
        is suitable for labels, not automatically for integer intensities.
    return_transforms : bool, default: False
        Whether to return the forward and inverse transforms as the `forward` and
        `inverse` result groups, which are otherwise absent; fitting, resampling
        and diagnostics are unchanged. Read them with `result.vr.forward` and
        `result.vr.inverse`. Linear models return `Affine` matrices; SyN returns
        `Composite` transforms of the affine seed and a residual
        `DisplacementField` on the fixed grid; B-spline's forward composite holds
        a `BSpline` instead, and its inverse residual is a fixed-grid field.
        Warning: the two float64, three-component SyN residual fields require
        12x the uncompressed fixed-grid storage of a float32 recording (48 bytes
        per voxel versus 4). For example, a 525 MB recording on its own grid needs
        about 6.3 GB for fields alone. batch_size does not bound returned fields.
    batch_size : int, optional
        Maximum number of independent frames per resident optimization chunk.
        If not provided, it is chosen automatically: CPU uses up to 32 frames; CUDA uses
        available VRAM (including reusable Torch cache), the larger image size and
        a conservative method-specific working-set estimate with 50% headroom.
        Lazy tasks follow source time chunks; this option controls fitting batches
        within each task, not input chunk size. Not provided uses the existing
        CPU/CUDA policy inside workers. Without temporal Dask chunks, task sizes
        fall back to this explicit value or one frame.
        Eager performance caps are 256 for CUDA linear slice pairs, 32 for SyN or volumes;
        automatic CUDA batches round down to a power of two. diagnostics.attrs
        records the selected batch_size. This is not a runtime autotuner or a
        guarantee against OOM under concurrent allocations; one frame must fit.
        An explicit positive integer overrides this policy. Returned images/masks
        and opt-in transforms still require full-recording CPU storage.
    max_iterations : int or sequence of int, default: 100
        Maximum optimizer updates per frame at each pyramid level (Adam for
        linear models, smoothed compositive gradient descent for SyN). An integer
        repeats at every level; a sequence must match shrink_factors in length.
    shrink_factors : sequence of int, default: (1,)
        Positive integer downsampling factors, ordered coarse to fine
        (nonincreasing). Each axis retains at least two samples, except singleton
        slice axes, which remain singleton; SyN requires one or at least three. Levels stride the original grids
        starting at index zero; trailing samples may be omitted. The final factor
        need not be one: output always uses the original fixed grid.
    smoothing_sigmas : sequence of float, default: (0.0,)
        Finite, nonnegative Gaussian image smoothing standard deviations in mm,
        one per shrink factor. Each level is smoothed directly from the native
        prepared fitting images before downsampling, with replicated edges.
        Zero disables image smoothing. Schedules must be supplied explicitly;
        no multi-resolution preset or automatic antialiasing is selected.
    learning_rate : float, optional
        Step size in physically scaled parameters, so that a step of one moves
        points by about one voxel. Affine coefficients use minimum spacing
        divided by the fixed-domain RMS input-axis lever arm. Adam moves each
        parameter by about this amount per update until it nears the optimum.
        For SyN this bounds each halfway update's maximum voxel-coordinate norm.
        For B-spline it is the Adam step of coefficients in native fixed voxels.
        If not provided, 1.0 for translation and rigid, 0.5 for affine and 0.1
        for SyN and B-spline.
    cc_radius : int, default: 2
        Positive local NCC neighborhood radius in active voxel axes, using a
        uniformly weighted rectangular window of width 2 * cc_radius + 1.
        A radius of one is allowed but can give unstable local statistics.
        Applies wherever local NCC is the metric; other stages require the
        default value.
    syn_update_sigma : float, default: 1.5
        Finite, nonnegative Gaussian standard deviation in voxel units for
        smoothing each SyN gradient before update normalization and composition.
        Zero disables the smoothing but still fixes the field boundary, unlike
        ITK, which skips both. Applies only to SyN; other models require
        the default value. Units are current-level voxels, not mm. This is a
        standard deviation, not an ANTs variance.
    syn_total_sigma : float, default: 0.5
        Finite, nonnegative Gaussian standard deviation in voxel units for
        smoothing each accumulated SyN halfway field after composition.
        Zero disables the smoothing but still fixes the field boundary, unlike
        ITK, which skips both. Applies only to SyN; other models require
        the default value. Units are current-level voxels, not mm.
    bspline_mesh_size : int or sequence of int, default: 10
        B-spline mesh cells along k, j and i, or one count for every axis, as
        ITK's `transformDomainMeshSize`. The control lattice has `mesh + 3`
        points per axis and spans the fixed image's voxel edges; planes ignore
        the k count. Applies only to B-spline; other models require the default.
    convergence_window_size : int, default: 50
        ITK-style metric-history window, at least two values. A window larger
        than a level's iteration budget disables convergence checks at that level.
    convergence_minimum_value : float, default: 1e-6
        Stop when ITK's normalized B-spline improvement trend is at or below this
        nonnegative threshold. This is not a raw NCC difference or parameter step.
    device : {"auto", "cpu", "cuda"}, default: "auto"
        Auto selects CUDA when available, otherwise CPU, once per call. Explicit
        CPU bypasses CUDA selection; unavailable explicit CUDA is an error.
        CUDA execution errors, including out-of-memory, propagate without a CPU
        retry. The concrete device is recorded in diagnostics.attrs["device"]
        and in each stage's diagnostics for eager calls. Lazy calls resolve devices
        in workers and report per-frame execution_device variables. Lazy outputs
        stay Dask-backed; no CUDA errors are retried on CPU.
    progress : {"auto"} or bool or callable, default: "auto"
        Auto shows the frame bar only for multiple moving frames, remaining quiet
        for a spatial pair or a single-frame recording. True explicitly displays
        voxreg's Rich progress bar with frame counts, elapsed time and ETA even
        for a single pair.
        False or None disables reporting. A callable overrides the bar and
        receives ``(completed_frames, total_frames)`` after each batch's results
        reach the CPU, on either device. Counts include reference and failed frames,
        not optimizer updates. No preparation/final-assembly events are emitted.
        Callback exceptions propagate; reporting updates are outside stage timings.
        For pipelines, progress counts completed stage/frame work units, with
        total equal to frame count times stage count, including skipped frames.
        Local lazy graphs show one bar as complete source chunks finish, counting
        each fitted frame once across the full pipeline. The display starts at
        scheduling, after graph preparation. Lazy callables receive cumulative,
        nondecreasing counts as chunks finish in any order. Distributed clients
        use Dask's own progress tools; callable reports execute on workers and
        count only the work finished within each worker process.
    callback : callable, optional
        Live optimizer reporting, independent of frame progress. Receives a
        `RegistrationUpdate` for each chunk with owned NumPy arrays
        `frame_indices`, `n_iterations` and `objective`; indices follow moving
        frame order, and clocks count each frame's updates. Call
        `update.get_images()` for owned CPU `(fixed, moving, valid)` snapshots,
        shaped `(batch, *spatial)` on the current fitting pyramid grid with
        fitting intensity conditioning. Linear stages show the trial endpoint;
        SyN shows both trial halfway-space images. Images are copied only when
        requested, and the update is only valid during the call.
        For pyramid fitting, reports arrive coarse to fine within each batch;
        clocks reset at each level. Objectives from different levels are not
        comparable. Pipeline reports run stage by stage; clocks also reset at
        stage boundaries. Reports the initial trial, every callback_interval
        optimizer rounds, and the final trial. Stopped rows may repeat. Objective
        is the selected loss: negative NCC² (mean local NCC² for default SyN) or
        negative MI in nats, NaN for unusable variance/support; lower is better.
        Snapshots show trials; the returned best valid pose can differ. No history
        is retained unless the callback stores it. The callback runs synchronously
        on the fitting thread (inside workers for lazy recordings), so GUI updates
        must respect that thread. Exceptions propagate. CPU copies and CUDA
        synchronization are opt-in and included in optimization timing.
    callback_interval : int, default: 10
        Positive optimizer-round reporting cadence when callback is set. Set to 1
        for a diagnostic trace; throttle plot redraws separately. With no callback,
        no per-round host transfers are added.

    Returns
    -------
    xarray.DataTree
        VoxelData images at `images/registered` and `images/valid`, summary
        diagnostics at `diagnostics`, and optional transform groups at `forward`
        and `inverse`, read with `result.vr.forward` and `result.vr.inverse`.
        Transform groups are absent unless requested.
        Explicit pipelines retain stage diagnostics at `stages/0`, etc.
        Spatial-only input has no synthetic time label: linear matrices are
        (4, 4), SyN fields are (world_component, k, j, i). Both SyN residual
        fields use the fixed grid. Save the complete tree with `voxeldata.save`
        to share lazy fitting across all outputs without collecting them in RAM.
        Invalid frames retain their best
        valid transform, or the initial transform if no valid metric was observed.
        Motion diagnostics describe the full transform, not an increment.

    Raises
    ------
    TypeError
        If intensities, progress or return_transforms have unsupported types.
    ValueError
        If geometry, input values or numerical options are unsupported, including
        SyN on a fixed grid with exactly two samples along an axis at any
        pyramid level.

    Notes
    -----
    Optimization starts at initial_transform or the selected automatic seed
    (identity when neither is provided) in physical
    world space, not voxel coordinates. Sampling composes
    inverse(A_moving) @ T @ A_fixed, without pre-resampling the input. Rigid volumes
    use a centered axis-angle rotation vector (right-handed XYZ, stored z/y/x).
    Affine parameters are row-major deviations from identity plus physical center
    displacement; diagnostics report actual linear coefficients, not deviations.
    Pipelines initialize once, retain the physical pivot, and pass complete world
    matrices between linear stages and into terminal SyN. Every stage fits the
    original images; original intensities are sampled only for the final output.
    A failed frame stops its pipeline after that stage and retains its best valid
    map; subsequent stage diagnostics mark it skipped. Other frames continue.
    Converged and max_iterations statuses allow continuation. Summary status
    preserves the original failure; the stages subtree contains separate datasets
    so stages can have different pyramid schedules without padding or loss
    comparisons between models. An implicit first-frame reference stays unchanged.
    Slice pairs optimize only their intrinsic orthonormal i/j plane, leaving its normal
    fixed. Linear models share their optimizer; SyN shares preprocessing, physical
    sampling, output contracts and independent convergence monitoring.
    align_planes explicitly assumes corresponding sections: align centers and
    unoriented plane normals, then refine in-plane. Centering alone corrects
    parallel-plane offsets, not tilt. Translation cannot align nonparallel planes.
    Mixed slice/volume fitting always uses the caller's native fixed grid, without
    reversing roles or replicating slices. Rigid has six pose parameters. Affine
    retains nine tangent/translation parameters: unit orthogonal normal completion
    constrains the physical slice-to-volume map, inverted when moving is the slice.
    Unidentifiable affine normal scale/shear seeds are rejected. Mixed fits use the
    geometric fixed-image pivot; moments changes the seed, not that pivot.
    Mixed source support is half-open [-0.5, size-0.5) on every voxel axis, with
    border-clamped interpolation. A singleton axis has constant intensity over its
    finite voxel extent, not measured through-plane variation. An empty moving-slice
    support mask warns. valid_fraction and output_valid_fraction (when present)
    describe the same fixed-grid domain, not confidence or anatomical correctness.
    Swapping inputs changes the fitting problem and need not return inverse poses.
    Exported transforms retain the fixed-world-to-moving-world pull convention.
    Pyramid levels derive directly from the prepared native fitting images.
    Linear world matrices and both SyN halfway fields carry between levels;
    physical pivots remain fixed. Each level starts fresh optimizer and
    convergence state, with a new best-loss baseline. Failed/coarsely converged
    frames are retried at the next level. SyN field interpolation uses physical
    components without voxel-size scaling, zeros outside coarse field support
    and fixed native boundaries. Invalid interpolated fields are rejected with
    invalid_transform and zero residual fields before any finer-level retry.
    Native images are resampled only for final output, regardless of final shrink.
    SyN operates on two independent halfway fields and composes them through
    numerically estimated inverses. It returns the best usable halfway-metric
    state, not necessarily its last trial; endpoint ncc_squared is a separate
    diagnostic. Positive sampled Jacobians are enforced for accepted states but
    are not a proof of global invertibility; inverse_error reports two-sided
    residual-map error on the fixed virtual lattice, before the affine seed.
    SyN reports invalid_transform in two cases: a candidate update with a
    nonpositive sampled Jacobian stops the frame but keeps its best accepted
    fields, which are exported and resampled; a final composition failure
    discards the fields and falls back to the seed. Compare n_iterations or the
    exported residual to tell them apart.
    Separate arbitrary ITK-style pre-transform chains remain unsupported.
    Fewer than two valid sample centers flags insufficient overlap; zero/invalid
    variance flags an invalid metric. No fixed coverage percentage is required.
    valid_fraction reports coverage, not confidence: tiny overlaps can give
    misleading correlations or fail to identify the transform. Physical scaling
    uses minimum fixed spacing and RMS lever arms, not ITK's estimator.
    Affine candidates with normalized |determinant| <= 1e-8 or a changed orientation
    sign stop only that frame with invalid_transform, retaining its best valid pose.
    Normalization divides the linear map by its largest absolute entry first.
    This guard prevents numerical singularity, not implausible anatomical scaling.
    The default convergence threshold was calibrated on rigid slices, not affine
    models or general 3D.

    Convergence follows ITK v4's accumulated-absolute-energy normalization and
    first-order B-spline window gradient, checked before the next Adam update.
    Each frame has independent metric history, Adam moments, clock and stopping
    state. Before each update, one batch-wide status check determines whether
    any frame still needs fitting. On CUDA this synchronizes the stream.
    Fitting images, NCC/MI statistics and SyN working fields use float32 with native
    grid_sample fitting interpolation. Physical geometry and linear pose parameters
    use float64, as do final SyN inversion and exported displacements. Benchmark accuracy is measured against known
    truth independently for each device, not by cross-device map agreement.
    Original float64 and integer images are resampled in float64, other images in
    float32, then restored to their original dtype. Integer results use nearest-even
    rounding and range clipping. Metrics exclude invalid sample centers; outside
    output values use each original moving frame's minimum.
    """
    from voxreg.lazy import has_lazy_data, register_lazy

    if isinstance(initial_transform, Transform):
        initial_transform = _fold_affines(initial_transform)
    inputs = (moving, fixed, fixed_mask, moving_mask, initial_transform, initialization)
    if (
        isinstance(moving, xr.DataArray)
        and "time" not in moving.dims
        and has_lazy_data(*inputs)
    ):
        # A spatial pair is a single bounded fit; load all its inputs together.
        (
            moving,
            fixed,
            fixed_mask,
            moving_mask,
            initial_transform,
            initialization,
        ) = dask.compute(*inputs)
    settings = RegistrationSettings(
        fixed_mask=fixed_mask,
        moving_mask=moving_mask,
        initial_transform=initial_transform,
        initialization=initialization,
        moving_intensity_scaling=moving_intensity_scaling,
        fixed_intensity_scaling=fixed_intensity_scaling,
        moving_winsorize_percentiles=moving_winsorize_percentiles,
        fixed_winsorize_percentiles=fixed_winsorize_percentiles,
        metric=metric,
        mi_bins=mi_bins,
        resample_interpolation=resample_interpolation,
        return_transforms=return_transforms,
        batch_size=batch_size,
        max_iterations=max_iterations,
        shrink_factors=shrink_factors,
        smoothing_sigmas=smoothing_sigmas,
        learning_rate=learning_rate,
        cc_radius=cc_radius,
        syn_update_sigma=syn_update_sigma,
        syn_total_sigma=syn_total_sigma,
        bspline_mesh_size=bspline_mesh_size,
        convergence_window_size=convergence_window_size,
        convergence_minimum_value=convergence_minimum_value,
        device=device,
        progress=progress,
        callback=callback,
        callback_interval=callback_interval,
    )
    if has_lazy_data(
        moving, fixed, fixed_mask, moving_mask, initial_transform, initialization
    ):
        return register_lazy(moving, fixed, transform, settings)
    settings = replace(settings, device=resolve_device(device))
    return execute_registration(moving, fixed, transform, settings)


def execute_registration(
    moving: xr.DataArray,
    fixed: xr.DataArray | None,
    transform: str | Stage | Sequence[str | Stage],
    settings: RegistrationSettings,
) -> xr.DataTree:
    """Dispatch one eager recording batch through its complete model pipeline.

    Parameters
    ----------
    moving : xarray.DataArray
        Eager native recording or spatial image.
    fixed : xarray.DataArray, optional
        Shared native reference; not provided selects the first frame.
    transform : str or Stage or sequence of str or Stage
        Model pipeline.
    settings : RegistrationSettings
        Effective eager settings with a resolved device.

    Returns
    -------
    xarray.DataTree
        Complete eager outputs and diagnostics.

    Raises
    ------
    ValueError
        If a model or effective settings are invalid.
    """
    if isinstance(transform, Stage) or (
        isinstance(transform, Sequence) and not isinstance(transform, (str, bytes))
    ):
        from voxreg.stages import register_stages

        return register_stages(moving, fixed, transform, settings)
    if not isinstance(transform, str) or transform not in (
        "translation",
        "rigid",
        "affine",
        "syn",
        "bspline",
    ):
        raise ValueError(
            "transform must be translation, rigid, affine, syn or bspline. Euler transforms belong to the rigid family."
        )
    result = run_stage(moving, fixed, transform, settings)
    assert isinstance(result, xr.DataTree)
    return result


def run_stage(
    moving: xr.DataArray,
    fixed: xr.DataArray | None,
    transform: str,
    settings: RegistrationSettings,
    *,
    fit_only: bool = False,
    active_frames: npt.NDArray[np.bool_] | None = None,
    center_override: npt.NDArray[np.float64] | None = None,
    validate_only: bool = False,
) -> xr.DataTree | LinearFit | None:
    """Validate and prepare one model, then dispatch to its fitting engine.

    Parameters
    ----------
    moving : xarray.DataArray
        Original spatial image or recording.
    fixed : xarray.DataArray, optional
        Shared spatial reference; omitted uses the first recording frame.
    transform : str
        Single transform model for this stage.
    settings : RegistrationSettings
        Effective shared and stage-specific options.
    fit_only : bool, default: False
        Whether to retain only a linear handoff instead of resampling originals.
    active_frames : numpy.ndarray, optional
        Frames eligible to continue after earlier stages.
    center_override : numpy.ndarray, optional
        Physical world z/y/x pivot in mm retained from an earlier stage.
    validate_only : bool, default: False
        Whether to validate shared input contracts without preparing or fitting.

    Returns
    -------
    xarray.DataTree or LinearFit or None
        Complete outputs, linear handoff, or no result for validation-only calls.

    Raises
    ------
    TypeError
        If image, geometry or option types are unsupported.
    ValueError
        If input values, labels, geometry or numerical settings are invalid.
    """
    fixed_mask = settings.fixed_mask
    moving_mask = settings.moving_mask
    initial_transform = settings.initial_transform
    initialization = settings.initialization
    moving_intensity_scaling = settings.moving_intensity_scaling
    fixed_intensity_scaling = settings.fixed_intensity_scaling
    moving_winsorize_percentiles = settings.moving_winsorize_percentiles
    fixed_winsorize_percentiles = settings.fixed_winsorize_percentiles
    metric = settings.metric
    mi_bins = settings.mi_bins
    resample_interpolation = settings.resample_interpolation
    return_transforms = settings.return_transforms
    batch_size = settings.batch_size
    max_iterations = settings.max_iterations
    shrink_factors = settings.shrink_factors
    smoothing_sigmas = settings.smoothing_sigmas
    learning_rate = get_learning_rate(settings, transform)
    cc_radius = settings.cc_radius
    syn_update_sigma = settings.syn_update_sigma
    syn_total_sigma = settings.syn_total_sigma
    bspline_mesh_size = settings.bspline_mesh_size
    convergence_window_size = settings.convergence_window_size
    convergence_minimum_value = settings.convergence_minimum_value
    device = settings.device
    progress = settings.progress
    callback = settings.callback
    callback_interval = settings.callback_interval
    start = perf_counter()
    validate_metric(metric, mi_bins)
    if metric is None and transform == "syn":
        metric = "local_ncc"
    if metric != "local_ncc" and cc_radius != 2:
        raise ValueError(
            "cc_radius requires local NCC (metric='local_ncc', or SyN's default) when nondefault."
        )
    if metric == "mi" and transform == "syn":
        raise ValueError(
            "metric=mi is not supported for SyN: Mattes MI only differentiates the moving image. "
            "Use ncc or local_ncc for the SyN stage."
        )
    # SyN evaluates local NCC itself on its two halfway images.
    metric_function = (
        None
        if metric is None or (metric == "local_ncc" and transform == "syn")
        else Metric(metric, mi_bins, cc_radius)
    )
    from voxreg.pyramid import validate_schedule

    factors, sigmas, budgets = validate_schedule(
        shrink_factors, smoothing_sigmas, max_iterations
    )
    multiresolution = factors != (1,) or sigmas != (0.0,)
    max_iterations = budgets[0]
    validate_registration_geometry(moving)
    validate_masks(fixed_mask, moving_mask, moving)
    if not isinstance(transform, str) or transform not in (
        "translation",
        "rigid",
        "affine",
        "syn",
        "bspline",
    ):
        raise ValueError(
            "transform must be translation, rigid, affine, syn or bspline. Euler transforms belong to the rigid family."
        )
    spatial_input = moving.dims == VOXEL_DIMS
    if spatial_input:
        if fixed is None:
            raise ValueError("fixed is required for spatial-only input without time.")
        moving = moving.expand_dims(time=[0])
    implicit_fixed = fixed is None
    if fixed is None:
        fixed = moving.isel(time=0, drop=True)
    validate_registration_geometry(fixed)
    if fixed.dims != VOXEL_DIMS:
        raise ValueError("fixed must have dimensions (k, j, i), without time.")
    same_grid = moving.coords["z"].attrs["units"] == fixed.coords["z"].attrs[
        "units"
    ] and moving.xindexes["z"].equals(fixed.xindexes["z"])
    if transform in ("syn", "bspline") and (moving.sizes["k"] == 1) != (
        fixed.sizes["k"] == 1
    ):
        raise ValueError(
            "SyN and B-spline require two native k=1 planes or two 3D volumes; mixed-dimensional deformation is unsupported."
        )
    for name, data in (("moving", moving), ("fixed", fixed)):
        integer = np.issubdtype(data.dtype, np.integer)
        if not integer and not (
            np.issubdtype(data.dtype, np.floating) and data.dtype.itemsize <= 8
        ):
            raise TypeError(
                f"{name} intensities must be real integer or floating-point values up to float64."
            )
        if not validate_only and not np.isfinite(data.values).all():
            raise ValueError(f"{name} intensities must be finite.")
        if (
            not validate_only
            and integer
            and (int(data.values.min()) < -(2**53) or int(data.values.max()) > 2**53)
        ):
            raise ValueError(
                f"{name} integers must lie within [-2**53, 2**53] for exact floating-point representation."
            )
    if (
        "time" not in moving.coords
        or moving.time.dims != ("time",)
        or not moving.get_index("time").is_unique
    ):
        raise ValueError("moving must have unique one-dimensional time labels.")
    if (
        (batch_size is not None and (type(batch_size) is not int or batch_size < 1))
        or type(max_iterations) is not int
        or max_iterations < 1
    ):
        raise ValueError(
            "batch_size must be None or a positive integer; max_iterations must be a positive integer."
        )
    if type(convergence_window_size) is not int or convergence_window_size < 2:
        raise ValueError("convergence_window_size must be an integer of at least two.")
    if (
        not isinstance(convergence_minimum_value, (int, float, np.integer, np.floating))
        or isinstance(convergence_minimum_value, bool)
        or not np.isfinite(convergence_minimum_value)
        or convergence_minimum_value < 0
    ):
        raise ValueError("convergence_minimum_value must be finite and nonnegative.")
    if (
        not isinstance(learning_rate, (int, float, np.integer, np.floating))
        or isinstance(learning_rate, bool)
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive.")
    if type(cc_radius) is not int or cc_radius < 1:
        raise ValueError("cc_radius must be a positive integer.")
    for name, value in (
        ("syn_update_sigma", syn_update_sigma),
        ("syn_total_sigma", syn_total_sigma),
    ):
        if (
            not isinstance(value, (int, float, np.integer, np.floating))
            or isinstance(value, bool)
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and nonnegative (voxel units).")
    if transform != "syn" and (syn_update_sigma != 1.5 or syn_total_sigma != 0.5):
        raise ValueError(
            'syn_update_sigma and syn_total_sigma require transform="syn" when nondefault.'
        )
    from voxreg.bspline import validate_mesh_size

    validate_mesh_size(bspline_mesh_size)
    if transform != "bspline" and bspline_mesh_size != 10:
        raise ValueError(
            'bspline_mesh_size requires transform="bspline" when nondefault.'
        )
    validate_intensity_scaling(moving_intensity_scaling, "moving_intensity_scaling")
    validate_intensity_scaling(fixed_intensity_scaling, "fixed_intensity_scaling")
    if implicit_fixed and fixed_intensity_scaling is not None:
        raise ValueError("fixed_intensity_scaling requires an explicit fixed image.")
    validate_winsorize_percentiles(
        moving_winsorize_percentiles, "moving_winsorize_percentiles"
    )
    validate_winsorize_percentiles(
        fixed_winsorize_percentiles, "fixed_winsorize_percentiles"
    )
    if implicit_fixed and fixed_winsorize_percentiles is not None:
        raise ValueError(
            "fixed_winsorize_percentiles requires an explicit fixed image."
        )
    if resample_interpolation not in ("linear", "nearest", "bspline"):
        raise ValueError("resample_interpolation must be linear, nearest or bspline.")
    if (
        progress is not None
        and not isinstance(progress, bool)
        and not callable(progress)
        and not (isinstance(progress, str) and progress == "auto")
    ):
        raise TypeError(
            "progress must be True, False, None, 'auto', or a callable accepting (completed, total)."
        )
    if type(return_transforms) is not bool:
        raise TypeError("return_transforms must be a bool.")
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable or None.")
    if type(callback_interval) is not int or callback_interval < 1:
        raise ValueError("callback_interval must be a positive integer.")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda.")
    if initialization is not None and initial_transform is not None:
        raise ValueError("Use initialization or initial_transform, not both.")
    if initialization is not None:
        if isinstance(initialization, str):
            if initialization not in (
                "center_geometry",
                "center_moments",
                "align_planes",
            ):
                raise ValueError(
                    "initialization must be None, center_geometry, center_moments, align_planes or a model-compatible matrix."
                )
        else:
            if np.ndim(initialization) not in (2, 3):
                raise ValueError(
                    "initialization must be a model-compatible (4, 4) or (N, 4, 4) matrix, or a named mode."
                )
            initial_transform, initialization = initialization, None
    if initialization == "align_planes" and (
        fixed.sizes["k"] != 1 or moving.sizes["k"] != 1
    ):
        raise ValueError("align_planes is only defined for two k=1 slices.")
    validate_initial_transform_metadata(initial_transform, moving)
    if transform == "syn":
        for factor in factors:
            # SyN pins both halfway fields at the first and last sample of each
            # axis, so an axis with two samples at any level cannot deform.
            thin = [
                dim
                for dim in VOXEL_DIMS
                if 1 < fixed.sizes[dim]
                and len(range(0, fixed.sizes[dim], min(factor, fixed.sizes[dim] - 1)))
                < 3
            ]
            if thin:
                raise ValueError(
                    f"SyN needs one or at least three fixed samples along each axis at "
                    f"every pyramid level; axes {thin} have two at shrink factor "
                    f"{factor}. Use smaller shrink_factors or a linear transform."
                )
    if validate_only:
        return None
    if batch_size is None:
        batch_size = choose_batch_size(moving, fixed, transform, device)
    if isinstance(progress, str):
        progress = moving.sizes["time"] > 1
    center = center_override
    if initialization is not None:
        mode = "center_geometry" if initialization == "align_planes" else initialization
        fixed_position = compute_center_positions(fixed, mode, "fixed")[0]
        moving_positions = compute_center_positions(moving, mode, "moving")
        af, am = position_to_world(fixed), position_to_world(moving)
        fixed_offset = af[:3, :3] @ fixed_position
        initial_transform = np.broadcast_to(
            np.eye(4), (moving.sizes["time"], 4, 4)
        ).copy()
        # Subtract origins before local offsets to avoid common-large-origin cancellation.
        initial_transform[:, :3, 3] = (
            am[:3, 3] - af[:3, 3] + moving_positions @ am[:3, :3].T - fixed_offset
        )
        if initialization == "align_planes":
            rotation, _ = compute_plane_alignment(fixed, moving)
            initial_transform[:, :3, :3] = rotation
            initial_transform[:, :3, 3] -= (rotation - np.eye(3)) @ (
                af[:3, 3] + fixed_offset
            )
        if initialization == "center_moments" and (
            (fixed.sizes["k"] == 1) == (moving.sizes["k"] == 1)
        ):
            center = af[:3, 3] + fixed_offset
    # Double physical geometry/state keeps gradient reductions stable across chunk sizes.
    plane = make_grid(
        fixed,
        moving,
        device=device,
        dtype=torch.float64,
        center=center,
        plane_seed=initial_transform,
    )
    if (
        transform == "translation"
        and isinstance(plane, SpatialGrid)
        and plane.plane_rotation is not None
        and not np.allclose(plane.plane_rotation, np.eye(3), atol=1e-6, rtol=0)
    ):
        raise ValueError(
            "Translation cannot align nonparallel slice planes; choose rigid or affine."
        )
    plane = configure_transform(
        plane, fixed, "affine" if transform in ("syn", "bspline") else transform
    )
    initial = None
    if initial_transform is not None:
        initial = recover_initial_parameters(
            initial_transform, plane, moving.sizes["time"]
        )
        if implicit_fixed:
            # Zero in-plane parameters can still encode a flipped reference slice.
            flipped_reference = (
                isinstance(plane, SpatialGrid)
                and plane.plane_rotation is not None
                and not np.allclose(
                    plane.plane_rotation[0], np.eye(3), rtol=0, atol=1e-12
                )
            )
            if flipped_reference or not np.allclose(initial[0], 0, rtol=0, atol=1e-12):
                raise ValueError(
                    "The implicit reference initial_transform must be identity; supply explicit fixed otherwise."
                )
            initial[0] = 0
    planar = isinstance(plane, Plane) or plane.planar
    raw = moving.values[:, 0] if planar else moving.values
    fit, target = prepare_fitting_images(
        raw,
        fixed.values[0] if planar else fixed.values,
        moving_intensity_scaling,
        fixed_intensity_scaling,
        metric,
        implicit_fixed=implicit_fixed,
        moving_winsorize_percentiles=moving_winsorize_percentiles,
        fixed_winsorize_percentiles=fixed_winsorize_percentiles,
        allow_zero_moving=settings.allow_zero_moving,
    )
    timings = {
        "prepare": perf_counter() - start,
        "upload": 0.0,
        "optimize": 0.0,
        "resample_download": 0.0,
    }
    resolved = replace(
        settings,
        batch_size=batch_size,
        progress=progress,
        initialization=initialization,
    )
    prepared = PreparedRegistration(
        moving=moving,
        fixed=fixed,
        settings=resolved,
        transform=transform,
        plane=plane,
        fit=fit,
        target=target,
        initial=initial,
        metric_function=metric_function,
        timings=timings,
        factors=factors,
        sigmas=sigmas,
        budgets=budgets,
        multiresolution=multiresolution,
        spatial_input=spatial_input,
        implicit_fixed=implicit_fixed,
        same_grid=same_grid,
        active_frames=active_frames,
    )
    if transform == "syn":
        from voxreg.syn import run_syn

        return run_syn(prepared)
    if transform == "bspline":
        from voxreg.bspline import run_bspline

        return run_bspline(prepared)
    from voxreg.linear import run_linear

    return run_linear(prepared, fit_only=fit_only)
