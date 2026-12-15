"""Batched compositive greedy SyN, with two midpoint-to-image pull fields.

The midpoint fields are optimized independently (as in FireANTs); smoothed
physical updates compose with the accumulated maps. Inversion uses the ITK-style
field solver. No vendor implementation or optimizer source is transplanted.
"""

from dataclasses import replace
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr

from voxreg.convergence import WindowConvergence, count_active_frames
from voxreg.fields import (
    check_field,
    compose_fields,
    compute_jacobian_determinant,
    invert_final_field,
    make_field_grid,
    measure_norm,
)
from voxreg.fields import (
    smooth_field as _smooth_field,
)
from voxreg.interpolation import restore_image_dtype, select_resampling_dtype
from voxreg.masks import MetricMasks, get_mask_source
from voxreg.metrics import compute_global_ncc, compute_local_ncc
from voxreg.preparation import PreparedRegistration
from voxreg.progress import progress_bar
from voxreg.results import (
    STATUS_LABELS,
    RegistrationUpdate,
    build_output_template,
    build_result,
)
from voxreg.sampling import (
    build_world_matrices,
    make_grid,
    prepare_displaced_sampling,
    recover_initial_parameters,
    sample_prepared,
    sample_rigid,
    select_frame_grid,
)
from voxreg.transforms import (
    Affine,
    Composite,
    DisplacementField,
    label_displacement,
    label_matrices,
)


@lru_cache(maxsize=4)
def _build_cpu_smoothing_weights(sigma, dimensions):
    """Build cached CPU smoothing kernels for SyN's two fixed sigmas.

    Parameters
    ----------
    sigma : float
        Gaussian standard deviation, in voxels.
    dimensions : int
        Number of spatial axes, which is also the number of field components.

    Returns
    -------
    radius : int
        Kernel half-width, in voxels.
    weights : tuple of torch.Tensor
        One normalized depthwise kernel per axis, for grouped convolution over
        the field components.
    """
    radius = int(3 * sigma + 0.5)
    positions = torch.arange(-radius, radius + 1, dtype=torch.float32, device="cpu")
    kernel = torch.exp(-0.5 * (positions / sigma).square())
    kernel = kernel / kernel.sum()
    weights = []
    for axis in range(dimensions):
        shape = [1] * dimensions
        shape[axis] = len(kernel)
        weights.append(
            kernel.reshape(1, 1, *shape).expand(dimensions, 1, *shape).contiguous()
        )
    return radius, tuple(weights)


def smooth_field(field, grid, *, sigma):
    """Filter CPU SyN fields in scaled float32, preserving their storage dtype.

    Parameters
    ----------
    field : torch.Tensor
        Component-first float32 or float64 millimetre displacement field.
    grid : FieldGrid
        Resident physical field lattice and fixed boundary mask.
    sigma : float
        Gaussian standard deviation in voxel units.

    Returns
    -------
    torch.Tensor
        Same-dtype field with the same smoothing boundary and support conventions.
    """
    if (
        torch.compiler.is_compiling()
        or field.device.type != "cpu"
        or (torch.is_grad_enabled() and field.requires_grad)
        or sigma not in (0.5, 1.5)
    ):
        return _smooth_field(field, grid, sigma=sigma)
    check_field(field, grid)
    dimensions = len(grid.shape)
    radius, weights = _build_cpu_smoothing_weights(sigma, dimensions)
    scale = field.abs().flatten(1).amax(1).reshape(-1, 1, *([1] * dimensions))
    scale = scale.clamp_min(torch.finfo(field.dtype).tiny)
    result = (field / scale).float()
    convolution = F.conv2d if dimensions == 2 else F.conv3d
    for axis, weight in enumerate(weights):
        padding = [0] * (2 * dimensions)
        padding[2 * (dimensions - axis - 1) : 2 * (dimensions - axis)] = [
            radius,
            radius,
        ]
        result = convolution(
            F.pad(result, padding, mode="replicate"), weight, groups=dimensions
        )
    result = result.masked_fill(grid.boundary, 0)
    return result.clamp(-1, 1).to(field.dtype) * scale


def _compute_midpoint_loss(
    images,
    fixed_images,
    moving_sampler,
    fixed_sampler,
    uf,
    um,
    radius,
    metric_masks=None,
    parameters=None,
    metric_function=None,
):
    """Compute the differentiable halfway objective and common support.

    Parameters
    ----------
    images : torch.Tensor
        Moving fitting images, shaped (batch, *spatial).
    fixed_images : torch.Tensor
        Fixed fitting image, broadcastable to `images`.
    moving_sampler, fixed_sampler : tuple
        Prepared halfway sampling geometry for each side.
    uf, um : torch.Tensor
        Fixed- and moving-side halfway displacements, shaped
        (batch, components, *spatial).
    radius : int
        Local NCC window half-width, in voxels.
    metric_masks : MetricMasks, optional
        ROIs intersected with the support. If not provided, only geometric
        support is used.
    parameters : torch.Tensor, optional
        Centered affine seed parameters, needed when `metric_masks` is given.
    metric_function : callable, optional
        Alternative metric. If not provided, local NCC is used.

    Returns
    -------
    loss : torch.Tensor
        Per-frame objective, shaped (batch,); lower is better.
    meaningful : torch.Tensor
        Whether each frame's objective is statistically usable.
    valid : torch.Tensor
        Boolean samples shared by both halfway images.
    """
    moved, mv = sample_prepared(images, um, moving_sampler, fitting=True)
    stationary, fv = sample_prepared(fixed_images, uf, fixed_sampler, fitting=True)
    valid = mv & fv
    if metric_masks is not None:
        valid = metric_masks.apply(valid, parameters, um, uf)
    loss, meaningful = (
        compute_local_ncc(moved, stationary, valid, radius)
        if metric_function is None
        else metric_function(moved, stationary, valid)
    )
    return loss, meaningful, valid


def _build_candidate_fields(
    uf, um, gf, gm, grid, learning_rate, update_sigma, total_sigma
):
    """Build independent halfway updates and check their sampled Jacobians.

    Parameters
    ----------
    uf, um : torch.Tensor
        Current fixed- and moving-side halfway displacements.
    gf, gm : torch.Tensor
        Loss gradients with respect to `uf` and `um`.
    grid : FieldGrid
        Working field lattice.
    learning_rate : float
        Largest update displacement, in native voxels, after gradient
        normalization.
    update_sigma : float
        Gradient smoothing standard deviation, in voxels.
    total_sigma : float
        Composed-field smoothing standard deviation, in voxels.

    Returns
    -------
    uf, um : torch.Tensor
        Candidate halfway displacements.
    admissible : torch.Tensor
        Whether both candidates of each frame have finite, positive sampled
        Jacobian determinants.
    """
    broadcast = (slice(None),) + (None,) * (len(grid.shape) + 1)
    candidates = []
    for old, gradient in ((uf, gf), (um, gm)):
        gradient = smooth_field(torch.nan_to_num(gradient), grid, sigma=update_sigma)
        maximum = measure_norm(gradient, grid).flatten(1).amax(dim=1)
        scale = torch.where(
            maximum > 0,
            learning_rate / maximum.clamp_min(torch.finfo(uf.dtype).tiny),
            0,
        )
        delta = -gradient * scale[broadcast]
        candidate = compose_fields(old, delta, grid)
        candidate = smooth_field(candidate, grid, sigma=total_sigma)
        candidates.append(candidate)
    admissible = uf.new_ones((len(uf),), dtype=torch.bool)
    for candidate in candidates:
        determinant = compute_jacobian_determinant(candidate, grid)
        admissible = (
            admissible
            & torch.isfinite(determinant).flatten(1).all(dim=1)
            & (determinant.flatten(1).amin(dim=1) > 0)
        )
    return candidates[0], candidates[1], admissible


# The halfway fields need gradients even when the caller disables gradient tracking.
@torch.enable_grad()
def _fit(
    images,
    target,
    plane,
    grid,
    fixed_plane,
    parameters,
    reference,
    *,
    max_iterations,
    learning_rate,
    convergence_window_size,
    convergence_minimum_value,
    update_sigma,
    total_sigma,
    radius,
    callback,
    callback_interval,
    initial_fields=None,
    finalize=True,
    active_frames=None,
    metric_masks=None,
    metric_function=None,
):
    """Fit independent halfway fields and finalize their best valid state in double.

    Parameters
    ----------
    images : torch.Tensor
        Moving fitting images, shaped (batch, *spatial).
    target : torch.Tensor
        Fixed fitting image, shaped (*spatial).
    plane : Plane or SpatialGrid
        Batch geometry of the affine seed pulls.
    grid : FieldGrid
        Physical field lattice on the fixed grid.
    fixed_plane : Plane or SpatialGrid
        Identity geometry for sampling the fixed image.
    parameters : torch.Tensor
        Centered affine seed parameters, shaped (batch, n_parameters).
    reference : torch.Tensor
        Boolean frames preserved exactly as the reference.
    max_iterations : int
        Update budget per frame.
    learning_rate : float
        Largest update displacement, in native voxels.
    convergence_window_size : int
        Loss samples in each convergence window.
    convergence_minimum_value : float
        Window convergence threshold.
    update_sigma, total_sigma : float
        Gradient and composed-field smoothing standard deviations, in voxels.
    radius : int
        Local NCC window half-width, in voxels.
    callback : callable, optional
        Receives steps, losses and an image loader during fitting.
    callback_interval : int
        Updates between callback reports.
    initial_fields : tuple of torch.Tensor, optional
        Fixed- and moving-side halfway displacements to start from. If not
        provided, fitting starts from zero fields.
    finalize : bool, default: True
        Whether to invert, compose and validate the best fields in float64.
    active_frames : torch.Tensor, optional
        Boolean frames to fit; others are marked skipped. If not provided,
        every non-reference frame is fitted.
    metric_masks : MetricMasks, optional
        ROIs intersected with halfway support.
    metric_function : callable, optional
        Alternative metric. If not provided, local NCC is used.

    Returns
    -------
    forward : torch.Tensor
        Best fixed-to-moving residual displacement, or the halfway fixed-side
        field when `finalize` is false.
    inverse : torch.Tensor
        Best moving-to-fixed residual displacement, or the halfway moving-side
        field when `finalize` is false.
    steps : torch.Tensor
        Updates taken by each frame.
    status : torch.Tensor
        Integer status code of each frame.
    objective : torch.Tensor
        Objective at the best fields, NaN where unusable.
    error : torch.Tensor or None
        Largest inverse-consistency residual norm per frame, in voxels; not
        provided when `finalize` is false.
    min_jacobian : torch.Tensor or None
        Smallest sampled forward Jacobian determinant per frame, one for
        zeroed inadmissible frames; not provided when `finalize` is false.
    """
    physical_grid = grid
    # Only origin-free working field arithmetic is reduced; export geometry stays double.
    grid = replace(
        grid,
        inverse_lattice=grid.inverse_lattice.float(),
        indices=grid.indices.float(),
        half=grid.half.float(),
        voxel_scale=None if grid.voxel_scale is None else grid.voxel_scale.float(),
    )
    if (
        not torch.isfinite(grid.inverse_lattice).all()
        or torch.linalg.det(grid.inverse_lattice.double()) == 0
    ):
        raise ValueError(
            "SyN working lattice must remain finite and nonsingular in float32."
        )
    b = len(images)
    shape = (b, len(grid.shape), *grid.shape)
    if initial_fields is None:
        uf = torch.zeros(
            shape, dtype=torch.float32, device=images.device, requires_grad=True
        )
        um = torch.zeros_like(uf, requires_grad=True)
        seed_valid = torch.ones(b, dtype=torch.bool, device=images.device)
    else:
        seed_valid = torch.ones(b, dtype=torch.bool, device=images.device)
        for field in initial_fields:
            determinant = compute_jacobian_determinant(field.double(), physical_grid)
            seed_valid &= (
                torch.isfinite(field).flatten(1).all(1)
                & torch.isfinite(determinant).flatten(1).all(1)
                & (determinant.flatten(1).amin(1) > 0)
            )
        mask = (seed_valid & ~reference).reshape(b, *([1] * (len(grid.shape) + 1)))
        uf, um = (
            torch.where(mask, field.float(), 0).detach().requires_grad_(True)
            for field in initial_fields
        )
    bf, bm = uf.detach().clone(), um.detach().clone()
    best_loss = uf.new_full((b,), torch.inf)
    steps = torch.zeros(b, dtype=torch.int64, device=images.device)
    axes = tuple(range(1, images.ndim))
    constant = images.amax(dim=axes) == images.amin(dim=axes)
    status = torch.where(reference, 4, torch.where(constant, 3, 0))
    if metric_masks is not None:
        status = torch.where(reference, 4, 0)
    status = torch.where(~seed_valid & ~reference, 6, status)
    if active_frames is not None:
        status = torch.where(~active_frames & ~reference, 7, status)
    fixed_parameters = parameters.new_zeros((b, len(fixed_plane.parameter_scale)))
    fixed_images = target.expand(b, *target.shape)
    moving_sampler = prepare_displaced_sampling(images, parameters, plane)
    fixed_sampler = prepare_displaced_sampling(
        fixed_images, fixed_parameters, fixed_plane
    )
    monitor = (
        WindowConvergence(b, convergence_window_size, images.device)
        if convergence_window_size <= max_iterations
        else None
    )
    broadcast = (slice(None),) + (None,) * (len(grid.shape) + 1)
    for iteration in range(max_iterations + 1):
        loss, meaningful, valid = _compute_midpoint_loss(
            images,
            fixed_images,
            moving_sampler,
            fixed_sampler,
            uf,
            um,
            radius,
            metric_masks=metric_masks,
            parameters=parameters,
            metric_function=metric_function,
        )
        good = meaningful & torch.isfinite(loss) & ~constant
        with torch.no_grad():
            active = status == 0
            overlap = valid.sum(dim=axes) > 1
            status = torch.where(active & ~overlap, 2, status)
            status = torch.where(active & overlap & ~good, 3, status)
            improved = (status == 0) & good & (loss < best_loss)
            bf = torch.where(improved[broadcast], uf.detach(), bf)
            bm = torch.where(improved[broadcast], um.detach(), bm)
            best_loss = torch.where(improved, loss.detach(), best_loss)
        # An unusable trial can finish the batch before any field update.
        finished = iteration == max_iterations or count_active_frames(status) == 0
        if callback is not None and (finished or iteration % callback_interval == 0):

            def load_images(uf=uf, um=um, valid=valid):
                """Sample both trial halfway-space images on request.

                Parameters
                ----------
                uf, um : torch.Tensor
                    Trial halfway displacements, bound at definition time.
                valid : torch.Tensor
                    Trial support, bound at definition time.

                Returns
                -------
                stationary : torch.Tensor
                    Fixed image pulled to halfway space.
                moved : torch.Tensor
                    Moving images pulled to halfway space.
                valid : torch.Tensor
                    Boolean support shared by both images.
                """
                with torch.no_grad():
                    moved, _ = sample_prepared(images, um, moving_sampler, fitting=True)
                    stationary, _ = sample_prepared(
                        fixed_images, uf, fixed_sampler, fitting=True
                    )
                return stationary, moved, valid.detach()

            callback(steps, torch.where(good, loss.detach(), torch.nan), load_images)
        if finished:
            break
        gf, gm = torch.autograd.grad(torch.where(status == 0, loss, 0).sum(), (uf, um))
        with torch.no_grad():
            finite = torch.isfinite(gf).flatten(1).all(dim=1) & torch.isfinite(
                gm
            ).flatten(1).all(dim=1)
            status = torch.where((status == 0) & ~finite, 3, status)
            active = status == 0
            if monitor is not None:
                trend = monitor.update(loss, active)
                status = torch.where(
                    active & (trend <= convergence_minimum_value), 1, status
                )
            active = status == 0
            candidate_f, candidate_m, admissible = _build_candidate_fields(
                uf, um, gf, gm, grid, learning_rate, update_sigma, total_sigma
            )
            steps = steps + active
            status = torch.where(active & ~admissible, 6, status)
            uf = torch.where((status == 0)[broadcast], candidate_f, uf)
            um = torch.where((status == 0)[broadcast], candidate_m, um)
        uf = uf.detach().requires_grad_(True)
        um = um.detach().requires_grad_(True)
    # The final trial's autograd graph is never used; free it before finalizing.
    del loss, meaningful, valid, good
    if not finalize:
        with torch.no_grad():
            objective, meaningful, _ = _compute_midpoint_loss(
                images,
                fixed_images,
                moving_sampler,
                fixed_sampler,
                bf,
                bm,
                radius,
                metric_masks=metric_masks,
                parameters=parameters,
                metric_function=metric_function,
            )
            objective = torch.where(meaningful & ~constant, objective, torch.nan)
        return (
            bf.detach(),
            bm.detach(),
            steps,
            torch.where(status == 0, 5, status),
            objective,
            None,
            None,
        )
    with torch.no_grad():
        # Final inversion, validation and exported displacements retain double arithmetic.
        grid = physical_grid
        bf, bm = bf.double(), bm.double()
        fi, _ = invert_final_field(bf, grid)
        mi, _ = invert_final_field(bm, grid)
        forward = compose_fields(bm, fi, grid)
        inverse = compose_fields(bf, mi, grid)
        determinant = compute_jacobian_determinant(forward, grid)
        inverse_det = compute_jacobian_determinant(inverse, grid)
        admissible = (
            torch.isfinite(forward).flatten(1).all(dim=1)
            & torch.isfinite(inverse).flatten(1).all(dim=1)
            & (determinant.flatten(1).amin(dim=1) > 0)
            & (inverse_det.flatten(1).amin(dim=1) > 0)
        )
        status = torch.where(~admissible, 6, status)
        forward = torch.where(admissible[broadcast], forward, 0)
        inverse = torch.where(admissible[broadcast], inverse, 0)
        bf = torch.where(admissible[broadcast], bf, 0)
        bm = torch.where(admissible[broadcast], bm, 0)
        left = (
            measure_norm(compose_fields(forward, inverse, grid), grid)
            .flatten(1)
            .amax(dim=1)
        )
        right = (
            measure_norm(compose_fields(inverse, forward, grid), grid)
            .flatten(1)
            .amax(dim=1)
        )
        objective, meaningful, _ = _compute_midpoint_loss(
            images,
            fixed_images,
            moving_sampler,
            fixed_sampler,
            bf,
            bm,
            radius,
            metric_masks=metric_masks,
            parameters=parameters,
            metric_function=metric_function,
        )
        objective = torch.where(meaningful & ~constant, objective, torch.nan)
        status = torch.where(status == 0, 5, status)
        # Zeroed inadmissible fields are identities, whose determinant is one.
        min_jacobian = torch.where(admissible, determinant.flatten(1).amin(dim=1), 1)
    return (
        forward,
        inverse,
        steps,
        status,
        objective,
        torch.maximum(left, right),
        min_jacobian,
    )


def _fit_pyramid(
    images,
    target,
    plane,
    grid,
    fixed_plane,
    parameters,
    reference,
    *,
    moving,
    fixed,
    schedule,
    records,
    **options,
):
    """Carry both physical halfway maps between levels, then finalize natively.

    Parameters
    ----------
    images, target, plane, grid, fixed_plane, parameters, reference
        Native-grid inputs, as for `fit`.
    moving : xarray.DataArray
        Moving VoxelData of the batch, used to build each level's grid.
    fixed : xarray.DataArray
        Fixed VoxelData, used to build each level's grid.
    schedule : tuple of tuple
        Shrink factors, smoothing sigmas in mm and update budgets per level.
    records : list of dict
        Receives this batch's per-level steps, statuses and objectives.
    **options
        Remaining `fit` options shared by every level.

    Returns
    -------
    forward, inverse, steps, status, objective, error, min_jacobian
        As for `fit`, with `steps` summed over levels and a status that keeps
        native finalization failures.
    """
    from voxreg.parameterization import configure_transform
    from voxreg.pyramid import make_level, resize_halfway

    factors, sigmas, budgets = schedule
    matrices = build_world_matrices(parameters.cpu().numpy(), plane)
    fields = None
    previous_grid = None
    level_steps, level_status, level_objectives = [], [], []
    metric_masks = options.get("metric_masks")
    for factor, sigma, budget in zip(factors, sigmas, budgets, strict=True):
        level_images, level_moving = make_level(images, moving, factor, sigma)
        level_target, level_fixed = make_level(target[None], fixed, factor, sigma)
        geometry = configure_transform(
            make_grid(
                level_fixed,
                level_moving,
                device=str(images.device),
                center=plane.center,
                plane_seed=matrices,
            ),
            level_fixed,
            "affine",
        )
        level_grid = make_field_grid(level_fixed, device=str(images.device))
        fixed_geometry = make_grid(level_fixed, level_fixed, device=str(images.device))
        if fields is not None:
            assert previous_grid is not None
            fields = tuple(
                resize_halfway(field, previous_grid, level_grid) for field in fields
            )
        seed = torch.tensor(
            recover_initial_parameters(matrices, geometry, len(images)),
            device=images.device,
        )
        level_masks = (
            None
            if metric_masks is None
            else MetricMasks(*metric_masks.sources, level_fixed, geometry)
        )
        uf, um, steps, status, objective, _, _ = _fit(
            level_images,
            level_target[0],
            geometry,
            level_grid,
            fixed_geometry,
            seed,
            reference,
            **{**options, "max_iterations": budget, "metric_masks": level_masks},
            initial_fields=fields,
            finalize=False,
        )
        fields, previous_grid = (uf, um), level_grid
        level_steps.append(steps.cpu().numpy())
        level_status.append(STATUS_LABELS[status.cpu().numpy()])
        level_objectives.append(objective.cpu().numpy())
    records.append(
        {
            "n_iterations": np.stack(level_steps, axis=1),
            "status": np.stack(level_status, axis=1),
            "objective": np.stack(level_objectives, axis=1),
        }
    )
    assert fields is not None and previous_grid is not None
    fields = tuple(resize_halfway(field, previous_grid, grid) for field in fields)
    # Only finalization uses the native lattice; no additional optimizer update.
    final_options = {
        **options,
        "max_iterations": 0,
        "callback": None,
    }
    forward, inverse, _, native_status, _, error, min_jacobian = _fit(
        images,
        target,
        plane,
        grid,
        fixed_plane,
        parameters,
        reference,
        **final_options,
        initial_fields=fields,
    )
    status = torch.where(native_status == 6, native_status, status)
    return (
        forward,
        inverse,
        torch.as_tensor(np.sum(level_steps, axis=0), device=images.device),
        status,
        objective,
        error,
        min_jacobian,
    )


def run_syn(prepared: PreparedRegistration) -> xr.DataTree:
    """Fit a prepared SyN model and assemble affine-plus-residual transforms.

    Parameters
    ----------
    prepared : PreparedRegistration
        Validated native images, physical geometry, seed and resolved settings.

    Returns
    -------
    xarray.DataTree
        Original intensities, support, optional composite transforms and diagnostics.

    Raises
    ------
    ValueError
        If the affine seed does not preserve orientation.
    """
    settings = prepared.settings
    batch_size = settings.batch_size
    convergence_minimum_value = settings.convergence_minimum_value
    convergence_window_size = settings.convergence_window_size
    device = settings.device
    fixed_mask = settings.fixed_mask
    interpolation = settings.resample_interpolation
    learning_rate = settings.learning_rate
    callback = settings.callback
    callback_interval = settings.callback_interval
    moving_mask = settings.moving_mask
    progress = settings.progress
    return_transforms = settings.return_transforms
    active_frames = prepared.active_frames
    fit = prepared.fit
    fixed = prepared.fixed
    implicit_fixed = prepared.implicit_fixed
    initial = prepared.initial
    metric_function = prepared.metric_function
    moving = prepared.moving
    plane = prepared.plane
    same_grid = prepared.same_grid
    spatial_input = prepared.spatial_input
    target = prepared.target
    timings = prepared.timings
    assert batch_size is not None
    max_iterations = prepared.budgets[0]
    update_sigma = float(settings.syn_update_sigma)
    total_sigma = float(settings.syn_total_sigma)
    radius = settings.syn_cc_radius
    schedule = (
        (prepared.factors, prepared.sigmas, prepared.budgets)
        if prepared.multiresolution
        else None
    )

    grid = make_field_grid(fixed, device=device)
    fixed_plane = make_grid(fixed, fixed, device=device)
    planar = len(grid.shape) == 2
    raw = moving.values[:, 0] if planar else moving.values
    axes = tuple(range(1, raw.ndim))
    dtype = select_resampling_dtype(raw.dtype, interpolation)
    initial = (
        np.zeros((len(raw), len(plane.parameter_scale))) if initial is None else initial
    )
    matrices = build_world_matrices(initial, plane)
    if np.any(np.linalg.det(matrices[:, :3, :3]) <= 0):
        raise ValueError("SyN affine seeds must preserve orientation.")
    outputs, masks = [], []
    # Batches write finished field chunks here, avoiding host concatenations.
    forward_values = np.empty((len(raw), 3, *grid.shape)) if return_transforms else None
    inverse_values = np.empty((len(raw), 3, *grid.shape)) if return_transforms else None
    clocks, statuses, objectives = [], [], []
    inverse_errors, jacobians, nccs = [], [], []
    level_records = []
    metric_overlaps = []
    with progress_bar("Registering frames", len(raw), show=progress is True) as advance:
        for first in range(0, len(raw), batch_size):
            last = min(first + batch_size, len(raw))
            batch_grid = select_frame_grid(plane, first, last)
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            images = torch.tensor(fit[first:last], device=device)
            stationary = torch.tensor(target, device=device)
            parameters = torch.tensor(initial[first:last], device=device)
            reference = torch.zeros(last - first, dtype=torch.bool, device=device)
            if implicit_fixed and first == 0:
                reference[0] = True
            if device == "cuda":
                torch.cuda.synchronize()
            timings["upload"] += perf_counter() - start

            def report(steps, loss, load_images, first=first, last=last):
                """Report owned CPU arrays with recording-wide frame indices.

                Parameters
                ----------
                steps : torch.Tensor
                    Updates taken by each frame at the current level.
                loss : torch.Tensor
                    Trial objective of each frame, NaN where unusable.
                load_images : callable
                    Returns device halfway images and support on request.
                first, last : int
                    Recording-wide frame range of the batch, bound at definition.
                """
                assert callback is not None

                def get_images():
                    """Copy trial halfway-space snapshots to the CPU on request.

                    Returns
                    -------
                    fixed : numpy.ndarray
                        Fixed image in halfway space for each frame.
                    moving : numpy.ndarray
                        Trial moving image in halfway space for each frame.
                    valid : numpy.ndarray
                        Boolean support of each frame.
                    """
                    stationary, moved, valid = load_images()
                    return (
                        stationary.cpu().numpy().copy(),
                        moved.cpu().numpy().copy(),
                        valid.cpu().numpy().copy(),
                    )

                callback(
                    RegistrationUpdate(
                        np.arange(first, last, dtype=np.int64),
                        steps.cpu().numpy().copy(),
                        loss.double().cpu().numpy().copy(),
                        get_images,
                    )
                )

            start = perf_counter()
            metric_masks = None
            if fixed_mask is not None or moving_mask is not None:
                metric_masks = MetricMasks(
                    get_mask_source(fixed_mask, device),
                    get_mask_source(moving_mask, device, first, last),
                    fixed,
                    batch_grid,
                )
            fit_method = _fit_pyramid if schedule is not None else _fit
            pyramid_options = (
                {
                    "moving": moving.isel(time=slice(first, last)),
                    "fixed": fixed,
                    "schedule": schedule,
                    "records": level_records,
                }
                if schedule is not None
                else {}
            )
            forward, inverse, steps, status, objective, error, min_jacobian = (
                fit_method(
                    images,
                    stationary,
                    batch_grid,
                    grid,
                    fixed_plane,
                    parameters,
                    reference,
                    max_iterations=max_iterations,
                    learning_rate=learning_rate,
                    convergence_window_size=convergence_window_size,
                    convergence_minimum_value=convergence_minimum_value,
                    update_sigma=update_sigma,
                    total_sigma=total_sigma,
                    radius=radius,
                    metric_function=metric_function,
                    callback=report if callback is not None else None,
                    callback_interval=callback_interval,
                    **(
                        {
                            "active_frames": torch.tensor(
                                active_frames[first:last], device=device
                            )
                        }
                        if active_frames is not None
                        else {}
                    ),
                    **pyramid_options,
                    **(
                        {"metric_masks": metric_masks}
                        if metric_masks is not None
                        else {}
                    ),
                )
            )
            if device == "cuda":
                torch.cuda.synchronize()
            timings["optimize"] += perf_counter() - start
            start = perf_counter()
            with torch.no_grad():
                original = torch.tensor(
                    np.ascontiguousarray(raw[first:last], dtype=dtype), device=device
                )
                sampled, valid = sample_rigid(
                    original,
                    parameters,
                    batch_grid,
                    displacement=forward,
                    interpolation=interpolation,
                )
                fills = original.amin(dim=axes).reshape(
                    last - first, *([1] * len(axes))
                )
                sampled = torch.where(valid, sampled, fills)
                if implicit_fixed:
                    index = (slice(None),) + (None,) * len(axes)
                    sampled = torch.where(reference[index], original, sampled)
                    valid = valid | reference[index]
                values = sampled.cpu().numpy()
                outputs.append(restore_image_dtype(values, raw.dtype, interpolation))
                masks.append(valid.cpu().numpy())
                if return_transforms:
                    assert forward_values is not None and inverse_values is not None
                    # Residuals use the plane basis on slices; exports use z/y/x.
                    forward_values[first:last] = (
                        torch.einsum("ic,bc...->bi...", grid.basis, forward)
                        .cpu()
                        .numpy()
                    )
                    inverse_values[first:last] = (
                        torch.einsum("ic,bc...->bi...", grid.basis, inverse)
                        .cpu()
                        .numpy()
                    )
                jacobians.append(
                    (
                        min_jacobian
                        * torch.tensor(
                            np.linalg.det(matrices[first:last, :3, :3]), device=device
                        )
                    )
                    .cpu()
                    .numpy()
                )
                fitted, fv = sample_rigid(
                    images, parameters, batch_grid, displacement=forward
                )
                if metric_masks is not None:
                    fv = metric_masks.apply(fv, parameters, forward)
                    metric_overlaps.append(fv.float().flatten(1).mean(1).cpu().numpy())
                loss, meaningful = compute_global_ncc(fitted, stationary, fv)
                nccs.append(torch.where(meaningful, -loss, torch.nan).cpu().numpy())
                clocks.append(steps.cpu().numpy())
                statuses.append(status.cpu().numpy())
                objectives.append(objective.cpu().numpy())
                inverse_errors.append(error.cpu().numpy())
            timings["resample_download"] += perf_counter() - start
            if progress is True:
                advance(last - first)
            elif callable(progress):
                progress(last, len(raw))
    template = build_output_template(moving, fixed, same_grid)
    values, validity = np.concatenate(outputs), np.concatenate(masks)
    transforms = inverse_transforms = None
    if return_transforms:
        assert forward_values is not None and inverse_values is not None
        forward, inverse = forward_values, inverse_values
        if planar:
            forward, inverse = forward[:, :, None], inverse[:, :, None]
        seeds = label_matrices(matrices, moving.time)
        lattice = template.isel(time=0, drop=True)
        # Both residuals live on the fixed grid: the forward pull is A(p + u(p))
        # and the inverse pull is r + v(r) with r = A^-1(q).
        transforms = Composite(
            (
                Affine(seeds),
                DisplacementField(label_displacement(forward, lattice, moving.time)),
            )
        )
        inverse_transforms = Composite(
            (
                DisplacementField(label_displacement(inverse, lattice, moving.time)),
                Affine(seeds.copy(data=np.linalg.inv(matrices))),
            )
        )
    diagnostics = xr.Dataset(
        {
            "objective": ("time", np.concatenate(objectives)),
            "ncc_squared": ("time", np.concatenate(nccs)),
            "n_iterations": ("time", np.concatenate(clocks)),
            "status": ("time", STATUS_LABELS[np.concatenate(statuses)]),
            "valid_fraction": ("time", validity.reshape(len(raw), -1).mean(axis=1)),
            "min_jacobian": ("time", np.concatenate(jacobians)),
            "inverse_error": (
                "time",
                np.concatenate(inverse_errors),
                {
                    "units": "voxel-coordinate norm",
                    "domain": "fixed virtual grid; residual maps before affine seed",
                },
            ),
        },
        coords={"time": moving.time},
        attrs={
            "transform": "syn",
            "batch_size": batch_size,
            "device": device,
            "metric": (
                "negative squared local NCC"
                if metric_function is None
                else "negative squared global NCC"
            ),
            "cc_radius": radius,
            "update_sigma_voxels": update_sigma,
            "total_sigma_voxels": total_sigma,
            "timings_seconds": timings,
            "regularity": "positive sampled Jacobians are checked; not a proof of global invertibility",
            "inverse_error_note": "sampled inverse is approximate; two-sided residual is reported, not forced to zero",
        },
    )
    if metric_overlaps:
        diagnostics["roi_valid_fraction"] = (
            "time",
            np.concatenate(metric_overlaps),
            {
                "domain": "native fixed image; endpoint ROI intersection with geometric support"
            },
        )
    if schedule is not None:
        from voxreg.pyramid import add_level_diagnostics

        add_level_diagnostics(diagnostics, level_records, *schedule)
    return build_result(
        template,
        values,
        validity,
        transforms,
        diagnostics,
        inverse_transforms,
        spatial_input,
    )
