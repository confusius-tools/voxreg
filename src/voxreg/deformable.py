"""Recording-wide driver shared by the deformable models, SyN and B-spline.

Each model fits batches of frames on the fixed grid behind a fixed affine seed
and returns dense residual fields for resampling plus the arrays it exports.
This module batches frames, reports progress, samples original intensities,
and assembles the affine-plus-residual composites and diagnostics.
"""

from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np
import torch
import xarray as xr

from voxreg.fields import make_field_grid
from voxreg.interpolation import restore_image_dtype, select_resampling_dtype
from voxreg.masks import MetricMasks, get_mask_source
from voxreg.metrics import compute_global_ncc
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
    sample_rigid,
    select_frame_grid,
)
from voxreg.transforms import (
    Affine,
    Composite,
    DisplacementField,
    Transform,
    label_displacement,
    label_matrices,
)

type BatchFit = Callable[..., tuple[Any, ...]]
"""Model fit of one frame batch.

Called with native `images`, `stationary`, `batch_grid`, `grid`, `fixed_plane`,
`parameters` and `reference` tensors, and the keyword arguments `moving`,
`metric_masks`, `active_frames`, `callback` and `records`. Returns the dense
forward and inverse residuals, steps, status, objective, inverse error, minimum
Jacobian, and the exported forward array in working components.
"""


def run_deformable(
    prepared: PreparedRegistration,
    *,
    name: str,
    fit_batch: BatchFit,
    export_shape: tuple[int, ...],
    build_forward: Callable[[Any, xr.DataArray], Transform],
    attrs: dict[str, Any],
) -> xr.DataTree:
    """Fit a deformable model frame batch by frame batch and assemble its result.

    Parameters
    ----------
    prepared : PreparedRegistration
        Validated native images, physical geometry, seed and resolved settings.
    name : str
        Model name used in error messages.
    fit_batch : callable
        Model fit of one frame batch, as described by `BatchFit`.
    export_shape : tuple of int
        Spatial shape of the exported forward array, without a planar `k`.
    build_forward : callable
        Receives the exported z/y/x millimetre values, shaped
        (time, 3, K, J, I), and the recording time, and returns the residual
        member of the forward composite.
    attrs : dict
        Model-specific diagnostic attributes.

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
    device = settings.device
    fixed_mask = settings.fixed_mask
    interpolation = settings.resample_interpolation
    callback = settings.callback
    moving_mask = settings.moving_mask
    progress = settings.progress
    return_transforms = settings.return_transforms
    active_frames = prepared.active_frames
    fit = prepared.fit
    fixed = prepared.fixed
    implicit_fixed = prepared.implicit_fixed
    initial = prepared.initial
    moving = prepared.moving
    plane = prepared.plane
    same_grid = prepared.same_grid
    spatial_input = prepared.spatial_input
    target = prepared.target
    timings = prepared.timings
    assert batch_size is not None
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
        raise ValueError(f"{name} affine seeds must preserve orientation.")
    outputs, masks = [], []
    # Batches write finished chunks here, avoiding host concatenations.
    forward_values = (
        np.empty((len(raw), 3, *export_shape)) if return_transforms else None
    )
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
                    Returns device metric-space images and support on request.
                first, last : int
                    Recording-wide frame range of the batch, bound at definition.
                """
                assert callback is not None

                def get_images():
                    """Copy trial metric-space snapshots to the CPU on request.

                    Returns
                    -------
                    fixed : numpy.ndarray
                        Fixed image in metric space for each frame.
                    moving : numpy.ndarray
                        Trial moving image in metric space for each frame.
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
            (
                forward,
                inverse,
                steps,
                status,
                objective,
                error,
                min_jacobian,
                export,
            ) = fit_batch(
                images,
                stationary,
                batch_grid,
                grid,
                fixed_plane,
                parameters,
                reference,
                moving=moving.isel(time=slice(first, last)),
                schedule=schedule,
                records=level_records,
                metric_masks=metric_masks,
                active_frames=(
                    torch.tensor(active_frames[first:last], device=device)
                    if active_frames is not None
                    else None
                ),
                callback=report if callback is not None else None,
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
                        torch.einsum("ic,bc...->bi...", grid.basis, export)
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
        # The forward pull is A(p + u(p)) and the inverse pull is r + v(r) with
        # r = A^-1(q); `v` lives on the fixed grid.
        transforms = Composite((Affine(seeds), build_forward(forward, moving.time)))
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
            "transform": prepared.transform,
            "batch_size": batch_size,
            "device": device,
            **attrs,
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
