"""Cubic B-spline free-form deformation behind a fixed affine seed.

The forward pull is `A(p + u(p))`, where `u` is a cubic B-spline on a control
lattice spanning the fixed image, as built by ITK's
`BSplineTransformInitializer`, and evaluated with ITK `BSplineTransform`
semantics. Only the coefficients are optimized, with per-frame Adam; the mesh
stays the same at every pyramid level, so coefficients carry over unchanged.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import numpy as np
import numpy.typing as npt
import torch
import xarray as xr
from voxeldata import VoxelToWorldIndex, create_voxeldata

from voxreg.convergence import WindowConvergence, count_active_frames
from voxreg.deformable import run_deformable
from voxreg.fields import (
    FieldGrid,
    compose_fields,
    compute_jacobian_determinant,
    invert_final_field,
    make_field_grid,
    measure_norm,
)
from voxreg.geometry import VOXEL_DIMS, position_to_world
from voxreg.masks import MetricMasks
from voxreg.metrics import Metric, compute_global_ncc
from voxreg.preparation import PreparedRegistration, get_learning_rate
from voxreg.results import STATUS_LABELS
from voxreg.sampling import (
    build_world_matrices,
    make_grid,
    prepare_displaced_sampling,
    recover_initial_parameters,
    sample_prepared,
)
from voxreg.transforms import BSpline, label_displacement


def validate_mesh_size(mesh_size: int | Sequence[int]) -> tuple[int, int, int]:
    """Return a k/j/i B-spline mesh size.

    Parameters
    ----------
    mesh_size : int or sequence of int
        Mesh cells along k, j and i, or one count for every axis.

    Returns
    -------
    tuple of int
        Mesh cells along k, j and i.

    Raises
    ------
    ValueError
        If the mesh size is not one or three positive integers.
    """
    sizes = (mesh_size,) * 3 if isinstance(mesh_size, (int, np.integer)) else mesh_size
    if (
        isinstance(mesh_size, bool)
        or not isinstance(sizes, Sequence)
        or len(sizes) != 3
        or not all(
            isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 0
            for n in sizes
        )
    ):
        raise ValueError(
            "bspline_mesh_size must be a positive integer or three positive integers."
        )
    return cast(tuple[int, int, int], tuple(int(n) for n in sizes))


def make_control_lattice(
    fixed: xr.DataArray, mesh_size: int | Sequence[int]
) -> xr.DataArray:
    """Return zeros on the cubic control lattice spanning a fixed image.

    The lattice covers the fixed image's voxel-edge extent with `mesh_size`
    cells per axis and one extra control point before and two after, as ITK's
    `BSplineTransformInitializer` does without its small domain margin. A
    single-slice fixed image gets a single-slice lattice.

    Parameters
    ----------
    fixed : xarray.DataArray
        Spatial fixed VoxelData.
    mesh_size : int or sequence of int
        Mesh cells along k, j and i; the k count is ignored for planes.

    Returns
    -------
    xarray.DataArray
        Float64 VoxelData shaped (K, J, I) in the fixed image's world units.
    """
    mesh = validate_mesh_size(mesh_size)
    units = cast(VoxelToWorldIndex, fixed.xindexes["z"]).units
    index_map = np.eye(4)
    shape = []
    for axis, dim in enumerate(VOXEL_DIMS):
        size = fixed.sizes[dim]
        if dim == "k" and size == 1:
            shape.append(1)
            continue
        step = size / mesh[axis]
        # Control point c sits at fixed array position -0.5 + (c - 1) * step.
        index_map[axis, axis] = step
        index_map[axis, 3] = -0.5 - step
        shape.append(mesh[axis] + 3)
    return create_voxeldata(
        np.zeros(shape),
        dims=VOXEL_DIMS,
        voxel_to_world=position_to_world(fixed, units=units) @ index_map,
        units=units,
    )


def _make_cubic_matrix(
    positions: npt.NDArray[np.float64], size: int
) -> npt.NDArray[np.float64]:
    """Return cubic B-spline weights of control points at lattice positions.

    Parameters
    ----------
    positions : numpy.ndarray
        Continuous control-lattice indices shaped (N,).
    size : int
        Number of control points along the axis.

    Returns
    -------
    numpy.ndarray
        Weights shaped (N, size); rows outside ITK's valid region `[1, size - 2]`
        are zero.
    """
    start = np.floor(positions)
    t = positions - start
    weights = (
        np.stack(
            (
                (1 - t) ** 3,
                3 * t**3 - 6 * t**2 + 4,
                -3 * t**3 + 3 * t**2 + 3 * t + 1,
                t**3,
            ),
            axis=1,
        )
        / 6
    )
    weights[(positions < 1) | (positions > size - 2)] = 0
    matrix = np.zeros((len(positions), size))
    rows = np.arange(len(positions))
    for offset in range(4):
        # Zero-weight neighbours at the upper limit may index past the lattice.
        nodes = np.clip(start + offset - 1, 0, size - 1).astype(np.int64)
        np.add.at(matrix, (rows, nodes), weights[:, offset])
    return matrix


def _make_bases(
    lattice: xr.DataArray, level: xr.DataArray, device: str
) -> list[torch.Tensor]:
    """Return per-axis weights evaluating coefficients on a fitting grid.

    Parameters
    ----------
    lattice : xarray.DataArray
        Control lattice VoxelData.
    level : xarray.DataArray
        Fitting grid VoxelData, axis-aligned with the lattice.
    device : str
        Torch device of the weights.

    Returns
    -------
    list of torch.Tensor
        Float64 weights shaped (grid size, control points) for each field axis.

    Raises
    ------
    ValueError
        If the fitting grid is not axis-aligned with the control lattice.
    """
    mapping = np.linalg.inv(position_to_world(lattice)) @ position_to_world(level)
    axes = [1, 2] if level.sizes["k"] == 1 else [0, 1, 2]
    linear = mapping[np.ix_(axes, axes)]
    if np.abs(linear - np.diag(np.diag(linear))).max() > 1e-9 * np.abs(linear).max():
        raise ValueError("B-spline fitting grids must align with the control lattice.")
    return [
        torch.tensor(
            _make_cubic_matrix(
                mapping[axis, axis] * np.arange(level.sizes[VOXEL_DIMS[axis]])
                + mapping[axis, 3],
                lattice.sizes[VOXEL_DIMS[axis]],
            ),
            device=device,
        )
        for axis in axes
    ]


def _evaluate(coefficients: torch.Tensor, bases: list[torch.Tensor]) -> torch.Tensor:
    """Evaluate batched coefficients on a separable fitting grid.

    Parameters
    ----------
    coefficients : torch.Tensor
        Coefficients shaped (batch, components, *control shape).
    bases : list of torch.Tensor
        Per-axis weights from `_make_bases`, in the coefficients' dtype.

    Returns
    -------
    torch.Tensor
        Displacements shaped (batch, components, *grid shape).
    """
    if len(bases) == 2:
        return torch.einsum("bcyz,jy,iz->bcji", coefficients, *bases)
    return torch.einsum("bcxyz,kx,jy,iz->bckji", coefficients, *bases)


# Coefficients need gradients even when the caller disables gradient tracking.
@torch.enable_grad()
def _fit_level(
    images: torch.Tensor,
    target: torch.Tensor,
    plane,
    grid: FieldGrid,
    parameters: torch.Tensor,
    bases: list[torch.Tensor],
    coefficients: torch.Tensor,
    status: torch.Tensor,
    *,
    voxel_mm: float,
    max_iterations: int,
    learning_rate: float,
    convergence_window_size: int,
    convergence_minimum_value: float,
    callback,
    callback_interval: int,
    metric_masks: MetricMasks | None,
    metric_function: Metric | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit coefficients on one fitting grid with per-frame Adam.

    Parameters
    ----------
    images : torch.Tensor
        Moving fitting images, shaped (batch, *spatial).
    target : torch.Tensor
        Fixed fitting image, shaped (*spatial).
    plane : Plane or SpatialGrid
        Batch geometry of the affine seed pulls.
    grid : FieldGrid
        Fitting field lattice, used for Jacobian checks.
    parameters : torch.Tensor
        Centered affine seed parameters, shaped (batch, n_parameters).
    bases : list of torch.Tensor
        Float32 per-axis weights on the fitting grid.
    coefficients : torch.Tensor
        Starting millimetre coefficients in working components.
    status : torch.Tensor
        Starting status; only zero entries are fitted.
    voxel_mm : float
        Native fixed spacing defining the optimizer's coefficient unit.
    max_iterations : int
        Update budget per frame.
    learning_rate : float
        Adam step size in native fixed voxels.
    convergence_window_size : int
        Loss samples in each convergence window.
    convergence_minimum_value : float
        Window convergence threshold.
    callback : callable, optional
        Receives steps, losses and an image loader during fitting.
    callback_interval : int
        Updates between callback reports.
    metric_masks : MetricMasks, optional
        ROIs intersected with the support.
    metric_function : Metric, optional
        Metric; if not provided, global squared NCC is used.

    Returns
    -------
    coefficients : torch.Tensor
        Best valid millimetre coefficients.
    steps : torch.Tensor
        Updates taken by each frame.
    status : torch.Tensor
        Integer status code of each frame; zero where the budget ran out.
    objective : torch.Tensor
        Objective at the best coefficients, NaN where unusable.
    """
    objective = compute_global_ncc if metric_function is None else metric_function
    b = len(images)
    broadcast = (slice(None),) + (None,) * (coefficients.ndim - 1)
    x = (coefficients.float() / voxel_mm).requires_grad_(True)
    best = x.detach().clone()
    best_loss = x.new_full((b,), torch.inf)
    moment, variance = torch.zeros_like(x), torch.zeros_like(x)
    steps = torch.zeros(b, dtype=torch.int64, device=images.device)
    axes = tuple(range(1, images.ndim))
    constant = images.amax(dim=axes) == images.amin(dim=axes)
    if metric_masks is None:
        status = torch.where((status == 0) & constant, 3, status)
    sampler = prepare_displaced_sampling(images, parameters, plane)
    monitor = (
        WindowConvergence(b, convergence_window_size, images.device)
        if convergence_window_size <= max_iterations
        else None
    )
    for iteration in range(max_iterations + 1):
        with torch.set_grad_enabled(iteration < max_iterations):
            u = _evaluate(x * voxel_mm, bases)
            moved, valid = sample_prepared(images, u, sampler, fitting=True)
            if metric_masks is not None:
                valid = metric_masks.apply(valid, parameters, u)
            loss, meaningful = objective(moved, target, valid)
        with torch.no_grad():
            determinant = compute_jacobian_determinant(u.detach(), grid)
            admissible = torch.isfinite(determinant).flatten(1).all(1) & (
                determinant.flatten(1).amin(1) > 0
            )
            active = status == 0
            overlap = valid.sum(dim=axes) > 1
            good = meaningful & torch.isfinite(loss) & ~constant
            status = torch.where(active & ~admissible, 6, status)
            status = torch.where((status == 0) & ~overlap, 2, status)
            status = torch.where((status == 0) & overlap & ~good, 3, status)
            improved = (status == 0) & good & (loss < best_loss)
            best = torch.where(improved[broadcast], x.detach(), best)
            best_loss = torch.where(improved, loss.detach(), best_loss)
        finished = iteration == max_iterations or count_active_frames(status) == 0
        if callback is not None and (finished or iteration % callback_interval == 0):

            def load_images(moved=moved, valid=valid):
                """Return the trial images in fixed space.

                Parameters
                ----------
                moved, valid : torch.Tensor
                    Trial images and support, bound at definition time.

                Returns
                -------
                fixed : torch.Tensor
                    Fixed fitting image for each frame.
                moved : torch.Tensor
                    Trial moving images on the fixed grid.
                valid : torch.Tensor
                    Boolean support of each frame.
                """
                return (
                    target.expand_as(moved).detach(),
                    moved.detach(),
                    valid.detach(),
                )

            callback(steps, torch.where(good, loss.detach(), torch.nan), load_images)
        if finished:
            break
        active = status == 0
        gradient = torch.autograd.grad(torch.where(active, loss, 0).sum(), x)[0]
        with torch.no_grad():
            finite = torch.isfinite(gradient).flatten(1).all(1)
            status = torch.where(active & ~finite, 3, status)
            active = status == 0
            if monitor is not None:
                trend = monitor.update(loss, active)
                status = torch.where(
                    active & (trend <= convergence_minimum_value), 1, status
                )
                active = status == 0
            gradient = torch.nan_to_num(gradient)
            steps = steps + active
            moment = torch.where(
                active[broadcast], 0.9 * moment + 0.1 * gradient, moment
            )
            variance = torch.where(
                active[broadcast],
                0.999 * variance + 0.001 * gradient.square(),
                variance,
            )
            clock = steps.clamp_min(1).to(x.dtype)[broadcast]
            delta = (
                learning_rate
                * (moment / (1 - 0.9**clock))
                / ((variance / (1 - 0.999**clock)).sqrt() + 1e-8)
            )
            candidate = x - torch.where(active[broadcast], delta, 0)
        x = candidate.detach().requires_grad_(True)
    objective_value = torch.where(torch.isfinite(best_loss), best_loss, torch.nan)
    return best.double() * voxel_mm, steps, status, objective_value


def run_bspline(prepared: PreparedRegistration) -> xr.DataTree:
    """Fit a prepared B-spline model and assemble affine-plus-B-spline transforms.

    Parameters
    ----------
    prepared : PreparedRegistration
        Validated native images, physical geometry, seed and resolved settings.

    Returns
    -------
    xarray.DataTree
        Original intensities, support, optional composite transforms and diagnostics.
    """
    from voxreg.parameterization import configure_transform
    from voxreg.pyramid import make_level

    settings = prepared.settings
    fixed = prepared.fixed
    device = settings.device
    lattice = make_control_lattice(fixed, settings.bspline_mesh_size)
    field_dims = ("j", "i") if fixed.sizes["k"] == 1 else VOXEL_DIMS
    spacing = np.linalg.norm(position_to_world(fixed)[:3, :3], axis=0)
    voxel_mm = float(spacing[[VOXEL_DIMS.index(d) for d in field_dims]].min())
    native_bases = _make_bases(lattice, fixed, device)

    def fit_batch(
        images,
        target,
        plane,
        grid,
        fixed_plane,
        parameters,
        reference,
        *,
        moving,
        schedule,
        records,
        metric_masks,
        active_frames,
        callback,
    ):
        """Fit one frame batch through every level, then finalize natively.

        Parameters
        ----------
        images, target : torch.Tensor
            Native moving fitting images and fixed fitting image.
        plane : Plane or SpatialGrid
            Native batch geometry of the affine seed pulls.
        grid : FieldGrid
            Native fixed field lattice.
        fixed_plane : Plane or SpatialGrid
            Unused identity geometry of the fixed image.
        parameters : torch.Tensor
            Centered affine seed parameters.
        reference : torch.Tensor
            Boolean frames preserved exactly as the reference.
        moving : xarray.DataArray
            Moving VoxelData of the batch.
        schedule : tuple, optional
            Pyramid shrink factors, sigmas and budgets.
        records : list of dict
            Receives per-level diagnostics.
        metric_masks : MetricMasks, optional
            Native ROIs.
        active_frames : torch.Tensor, optional
            Frames to fit; others are skipped.
        callback : callable, optional
            Receives steps, losses and an image loader during fitting.

        Returns
        -------
        tuple
            Dense residuals, diagnostics and the exported coefficients.
        """
        b = len(images)
        coefficients = torch.zeros(
            (b, len(grid.shape), *(lattice.sizes[d] for d in field_dims)),
            dtype=torch.float64,
            device=images.device,
        )
        status = torch.where(reference, 4, 0)
        if active_frames is not None:
            status = torch.where(~active_frames & ~reference, 7, status)
        steps = torch.zeros(b, dtype=torch.int64, device=images.device)
        float_grid = replace(
            grid,
            inverse_lattice=grid.inverse_lattice.float(),
            indices=grid.indices.float(),
            half=grid.half.float(),
            voxel_scale=None if grid.voxel_scale is None else grid.voxel_scale.float(),
        )
        levels = []
        if schedule is None:
            bases = [basis.float() for basis in native_bases]
            levels.append(
                (images, target, plane, float_grid, parameters, bases, metric_masks)
            )
            budgets = (prepared.budgets[0],)
        else:
            factors, sigmas, budgets = schedule
            matrices = build_world_matrices(parameters.cpu().numpy(), plane)
            for factor, sigma in zip(factors, sigmas, strict=True):
                level_images, level_moving = make_level(images, moving, factor, sigma)
                level_target, level_fixed = make_level(
                    target[None], fixed, factor, sigma
                )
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
                seed = torch.tensor(
                    recover_initial_parameters(matrices, geometry, b),
                    device=images.device,
                )
                level_grid = make_field_grid(level_fixed, device=str(images.device))
                levels.append(
                    (
                        level_images,
                        level_target[0],
                        geometry,
                        replace(
                            level_grid,
                            inverse_lattice=level_grid.inverse_lattice.float(),
                            indices=level_grid.indices.float(),
                            half=level_grid.half.float(),
                            voxel_scale=None
                            if level_grid.voxel_scale is None
                            else level_grid.voxel_scale.float(),
                        ),
                        seed,
                        [
                            basis.float()
                            for basis in _make_bases(
                                lattice, level_fixed, str(images.device)
                            )
                        ],
                        None
                        if metric_masks is None
                        else MetricMasks(*metric_masks.sources, level_fixed, geometry),
                    )
                )
        level_steps, level_status, level_objectives = [], [], []
        objective = coefficients.new_full((b,), torch.nan)
        for level, budget in zip(levels, budgets, strict=True):
            level_images, level_target, geometry, level_grid, seed, bases, masks = level
            coefficients, level_clock, level_state, objective = _fit_level(
                level_images,
                level_target,
                geometry,
                level_grid,
                seed,
                bases,
                coefficients,
                status,
                voxel_mm=voxel_mm,
                max_iterations=budget,
                learning_rate=get_learning_rate(settings, "bspline"),
                convergence_window_size=settings.convergence_window_size,
                convergence_minimum_value=settings.convergence_minimum_value,
                callback=callback,
                callback_interval=settings.callback_interval,
                metric_masks=masks,
                metric_function=prepared.metric_function,
            )
            steps = steps + level_clock
            # Converged and exhausted frames continue at the next level.
            status = torch.where(level_state == 1, 0, level_state)
            level_steps.append(level_clock.cpu().numpy())
            level_status.append(
                STATUS_LABELS[
                    torch.where(level_state == 0, 5, level_state).cpu().numpy()
                ]
            )
            level_objectives.append(objective.cpu().numpy())
        if schedule is not None:
            records.append(
                {
                    "n_iterations": np.stack(level_steps, axis=1),
                    "status": np.stack(level_status, axis=1),
                    "objective": np.stack(level_objectives, axis=1),
                }
            )
        status = torch.where(status == 0, level_state, status)
        with torch.no_grad():
            # Final evaluation, inversion and validation retain double arithmetic.
            broadcast = (slice(None),) + (None,) * (len(grid.shape) + 1)
            forward = _evaluate(coefficients, native_bases)
            inverse, _ = invert_final_field(forward, grid)
            determinant = compute_jacobian_determinant(forward, grid)
            # Only the forward B-spline is validated. Like ITK's, it is zero
            # outside the fixed domain, so the forward map jumps at the border
            # and points within |u| of it can lack a preimage; the inverse is
            # approximate there and `inverse_error` reports it.
            admissible = (
                torch.isfinite(forward).flatten(1).all(dim=1)
                & torch.isfinite(inverse).flatten(1).all(dim=1)
                & (determinant.flatten(1).amin(dim=1) > 0)
            )
            status = torch.where(~admissible, 6, status)
            forward = torch.where(admissible[broadcast], forward, 0)
            inverse = torch.where(admissible[broadcast], inverse, 0)
            coefficients = torch.where(admissible[broadcast], coefficients, 0)
            error = torch.maximum(
                measure_norm(compose_fields(forward, inverse, grid), grid)
                .flatten(1)
                .amax(dim=1),
                measure_norm(compose_fields(inverse, forward, grid), grid)
                .flatten(1)
                .amax(dim=1),
            )
            status = torch.where(status == 0, 5, status)
            # Zeroed inadmissible fields are identities, whose determinant is one.
            min_jacobian = torch.where(
                admissible, determinant.flatten(1).amin(dim=1), 1
            )
        return (
            forward,
            inverse,
            steps,
            status,
            objective,
            error,
            min_jacobian,
            coefficients,
        )

    return run_deformable(
        prepared,
        name="B-spline",
        fit_batch=fit_batch,
        export_shape=tuple(lattice.sizes[d] for d in field_dims),
        build_forward=lambda values, time: BSpline(
            label_displacement(values, lattice, time)
        ),
        attrs={
            "metric": (
                "negative Mattes mutual information"
                if settings.metric == "mi"
                else "negative squared local NCC"
                if settings.metric == "local_ncc"
                else "negative squared global NCC"
            ),
            **(
                {"cc_radius": settings.cc_radius}
                if settings.metric == "local_ncc"
                else {}
            ),
            "mesh_size": list(validate_mesh_size(settings.bspline_mesh_size)),
            "control_spacing_mm": np.linalg.norm(
                position_to_world(lattice)[:3, :3], axis=0
            ).tolist(),
        },
    )
