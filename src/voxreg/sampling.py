"""Differentiable physical-space sampling on independent fixed and moving grids."""

from dataclasses import dataclass, replace
from itertools import product
from math import prod
from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
import xarray as xr

from voxreg.geometry import (
    compute_plane_alignment,
    position_to_world,
    same_physical_grid,
)
from voxreg.interpolation import Interpolation, sample_cubic_normalized
from voxreg.parameterization import (
    build_intrinsic_linear,
    build_linear_world_matrices,
    recover_linear_parameters,
    validate_matrices,
)

SAMPLE_CENTER_TOLERANCE = 1e-5
"""Distance in native voxels allowed beyond the outermost sample centers."""


NEAREST_TIE_TOLERANCE = 1e-9
"""Voxel distance from a half-integer position treated as an exact nearest tie."""


class _TensorOptions(TypedDict):
    """Type shared tensor construction options."""

    device: str
    dtype: torch.dtype


@dataclass(frozen=True)
class Plane:
    """Resident intrinsic-plane geometry and host-side world embedding.

    Attributes
    ----------
    inverse_lattice : torch.Tensor
        Plane distance to pixel-offset map (2, 2).
    plane_to_normalized : torch.Tensor
        Physical plane distances to normalized grid offsets (2, 2).
    normalized_to_plane : torch.Tensor
        Normalized grid offsets to physical plane distances (2, 2).
    normalized_i : torch.Tensor
        Normalized i positions (1, 1, W).
    normalized_j : torch.Tensor
        Normalized j positions (1, H, 1).
    support_tolerance : torch.Tensor
        Normalized equivalent of the native 1e-5-pixel support tolerance (2,).
    identity : torch.Tensor
        Cached identity rotation (2, 2).
    basis : numpy.ndarray
        Orthonormal world z/y/x plane basis (3, 2).
    center : numpy.ndarray
        Physical world z/y/x rotation center.
    parameter_scale : torch.Tensor
        Radian/mm conversion for scaled optimizer parameters.
    rotation_offset : torch.Tensor, optional
        Intrinsic displacement from the rotation pivot to the geometric grid center.
    transform : str, default: "rigid"
        Selected translation, rigid or affine parameterization.
    """

    inverse_lattice: torch.Tensor
    plane_to_normalized: torch.Tensor
    normalized_to_plane: torch.Tensor
    normalized_i: torch.Tensor
    normalized_j: torch.Tensor
    support_tolerance: torch.Tensor
    identity: torch.Tensor
    basis: npt.NDArray[np.float64]
    center: npt.NDArray[np.float64]
    parameter_scale: torch.Tensor
    rotation_offset: torch.Tensor | None = None
    transform: str = "rigid"


def make_plane(
    data: xr.DataArray,
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    center: npt.NDArray[np.float64] | None = None,
) -> Plane:
    """Build intrinsic-plane geometry without large-world-origin cancellation.

    Parameters
    ----------
    data : xarray.DataArray
        Single-k VoxelData grid with at least two j and i samples.
    device : str, default: "cpu"
        Torch device.
    dtype : torch.dtype, default: torch.float32
        Numerical sampling precision.
    center : numpy.ndarray, optional
        Physical world z/y/x in-plane pivot. Defaults to the geometric grid center.

    Returns
    -------
    Plane
        Geometry for physical rotation/translation and world matrix export.

    Raises
    ------
    ValueError
        If the spatial shape is not a supported single plane.
    """
    affine = position_to_world(data)
    if data.sizes["k"] != 1 or min(data.sizes["j"], data.sizes["i"]) < 2:
        raise ValueError(
            "Rigid registration requires k=1 and j/i sizes of at least two."
        )
    pixels = affine[:3, [2, 1]]
    e_i = pixels[:, 0] / np.linalg.norm(pixels[:, 0])
    e_j = pixels[:, 1] - e_i * np.dot(e_i, pixels[:, 1])
    e_j /= np.linalg.norm(e_j)
    basis = np.column_stack((e_i, e_j))
    lattice = basis.T @ pixels
    h, w = data.sizes["j"], data.sizes["i"]
    center_pixel = np.array([(w - 1) / 2, (h - 1) / 2])
    geometric_center = affine[:3, 3] + pixels @ center_pixel
    rotation_offset = None
    if center is not None:
        rotation_offset = basis.T @ (geometric_center - center)
    variance = (np.array([w, h], dtype=float) ** 2 - 1) / 12
    radius = np.sqrt(
        (lattice**2 @ variance).sum()
        + (0 if rotation_offset is None else rotation_offset @ rotation_offset)
    )
    ell = np.linalg.norm(pixels, axis=0).min()
    options: _TensorOptions = {"device": device, "dtype": dtype}
    inverse_lattice = torch.tensor(np.linalg.inv(lattice), **options)
    half = torch.tensor(center_pixel, **options)
    bounds = 2 * half
    return Plane(
        inverse_lattice=inverse_lattice,
        plane_to_normalized=inverse_lattice / half[:, None],
        normalized_to_plane=torch.tensor(lattice, **options) * half[None, :],
        normalized_i=torch.arange(w, **options)[None, None, :] / bounds[0] * 2 - 1,
        normalized_j=torch.arange(h, **options)[None, :, None] / bounds[1] * 2 - 1,
        support_tolerance=SAMPLE_CENTER_TOLERANCE / half,
        identity=torch.eye(2, **options),
        basis=basis,
        center=geometric_center if center is None else center,
        parameter_scale=torch.tensor([ell / radius, ell, ell], **options),
        rotation_offset=(
            torch.tensor(rotation_offset, **options)
            if rotation_offset is not None
            else None
        ),
    )


@dataclass(frozen=True)
class SpatialGrid:
    """Independent grids, centered physical transforms and fixed-domain sampling."""

    world_to_normalized: torch.Tensor
    normalized_to_world: torch.Tensor
    base: torch.Tensor
    offset: torch.Tensor
    coordinates: tuple[torch.Tensor, ...]
    lower: torch.Tensor
    upper: torch.Tensor
    resident_basis: torch.Tensor
    basis: npt.NDArray[np.float64]
    center: npt.NDArray[np.float64]
    parameter_scale: torch.Tensor
    planar: bool
    inverse_slice_affine: bool = False
    slice_basis: npt.NDArray[np.float64] | None = None
    resident_slice_basis: torch.Tensor | None = None
    plane_rotation: npt.NDArray[np.float64] | None = None
    plane_shift: npt.NDArray[np.float64] | None = None
    resident_rotation: torch.Tensor | None = None
    resident_shift: torch.Tensor | None = None
    rotation_offset: torch.Tensor | None = None
    transform: str = "rigid"
    resident_coordinates: torch.Tensor | None = None


def select_frame_grid(
    grid: Plane | SpatialGrid, first: int, last: int
) -> Plane | SpatialGrid:
    """Select the plane placements belonging to a fitting batch.

    Parameters
    ----------
    grid : Plane or SpatialGrid
        Recording geometry with shared or per-frame plane rotations.
    first, last : int
        Start and exclusive end of the batch in recording order.

    Returns
    -------
    Plane or SpatialGrid
        Geometry sharing the original lattices and the batch's plane placements.
    """
    if (
        isinstance(grid, SpatialGrid)
        and grid.plane_rotation is not None
        and len(grid.plane_rotation) > 1
    ):
        assert grid.resident_rotation is not None
        return replace(
            grid,
            plane_rotation=grid.plane_rotation[first:last],
            resident_rotation=grid.resident_rotation[first:last],
        )
    return grid


def select_grid_frames(
    grid: Plane | SpatialGrid, indices: torch.Tensor
) -> Plane | SpatialGrid:
    """Select arbitrary frames of a fitting batch's plane placements.

    Parameters
    ----------
    grid : Plane or SpatialGrid
        Batch geometry with shared or per-frame plane rotations.
    indices : torch.Tensor
        Integer frame positions within the batch, on the geometry device.

    Returns
    -------
    Plane or SpatialGrid
        Geometry sharing the original lattices and the selected plane placements.
    """
    if (
        isinstance(grid, SpatialGrid)
        and grid.plane_rotation is not None
        and len(grid.plane_rotation) > 1
    ):
        assert grid.resident_rotation is not None
        return replace(
            grid,
            plane_rotation=grid.plane_rotation[indices.cpu().numpy()],
            resident_rotation=grid.resident_rotation[indices],
        )
    return grid


def make_grid(
    fixed: xr.DataArray,
    moving: xr.DataArray,
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
    center: npt.NDArray[np.float64] | None = None,
    plane_seed: npt.ArrayLike | None = None,
) -> Plane | SpatialGrid:
    """Build fixed-domain sampling geometry without conflating voxel spacing with motion.

    Slice pairs require a plane-compatible seed when not initially coplanar.
    A fixed slice against a moving volume uses its full 3D pose and samples only
    the slice domain. Optional center controls the pivot and physical scales.

    Parameters
    ----------
    fixed : xarray.DataArray
        Native VoxelData grid defining the output sampling domain.
    moving : xarray.DataArray
        Native VoxelData grid whose original intensities are sampled.
    device : str, default: "cpu"
        Torch device holding the geometry tensors.
    dtype : torch.dtype, default: torch.float64
        Coordinate and physical-parameter precision.
    center : numpy.ndarray, optional
        Physical world z/y/x transform pivot in millimetres.
    plane_seed : array-like, optional
        Homogeneous world pull used to align initially noncoplanar slices.

    Returns
    -------
    Plane or SpatialGrid
        Resident geometry retaining independent fixed and moving lattices.
    """
    fs = np.array([fixed.sizes[d] for d in ("k", "j", "i")])
    ms = np.array([moving.sizes[d] for d in ("k", "j", "i")])
    planar = fs[0] == ms[0] == 1
    slice_volume = fs[0] == 1 and min(*ms) >= 2
    volume_slice = ms[0] == 1 and min(*fs) >= 2
    mixed = slice_volume or volume_slice
    if min(*fs[1:], *ms[1:]) < 2 or (not planar and not mixed and min(*fs, *ms) < 2):
        raise ValueError("Use k=1 slices or 3D volumes with all axes >= 2.")
    af, am = position_to_world(fixed), position_to_world(moving)
    lf, lm = af[:3, :3], am[:3, :3]
    mapped_normals, reversed_normal = None, False
    if planar and plane_seed is not None:
        seeds = validate_matrices(plane_seed, moving.sizes.get("time", 1))
        normal = np.cross(lf[:, 2], lf[:, 1])
        mapped_normals = seeds[:, :3, :3] @ normal
        reversed_normal = np.any(mapped_normals @ normal < 0)
    if (
        planar
        and not reversed_normal
        and same_physical_grid(fixed, moving, affines=(af, am))
    ):
        # Retain the qualified same-grid 2D arithmetic and kernel exactly.
        return make_plane(fixed, device=device, dtype=dtype, center=center)
    hf, hm = (fs - 1) / 2, (ms - 1) / 2
    geometric_center = af[:3, 3] + lf @ hf
    origin_difference = af[:3, 3] - am[:3, 3]
    plane_rotation = plane_shift = None
    if planar:
        native = np.linalg.solve(lm, lf)
        offset = np.linalg.solve(lm, origin_difference)
        if (
            reversed_normal
            or abs(offset[0]) + np.abs(native[0] * (fs - 1)).sum() > 1e-5
        ):
            if mapped_normals is None:
                raise ValueError(
                    "Noncoplanar slices need a plane-compatible initial_transform or initialization='align_planes'; centering alone cannot correct tilt."
                )
            # A seed can map the fixed normal to either side of the moving plane.
            # The center shift is the same projection for both orientations.
            moving_normal = np.cross(lm[:, 2], lm[:, 1])
            flipped = mapped_normals @ moving_normal < 0
            rotation, plane_shift = compute_plane_alignment(
                fixed, moving, -moving_normal if flipped.all() else moving_normal
            )
            plane_rotation = rotation[None]
            if flipped.any() and not flipped.all():
                opposite, _ = compute_plane_alignment(fixed, moving, -moving_normal)
                plane_rotation = np.where(flipped[:, None, None], opposite, rotation)
        plane = make_plane(fixed, device=device, dtype=dtype, center=center)
        basis, scales = plane.basis, plane.parameter_scale
    else:
        basis = np.eye(3)
        axis_variance = lf**2 @ ((fs.astype(float) ** 2 - 1) / 12)
        if center is not None:
            axis_variance += (geometric_center - center) ** 2
        # Sum off-axis variances directly, avoiding cancellation for elongated grids.
        radii = np.sqrt(axis_variance[[1, 2, 0]] + axis_variance[[2, 0, 1]])
        ell = np.linalg.norm(lf, axis=0).min()
        scales = torch.tensor(np.r_[ell / radii, [ell] * 3], device=device, dtype=dtype)
    half = np.where(hm > 0, hm, 1)
    world_to_normalized = np.linalg.inv(lm) / half[:, None]
    normalized_to_world = lf if mixed else lf * hf
    center_offset = origin_difference + lf @ hf
    normalized_center = np.where(hm > 0, 1, 0)
    dimensions = 2 if planar else 3
    coordinates = []
    for axis, size in enumerate(fs):
        shape = [1] * (dimensions + 1)
        if not planar or axis > 0:
            shape[axis + (0 if planar else 1)] = int(size)
        coordinate = torch.arange(int(size), device=device, dtype=dtype)
        if mixed:
            # Integer-centered indices avoid a normalize/denormalize roundoff at voxel faces.
            coordinate = coordinate - hf[axis]
        else:
            coordinate = coordinate / (hf[axis] if hf[axis] > 0 else 1) - (
                1 if size > 1 else 0
            )
        coordinates.append(coordinate.reshape(shape))
    options: _TensorOptions = {"device": device, "dtype": dtype}
    tolerance = SAMPLE_CENTER_TOLERANCE / half
    slice_basis = (
        make_plane(fixed if slice_volume else moving, device=device, dtype=dtype).basis
        if mixed
        else None
    )
    return SpatialGrid(
        world_to_normalized=torch.tensor(world_to_normalized, **options),
        normalized_to_world=torch.tensor(normalized_to_world, **options),
        base=torch.tensor(world_to_normalized @ normalized_to_world, **options),
        offset=torch.tensor(
            world_to_normalized @ center_offset - normalized_center, **options
        ),
        coordinates=tuple(coordinates),
        resident_coordinates=(
            torch.stack(torch.broadcast_tensors(*coordinates), dim=1).reshape(1, 3, -1)
            if (
                not planar
                and not mixed
                and scales.device.type == "cpu"
                and moving.sizes.get("time", 1) > 1
            )
            else None
        ),
        lower=torch.tensor(
            -normalized_center - (0.5 / half if mixed else tolerance), **options
        ),
        upper=torch.tensor(
            normalized_center + (0.5 / half if mixed else tolerance), **options
        ),
        resident_basis=torch.tensor(basis, **options),
        basis=basis,
        center=geometric_center if center is None else center,
        parameter_scale=scales,
        planar=bool(planar),
        inverse_slice_affine=bool(volume_slice),
        slice_basis=slice_basis,
        resident_slice_basis=torch.tensor(slice_basis, **options)
        if slice_basis is not None
        else None,
        plane_rotation=plane_rotation,
        plane_shift=plane_shift,
        resident_rotation=torch.tensor(plane_rotation, **options)
        if plane_rotation is not None
        else None,
        resident_shift=torch.tensor(plane_shift, **options)
        if plane_shift is not None
        else None,
        rotation_offset=(
            torch.tensor(geometric_center - center, **options)
            if center is not None
            else None
        ),
    )


def build_rotations(vectors: torch.Tensor) -> torch.Tensor:
    """Compute right-handed XYZ rotations with axes stored in z/y/x order.

    Parameters
    ----------
    vectors : torch.Tensor
        Axis-angle rotation vectors in radians, shaped (batch, 3).

    Returns
    -------
    torch.Tensor
        Rotation matrices shaped (batch, 3, 3).
    """
    x, y, z = vectors.flip(-1).unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    angle = torch.linalg.vector_norm(vectors, dim=-1)
    a = torch.sinc(angle / torch.pi)[:, None, None]
    b = (0.5 * torch.sinc(angle / (2 * torch.pi)).square())[:, None, None]
    identity = torch.eye(3, dtype=vectors.dtype, device=vectors.device)
    return (identity + a * skew + b * (skew @ skew)).flip((-2, -1))


def _build_model_physical_transform(
    parameters: torch.Tensor, grid: SpatialGrid
) -> tuple[torch.Tensor, torch.Tensor]:
    """Embed centered model parameters as world linear maps and center shifts.

    Parameters
    ----------
    parameters : torch.Tensor
        Centered model parameters, shaped (batch, n_parameters).
    grid : SpatialGrid
        Sampling geometry that selects the model and any in-plane basis.

    Returns
    -------
    linear : torch.Tensor
        World z/y/x linear maps about the pivot, shaped (batch, 3, 3).
    translation : torch.Tensor
        World z/y/x translations in mm, shaped (batch, 3).
    """
    if grid.transform != "rigid":
        linear, translation = build_intrinsic_linear(parameters, grid)
        if grid.planar:
            basis = grid.resident_basis
            identity = torch.eye(2, device=parameters.device, dtype=parameters.dtype)
            linear = (
                torch.eye(3, device=parameters.device, dtype=parameters.dtype)
                + basis @ (linear - identity) @ basis.T
            )
            translation = translation @ basis.T
        return linear, translation
    if grid.planar:
        basis = grid.resident_basis
        identity = torch.eye(2, device=parameters.device, dtype=parameters.dtype)
        rotation = torch.eye(3, device=parameters.device, dtype=parameters.dtype) + (
            basis @ (build_plane_rotations(parameters[:, 0]) - identity) @ basis.T
        )
        translation = parameters[:, 1:] @ basis.T
    else:
        rotation, translation = (
            build_rotations(parameters[:, :3]),
            parameters[:, 3:],
        )
    return rotation, translation


def build_physical_transform(
    parameters: torch.Tensor, grid: SpatialGrid
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose centered model motion with optional seeded plane placement.

    Parameters
    ----------
    parameters : torch.Tensor
        Batched physical parameters in the model's intrinsic basis.
    grid : Plane or SpatialGrid
        Resident geometry, pivot and optional seeded plane placement.

    Returns
    -------
    linear : torch.Tensor
        Complete world-space linear maps.
    translation : torch.Tensor
        Complete centered physical shifts in mm.
    """
    linear, translation = _build_model_physical_transform(parameters, grid)
    if grid.resident_rotation is not None:
        assert grid.resident_shift is not None
        linear = grid.resident_rotation @ linear
        translation = (grid.resident_rotation @ translation.unsqueeze(-1)).squeeze(
            -1
        ) + grid.resident_shift
    return linear, translation


def _compute_grid_coordinates(parameters, grid, dimensions, *, sampler_order=False):
    """Build normalized moving queries for the native fixed sampling domain.

    Parameters
    ----------
    parameters : torch.Tensor
        Centered model parameters, shaped (batch, n_parameters).
    grid : SpatialGrid
        Fixed-domain sampling geometry.
    dimensions : int
        Number of spatial axes in the sampled images.
    sampler_order : bool, default: False
        Whether to return x/y/z components on the shared resident lattice, as
        `grid_sample` expects, instead of z/y/x components on broadcast axes.

    Returns
    -------
    mapped : torch.Tensor
        Normalized moving positions, shaped (batch, *spatial, 3).
    rotation : torch.Tensor
        World linear maps of the pulls, shaped (batch, 3, 3).
    """
    rotation, translation = build_physical_transform(parameters, grid)
    identity = torch.eye(3, device=parameters.device, dtype=parameters.dtype)
    linear = (
        grid.base
        + grid.world_to_normalized @ (rotation - identity) @ grid.normalized_to_world
    )
    offset = grid.offset + translation @ grid.world_to_normalized.T
    if grid.rotation_offset is not None:
        offset = (
            offset
            + ((rotation - identity) @ grid.rotation_offset)
            @ grid.world_to_normalized.T
        )
    if sampler_order:
        assert grid.resident_coordinates is not None
        # Share one lattice and generate native x/y/z directly, avoiding a dense flip.
        mapped = torch.bmm(
            linear.flip(1), grid.resident_coordinates.expand(len(parameters), -1, -1)
        )
        mapped.add_(offset.flip(1)[..., None])
        shape = tuple(coordinate.numel() for coordinate in grid.coordinates)
        return mapped.transpose(1, 2).reshape(len(parameters), *shape, 3), rotation
    expand = (slice(None),) + (None,) * dimensions
    components = []
    for axis in range(3):
        value = offset[:, axis][expand]
        for column, coordinates in enumerate(grid.coordinates):
            value = value + linear[:, axis, column][expand] * coordinates
        components.append(value)
    return torch.stack(components, dim=-1), rotation


def _sample_grid(
    images: torch.Tensor,
    parameters: torch.Tensor,
    grid: SpatialGrid,
    interpolation: Interpolation,
    displacement: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample independent grids, sharing cached CPU lattices and source storage.

    Parameters
    ----------
    images : torch.Tensor
        Moving images, shaped (batch, *spatial) or broadcast from one image.
    parameters : torch.Tensor
        Centered model parameters, shaped (batch, n_parameters).
    grid : SpatialGrid
        Fixed-domain sampling geometry.
    interpolation : {"linear", "nearest", "bspline"}
        Image interpolation.
    displacement : torch.Tensor, optional
        Physical residual field applied before the parameterized pull. If not
        provided, only the parameterized pull is sampled.

    Returns
    -------
    sampled : torch.Tensor
        Sampled intensities on the fixed domain, shaped (batch, *spatial).
    valid : torch.Tensor
        Boolean geometric support of each sample, shaped like `sampled`.
    """
    cpu_volume = (
        images.device.type == "cpu"
        and not grid.planar
        and grid.slice_basis is None
        and not torch.compiler.is_compiling()
    )
    native_order = (
        cpu_volume
        and grid.resident_coordinates is not None
        and len(parameters) > 1
        and displacement is None
        and interpolation == "linear"  # Preserve nearest-neighbor tie arithmetic.
    )
    mapped, rotation = _compute_grid_coordinates(
        parameters, grid, images.ndim - 1, sampler_order=native_order
    )
    if displacement is not None:
        mapping = grid.world_to_normalized @ rotation @ grid.resident_basis
        return sample_prepared(
            images, displacement, (mapped, mapping, grid), interpolation
        )
    lower = grid.lower.flip(0) if native_order else grid.lower
    upper = grid.upper.flip(0) if native_order else grid.upper
    upper_valid = mapped < upper if grid.slice_basis is not None else mapped <= upper
    valid = ((mapped >= lower) & upper_valid).all(dim=-1)
    sampler_grid = (
        mapped
        if native_order
        else (mapped[..., 1:] if grid.planar else mapped).flip(-1)
    )
    if interpolation == "bspline":
        return sample_cubic_normalized(images, sampler_grid, valid), valid
    if interpolation == "nearest":
        # Image-precision grid_sample resolves half-voxel ties by roundoff and device
        # kernel; double voxel indices match `resample` and SyN tie-breaking.
        return sample_displaced(images, sampler_grid, "nearest"), valid
    sampled = sample_normalized_grid(
        images, sampler_grid.to(images.dtype), interpolation, tile_cpu_volume=cpu_volume
    )
    return sampled, valid


def sample_normalized_grid(
    images: torch.Tensor,
    sampler_grid: torch.Tensor,
    interpolation: Literal["linear", "nearest"],
    *,
    tile_cpu_volume: bool,
) -> torch.Tensor:
    """Sample a normalized PyTorch grid with border padding.

    Parameters
    ----------
    images : torch.Tensor
        Batched planes or volumes without a channel axis.
    sampler_grid : torch.Tensor
        Normalized x/y or x/y/z positions with the same dtype as the images.
    interpolation : {"linear", "nearest"}
        Interpolation mode.
    tile_cpu_volume : bool
        Whether to share a single CPU volume across threads by dividing its grid.

    Returns
    -------
    torch.Tensor
        Intensities on the supplied grid.
    """
    output_shape = sampler_grid.shape[:-1]
    points = prod(output_shape)
    tiles = (
        min(torch.get_num_threads(), points)
        if tile_cpu_volume and len(images) == 1 and not images.requires_grad
        else 1
    )
    if tiles > 1:
        # CPU grid_sample partitions its batch, not its voxels; expand shares the image.
        length = (points + tiles - 1) // tiles
        sampler_grid = sampler_grid.reshape(points, 3)
        if tiles * length != points:
            sampler_grid = F.pad(sampler_grid, (0, 0, 0, tiles * length - points))
        sampler_grid = sampler_grid.reshape(tiles, 1, 1, length, 3)
        images = images.expand(tiles, -1, -1, -1)
    sampled = F.grid_sample(
        images[:, None],
        sampler_grid,
        mode={"linear": "bilinear", "nearest": "nearest"}[interpolation],
        padding_mode="border",
        align_corners=True,
    )[:, 0]
    if tiles > 1:
        sampled = sampled.reshape(-1)[:points].reshape(output_shape)
    return sampled


def _compute_plane_coordinates(parameters, plane):
    """Build planar queries as displacements from identity to limit cancellation.

    Parameters
    ----------
    parameters : torch.Tensor
        Centered in-plane model parameters, shaped (batch, n_parameters).
    plane : Plane
        Intrinsic single-slice geometry.

    Returns
    -------
    grid : torch.Tensor
        Normalized i/j sampling positions, shaped (batch, J, I, 2).
    rotation : torch.Tensor
        In-plane linear maps, shaped (batch, 2, 2).
    """
    if plane.transform == "rigid":
        rotation = build_plane_rotations(parameters[:, 0])
        physical_translation = parameters[:, 1:]
    else:
        rotation, physical_translation = build_intrinsic_linear(parameters, plane)
    # Compose tiny matrices first; dense, skinny GEMMs are slow on CPU and CUDA.
    delta = (
        plane.plane_to_normalized
        @ (rotation - plane.identity)
        @ plane.normalized_to_plane
    )
    if plane.rotation_offset is not None:
        physical_translation = (
            physical_translation + (rotation - plane.identity) @ plane.rotation_offset
        )
    translation = physical_translation @ plane.plane_to_normalized.T
    nx, ny = plane.normalized_i, plane.normalized_j
    # Displacement from identity avoids cancellation at zero motion.
    gx = nx + (
        delta[:, 0, 0, None, None] * nx
        + delta[:, 0, 1, None, None] * ny
        + translation[:, 0, None, None]
    )
    gy = ny + (
        delta[:, 1, 0, None, None] * nx
        + delta[:, 1, 1, None, None] * ny
        + translation[:, 1, None, None]
    )
    return torch.stack((gx, gy), dim=-1), rotation


def prepare_displaced_sampling(
    images: torch.Tensor, parameters: torch.Tensor, geometry: Plane | SpatialGrid
) -> tuple[torch.Tensor, torch.Tensor, Plane | SpatialGrid]:
    """Cache complete seed queries without resampling or prewarping an image.

    Parameters
    ----------
    images : torch.Tensor
        Native images used to determine the spatial dimensionality.
    parameters : torch.Tensor
        Batched complete affine or rigid seed parameters.
    geometry : Plane or SpatialGrid
        Physical geometry of the native fixed and moving grids.

    Returns
    -------
    tuple
        Base normalized queries, physical-to-query maps and resident geometry.
    """
    if isinstance(geometry, SpatialGrid):
        base, rotation = _compute_grid_coordinates(
            parameters, geometry, images.ndim - 1
        )
        mapping = geometry.world_to_normalized @ rotation @ geometry.resident_basis
    else:
        base, rotation = _compute_plane_coordinates(parameters, geometry)
        mapping = geometry.plane_to_normalized @ rotation
    return base, mapping, geometry


def sample_prepared(
    images: torch.Tensor,
    displacement: torch.Tensor,
    prepared: tuple[torch.Tensor, torch.Tensor, Plane | SpatialGrid],
    interpolation: Interpolation = "linear",
    *,
    fitting: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample cached physical queries with image-precision fitting grids.

    Parameters
    ----------
    images : torch.Tensor
        Native source frames with spatial axes last.
    displacement : torch.Tensor
        Component-first physical residual displacement.
    prepared : tuple
        Cached seed queries, component maps and native geometry.
    interpolation : {"linear", "nearest", "bspline"}, default: "linear"
        Source interpolation method. Cubic B-splines are final-image sampling only.
    fitting : bool, default: False
        Whether to use native image-precision grids for differentiable fitting.

    Returns
    -------
    sampled : torch.Tensor
        Source intensities at the complete physical queries.
    valid : torch.Tensor
        Boolean native source support at each queried sample.
    """
    base, mapping, geometry = prepared
    mapped = base + map_displacement(mapping, displacement)
    if isinstance(geometry, SpatialGrid):
        upper = (
            mapped < geometry.upper
            if geometry.slice_basis is not None
            else mapped <= geometry.upper
        )
        valid = ((mapped >= geometry.lower) & upper).all(dim=-1)
        query = (mapped[..., 1:] if geometry.planar else mapped).flip(-1)
    else:
        tolerance = geometry.support_tolerance
        valid = ((mapped >= -1 - tolerance) & (mapped <= 1 + tolerance)).all(dim=-1)
        query = mapped
    if fitting:
        if interpolation == "bspline":
            raise ValueError(
                "Cubic B-spline interpolation is for final resampling only."
            )
        return F.grid_sample(
            images[:, None],
            query.to(images.dtype),
            mode={"linear": "bilinear", "nearest": "nearest"}[interpolation],
            padding_mode="border",
            align_corners=True,
        )[:, 0], valid
    if interpolation == "bspline":
        return sample_cubic_normalized(images, query, valid), valid
    return sample_displaced(images, query, interpolation), valid


def map_displacement(
    matrix: torch.Tensor, field: torch.Tensor, axes: tuple[int, ...] | None = None
) -> torch.Tensor:
    """Apply small geometry matrices without strided per-voxel batched GEMMs.

    Parameters
    ----------
    matrix : torch.Tensor
        Batched component maps.
    field : torch.Tensor
        Component-first physical vectors with spatial axes last.
    axes : tuple of int, optional
        Single nonzero column in each matrix row for axis-aligned maps.

    Returns
    -------
    torch.Tensor
        Mapped vectors with components last and broadcasting over frames.
    """
    if (
        field.device.type == "cpu"
        and axes is None
        and not torch.compiler.is_compiling()
    ):
        batch = max(matrix.shape[0], field.shape[0])
        dtype = torch.promote_types(matrix.dtype, field.dtype)
        values = field.to(dtype).reshape(*field.shape[:2], -1).expand(batch, -1, -1)
        mapped = torch.bmm(matrix.to(dtype).expand(batch, -1, -1), values)
        # Downstream samplers and norms need the original contiguous component-last layout.
        return (
            mapped.reshape(batch, matrix.shape[1], *field.shape[2:])
            .movedim(1, -1)
            .contiguous()
        )
    expand = (-1,) + (1,) * (field.ndim - 2)
    components = []
    for row in range(matrix.shape[-2]):
        if axes is not None:
            column = axes[row]
            value = matrix[:, row, column].reshape(expand) * field[:, column]
        else:
            value = matrix[:, row, 0].reshape(expand) * field[:, 0]
            for column in range(1, field.shape[1]):
                value = (
                    value + matrix[:, row, column].reshape(expand) * field[:, column]
                )
        components.append(value)
    return torch.stack(components, dim=-1)


def sample_nearest(
    images: torch.Tensor, coordinates: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Sample nearest neighbors using fractional array indices.

    Parameters
    ----------
    images : torch.Tensor
        Source images with a leading batch dimension.
    coordinates : tuple of torch.Tensor
        Batched source positions, one tensor per spatial axis in array order.

    Returns
    -------
    torch.Tensor
        Selected source values with the query shape. Positions within
        `NEAREST_TIE_TOLERANCE` voxels of a half-integer select the even index.
        Callers apply the geometric validity mask.
    """
    index = torch.zeros_like(coordinates[0], dtype=torch.int64)
    for size, coordinate in zip(images.shape[1:], coordinates, strict=True):
        coordinate = coordinate.clamp(0, size - 1)
        lower = coordinate.floor()
        # Affine roundoff otherwise breaks mathematically exact ties, e.g. on
        # half-voxel-offset downsampled grids, to either side irregularly.
        tie = ((coordinate - lower) - 0.5).abs() <= NEAREST_TIE_TOLERANCE
        coordinate = torch.where(tie, lower + 0.5, coordinate)
        index.mul_(size).add_(coordinate.round().long())
    return images.flatten(1).gather(1, index.flatten(1)).reshape(index.shape)


def sample_displaced(
    images: torch.Tensor,
    normalized: torch.Tensor,
    interpolation: Literal["linear", "nearest"],
) -> torch.Tensor:
    """Interpolate with double geometry and fixed-order image arithmetic.

    Unlike float32 normalized grid_sample, voxel coordinates are not quantized before
    selecting interpolation cells. At float32-image voxel knots, remove only double
    roundoff and choose a consistent one-sided gradient on both devices. Final
    float64 interpolation retains unsnapped float64 coordinates and weights.

    Parameters
    ----------
    images : torch.Tensor
        Source frames with spatial axes last.
    normalized : torch.Tensor
        Normalized source queries with coordinate components last.
    interpolation : {"linear", "nearest"}
        Source interpolation method.

    Returns
    -------
    torch.Tensor
        Source intensities sampled in image dtype; support is checked by the caller.
    """
    native_coordinates = (
        (component + 1) * ((size - 1) / 2)
        for size, component in zip(
            images.shape[1:], reversed(normalized.unbind(-1)), strict=True
        )
    )
    if interpolation == "nearest":
        return sample_nearest(images, tuple(native_coordinates))
    native_cpu = (
        images.device.type == "cpu"
        and images.dtype == torch.float32
        and min(images.shape[1:]) > 1
    )
    coordinates = []
    for size, coordinate in zip(images.shape[1:], native_coordinates, strict=True):
        if images.dtype == torch.float32:
            nearest = coordinate.round()
            snapped_knot = nearest
            if native_cpu:
                # Preserve the fitting derivative side through normalization roundoff.
                snapped_knot = torch.where(
                    (nearest > 0) & (nearest < size - 1), nearest + 1e-10, nearest
                )
            snapped = torch.where(
                (coordinate - nearest).abs() < 1e-10, snapped_knot, coordinate
            )
            coordinate = coordinate + (snapped - coordinate).detach()
        coordinate = torch.where(
            (coordinate > 0) & (coordinate < size - 1),
            coordinate,
            coordinate.detach().clamp(0, size - 1),
        )
        coordinates.append(coordinate)
    if native_cpu:
        normalized_cpu = [
            c / ((size - 1) / 2) - 1
            for c, size in zip(coordinates, images.shape[1:], strict=True)
        ]
        query = torch.stack(normalized_cpu[::-1], dim=-1)
        return F.grid_sample(
            images[:, None].double(),
            query,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0].float()
    return sample_linear_at_indices(images, tuple(coordinates))


def sample_linear_at_indices(
    images: torch.Tensor,
    coordinates: tuple[torch.Tensor, ...],
    *,
    skip_aligned_axes: bool = False,
) -> torch.Tensor:
    """Interpolate using distances from neighboring voxel centers.

    Parameters
    ----------
    images : torch.Tensor
        Source images with a leading batch dimension.
    coordinates : tuple of torch.Tensor
        Batched positions in array order, clamped to each source axis.
    skip_aligned_axes : bool, default: False
        Whether to skip zero-weight neighbors on axes with fixed integer coordinates.
        Use only when coordinate derivatives are unnecessary.

    Returns
    -------
    torch.Tensor
        Interpolated values with the query shape and source dtype.
    """
    # Reuse flattened neighbor offsets across all corners of an interpolation cell.
    stride = prod(images.shape[1:])
    base = torch.zeros_like(coordinates[0], dtype=torch.long)
    neighbors = []
    for size, coordinate in zip(images.shape[1:], coordinates, strict=True):
        stride //= size
        lower = coordinate.long()
        base.add_(lower, alpha=stride)
        fraction = (coordinate - lower).to(images.dtype)
        # A fixed, integer-aligned axis contributes only its lower neighbor.
        # Keep both sides when differentiating coordinates at voxel centers.
        if skip_aligned_axes and not fraction.any():
            continue
        step = (lower < size - 1).long().mul_(stride)
        neighbors.append(((None, 1 - fraction), (step, fraction)))
    pixels = images.flatten(1)
    if not neighbors:
        return pixels.gather(1, base.flatten(1)).reshape(base.shape)
    result = images.new_zeros(base.shape)
    for corner in product(*neighbors):
        index = base
        for step, _ in corner:
            if step is not None:
                index = index + step
        weight = corner[0][1]
        for _, factor in corner[1:]:
            weight = weight * factor
        values = pixels.gather(1, index.flatten(1)).reshape(index.shape)
        result = result + weight * values
    return result


def build_plane_rotations(angles: torch.Tensor) -> torch.Tensor:
    """Build differentiable 2D rotations.

    Parameters
    ----------
    angles : (B,) torch.Tensor
        Rotation angles in radians.

    Returns
    -------
    (B, 2, 2) torch.Tensor
        Physical plane rotations.
    """
    c, s = angles.cos(), angles.sin()
    return torch.stack((c, -s, s, c), dim=-1).reshape(-1, 2, 2)


def sample_rigid(
    images: torch.Tensor,
    parameters: torch.Tensor,
    plane: Plane | SpatialGrid,
    *,
    interpolation: Interpolation = "linear",
    displacement: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pull-sample the fixed domain under the geometry's centered physical model.

    Parameters
    ----------
    images : (B, H, W) or (B, D, H, W) torch.Tensor
        Moving image intensities.
    parameters : (B, P) torch.Tensor
        Rigid slices: angle and intrinsic i/j translations. Rigid volumes: world
        z/y/x rotation vector (right-handed XYZ), then z/y/x translation.
        Translation: d center shifts. Affine: d*d row-major identity deviations
        then d center shifts, where d=2 in the plane or 3 for volumes.
    plane : Plane or SpatialGrid
        Fixed/moving geometry, on the image device and parameter dtype.
        Fitting uses image-precision normalized grids. Final cubic sampling keeps
        float64 queries and coefficients on the image device.
    interpolation : {"linear", "nearest", "bspline"}, default: "linear"
        Sampling rule; registration fitting always uses linear. bspline selects
        prefiltered cubic B-splines with whole-sample mirror boundaries.
    displacement : torch.Tensor, optional
        SyN's physical midpoint-to-fixed-domain displacement, component-first.
        Uses intrinsic i/j components for planes and world z/y/x for volumes;
        applied before the parameterized seed. The None path is unchanged.

    Returns
    -------
    sampled : torch.Tensor
        Fixed-domain images with border extension pending explicit fill.
    valid : torch.Tensor
        Pixel-center support mask, excluding out-of-field samples.
    """
    if isinstance(plane, SpatialGrid):
        return _sample_grid(images, parameters, plane, interpolation, displacement)
    grid, rotation = _compute_plane_coordinates(parameters, plane)
    if displacement is not None:
        mapping = plane.plane_to_normalized @ rotation
        return sample_prepared(
            images, displacement, (grid, mapping, plane), interpolation
        )
    tolerance = plane.support_tolerance
    valid = ((grid >= -1 - tolerance) & (grid <= 1 + tolerance)).all(dim=-1)
    if interpolation == "bspline":
        return sample_cubic_normalized(images, grid, valid), valid
    if interpolation == "nearest":
        # Match `resample` tie-breaking; see `_sample_grid`.
        return sample_displaced(images, grid, "nearest"), valid
    sampled = F.grid_sample(
        images[:, None],
        grid.to(images.dtype),
        mode={"linear": "bilinear", "nearest": "nearest"}[interpolation],
        padding_mode="border",
        align_corners=True,
    )[:, 0]
    return sampled, valid


def recover_initial_parameters(
    transforms: npt.ArrayLike, plane: Plane | SpatialGrid, count: int
) -> npt.NDArray[np.float64]:
    """Validate world pulls and recover centered physical model parameters.

    Parameters
    ----------
    transforms : array-like or xarray.DataArray
        Shared or per-frame homogeneous world pulls; labelled units are normalized.
    plane : Plane or SpatialGrid
        Native physical geometry and requested model.
    count : int
        Number of moving frames, including any implicit reference.

    Returns
    -------
    numpy.ndarray
        Batched physical parameters in the model's working basis.

    Raises
    ------
    ValueError
        If seed shape, geometry, homogeneous structure or model constraints fail.
    """
    values = validate_matrices(transforms, count)
    if isinstance(plane, SpatialGrid) and plane.plane_rotation is not None:
        values = values.copy()
        displacement = (
            np.einsum("bij,j->bi", values[:, :3, :3] - np.eye(3), plane.center)
            + values[:, :3, 3]
        )
        values[:, :3, :3] = plane.plane_rotation.swapaxes(-2, -1) @ values[:, :3, :3]
        displacement = np.vecmat(displacement - plane.plane_shift, plane.plane_rotation)
        values[:, :3, 3] = displacement - np.einsum(
            "bij,j->bi", values[:, :3, :3] - np.eye(3), plane.center
        )
    if plane.transform != "rigid":
        return recover_linear_parameters(values, plane)
    rotations = values[:, :3, :3]
    if not np.allclose(
        rotations.transpose(0, 2, 1) @ rotations, np.eye(3), rtol=0, atol=1e-6
    ) or not np.allclose(np.linalg.det(rotations), 1, rtol=0, atol=1e-6):
        raise ValueError(
            "initial_transform must be proper rigid: no scale, shear or reflection."
        )
    translations = (
        np.einsum("bij,j->bi", rotations - np.eye(3), plane.center) + values[:, :3, 3]
    )
    # Remove only accepted float32 roundoff, preserving the mapped fixed center.
    left, _, right = np.linalg.svd(rotations)
    rotations = left @ right
    planar = isinstance(plane, Plane) or plane.planar
    if planar:
        basis = plane.basis
        intrinsic = basis.T @ rotations @ basis
        embedded = np.eye(3) + basis @ (intrinsic - np.eye(2)) @ basis.T
        in_plane = translations @ basis
        ell = float(plane.parameter_scale[1].cpu())
        tolerance = 1e-5 * ell + 32 * np.finfo(float).eps * max(
            1, np.abs(plane.center).max()
        )
        if not np.allclose(rotations, embedded, rtol=0, atol=1e-6) or not np.allclose(
            translations, in_plane @ basis.T, rtol=0, atol=tolerance
        ):
            raise ValueError(
                "Slice initial_transform must preserve the fixed plane after accounting for seeded plane placement; use align_planes when centering cannot correct tilt."
            )
        angles = np.arctan2(
            intrinsic[:, 1, 0] - intrinsic[:, 0, 1],
            intrinsic[:, 0, 0] + intrinsic[:, 1, 1],
        )
        return np.column_stack((angles, in_plane))
    vectors = []
    for rotation in rotations[:, ::-1, ::-1]:
        # Largest quaternion component avoids the axis-angle singularity at pi.
        q = np.empty(4)
        trace = np.trace(rotation)
        if trace > 0:
            scale = 2 * np.sqrt(1 + trace)
            q[:3] = (
                np.array(
                    [
                        rotation[2, 1] - rotation[1, 2],
                        rotation[0, 2] - rotation[2, 0],
                        rotation[1, 0] - rotation[0, 1],
                    ]
                )
                / scale
            )
            q[3] = scale / 4
        else:
            i = int(np.argmax(np.diag(rotation)))
            j, k = (i + 1) % 3, (i + 2) % 3
            scale = 2 * np.sqrt(1 + rotation[i, i] - rotation[j, j] - rotation[k, k])
            q[i] = scale / 4
            q[j] = (rotation[j, i] + rotation[i, j]) / scale
            q[k] = (rotation[k, i] + rotation[i, k]) / scale
            q[3] = (rotation[k, j] - rotation[j, k]) / scale
        if q[3] < 0:
            q = -q
        length = np.linalg.norm(q[:3])
        vectors.append(
            q[:3][::-1] * (2 * np.arctan2(length, q[3]) / length if length else 2)
        )
    return np.column_stack((vectors, translations))


def _build_model_world_matrices(
    parameters: npt.ArrayLike, plane: Plane | SpatialGrid
) -> npt.NDArray[np.float64]:
    """Embed centered model transforms in homogeneous world z/y/x coordinates.

    Parameters
    ----------
    parameters : (B, P) array-like
        Rigid slice angle/i/j shifts or volume rotation-vector/shifts; translation
        d center shifts; affine d*d row-major identity deviations then d shifts.
        Rotation uses radians; affine entries are dimensionless; shifts use mm.
    plane : Plane or SpatialGrid
        World basis and fixed-domain rotation center.

    Returns
    -------
    transforms : (B, 4, 4) numpy.ndarray
        Fixed-world-to-moving-world pull matrices.
    """
    if plane.transform != "rigid":
        return build_linear_world_matrices(parameters, plane)
    values = np.asarray(parameters, dtype=np.float64)
    if isinstance(plane, SpatialGrid) and not plane.planar:
        rotation = build_rotations(torch.from_numpy(values[:, :3])).numpy()
        matrices = np.broadcast_to(np.eye(4), (len(values), 4, 4)).copy()
        matrices[:, :3, :3] = rotation
        matrices[:, :3, 3] = values[:, 3:] - np.einsum(
            "bij,j->bi", rotation - np.eye(3), plane.center
        )
        return matrices
    angles = values[:, 0]
    c, s = np.cos(angles), np.sin(angles)
    rotations = np.stack((c, -s, s, c), axis=-1).reshape(-1, 2, 2)
    matrices = np.broadcast_to(np.eye(4), (len(values), 4, 4)).copy()
    projector = plane.basis @ plane.basis.T
    linear = plane.basis @ rotations @ plane.basis.T + np.eye(3) - projector
    matrices[:, :3, :3] = linear
    matrices[:, :3, 3] = (
        plane.center + values[:, 1:] @ plane.basis.T - linear @ plane.center
    )
    matrices[~values.any(axis=1)] = np.eye(4)
    return matrices


def build_world_matrices(parameters, plane):
    """Export the complete fixed-world-to-moving-world pull, including plane placement.

    Parameters
    ----------
    parameters : array-like
        Physical model parameters, shaped (batch, parameters_per_frame).
    plane : Plane or SpatialGrid
        Resident geometry, model and optional seeded plane placement.

    Returns
    -------
    numpy.ndarray
        Complete homogeneous world z/y/x pulls, shaped (batch, 4, 4).
    """
    matrices = _build_model_world_matrices(parameters, plane)
    if isinstance(plane, SpatialGrid) and plane.plane_rotation is not None:
        displacement = (
            np.einsum("bij,j->bi", matrices[:, :3, :3] - np.eye(3), plane.center)
            + matrices[:, :3, 3]
        )
        matrices[:, :3, :3] = plane.plane_rotation @ matrices[:, :3, :3]
        displacement = np.matvec(plane.plane_rotation, displacement) + plane.plane_shift
        matrices[:, :3, 3] = displacement - np.einsum(
            "bij,j->bi", matrices[:, :3, :3] - np.eye(3), plane.center
        )
    return matrices
