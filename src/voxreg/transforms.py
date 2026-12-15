"""World-space transform types and their storage as registration result subtrees.

Transforms map world z/y/x points in millimetres from a source space to a target
space. Registration returns fixed-world-to-moving-world pulls as `forward` and
their moving-world-to-fixed-world counterparts as `inverse`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import dask.array as da
import numpy as np
import numpy.typing as npt
import xarray as xr
from voxeldata import canonicalize_voxeldata

from voxreg.geometry import VOXEL_DIMS, validate_registration_geometry

MATRIX_DIMS = ("world_out", "world_in")
"""Dimensions of a homogeneous world matrix."""

MATRIX_AXES = ["z", "y", "x", "1"]
"""Homogeneous world axis labels of each matrix dimension."""


class Transform(ABC):
    """World z/y/x point map in millimetres.

    `a @ b` composes two transforms into a `Composite` that applies `b` first.
    """

    def __matmul__(self, other: "Transform") -> "Composite":
        """Compose with another transform applied first.

        Parameters
        ----------
        other : Transform
            Transform applied before this one.

        Returns
        -------
        Composite
            The map `x -> self(other(x))`.
        """
        return Composite((self, other))

    @abstractmethod
    def inverse(self) -> "Transform":
        """Return the inverse map.

        Returns
        -------
        Transform
            Map from this transform's target space back to its source space.
        """

    @abstractmethod
    def isel(self, **indexers: Any) -> "Transform":
        """Select frames or other batch dimensions of every stored array.

        Parameters
        ----------
        **indexers : object
            Integer or slice selections keyed by dimension name. Arrays without a
            dimension are left unchanged.

        Returns
        -------
        Transform
            Transform of the same type on the selected batch.
        """


# Array fields make `==` elementwise, so leaf transforms compare by identity.
@dataclass(frozen=True, eq=False, init=False)
class Affine(Transform):
    """Homogeneous affine map, shared or one per frame.

    Parameters
    ----------
    matrix : xarray.DataArray or array-like
        Labelled `[time,] world_out, world_in` matrices, or one plain `(4, 4)`
        millimetre matrix, which is labelled on construction.

    Attributes
    ----------
    matrix : xarray.DataArray
        World z/y/x matrices in millimetres with dimensions
        `[time,] world_out, world_in`.
    """

    matrix: xr.DataArray

    def __init__(self, matrix: xr.DataArray | npt.ArrayLike) -> None:
        """Label plain matrices and check matrix dimensions.

        Parameters
        ----------
        matrix : xarray.DataArray or array-like
            Labelled `[time,] world_out, world_in` matrices, or one plain
            `(4, 4)` millimetre matrix.

        Raises
        ------
        ValueError
            If the matrix is not `(4, 4)` or a labelled `(time, 4, 4)` stack.
        """
        if not isinstance(matrix, xr.DataArray):
            values = np.asarray(matrix, dtype=np.float64)
            if values.shape != (4, 4):
                raise ValueError(
                    "Plain affine matrices must be (4, 4); label per-frame "
                    "matrices as a DataArray with dimensions time/world_out/world_in."
                )
            matrix = xr.DataArray(
                values,
                dims=MATRIX_DIMS,
                coords={dim: MATRIX_AXES for dim in MATRIX_DIMS},
                attrs={"spatial_units": "mm"},
            )
        if matrix.dims not in (MATRIX_DIMS, ("time", *MATRIX_DIMS)) or matrix.shape[
            -2:
        ] != (4, 4):
            raise ValueError(
                "Affine matrices must have dimensions [time,] world_out/world_in "
                "and shape (4, 4) per frame."
            )
        object.__setattr__(self, "matrix", matrix)

    def inverse(self) -> "Affine":
        """Return the exact matrix inverse.

        Returns
        -------
        Affine
            Inverted matrices with the same labels.
        """
        data = self.matrix.data
        if isinstance(data, da.Array):
            whole = data.rechunk({data.ndim - 2: -1, data.ndim - 1: -1})
            inverted = da.map_blocks(np.linalg.inv, whole, dtype=np.float64)
        else:
            inverted = np.linalg.inv(data)
        return Affine(self.matrix.copy(data=inverted))

    def isel(self, **indexers: Any) -> "Affine":
        """Select frames of a per-frame matrix stack.

        Parameters
        ----------
        **indexers : object
            Integer or slice selections keyed by dimension name.

        Returns
        -------
        Affine
            Selected matrices.
        """
        return Affine(self.matrix.isel(indexers, missing_dims="ignore", drop=True))


@dataclass(frozen=True, eq=False)
class DisplacementField(Transform):
    """Displacement sampled on a VoxelData lattice: `x -> x + u(x)`.

    Between lattice nodes, displacements are interpolated linearly. Points
    beyond half a voxel outside the lattice get zero displacement, as in ITK.

    Attributes
    ----------
    displacement : xarray.DataArray
        VoxelData with a `world_component` dimension ordered z/y/x, optionally
        a `time` dimension, and `attrs["spatial_units"]` giving the displacement
        length unit.
    """

    displacement: xr.DataArray

    def __post_init__(self) -> None:
        """Check components, units and lattice geometry.

        Raises
        ------
        ValueError
            If the array is not displacement VoxelData.
        """
        _validate_lattice_vectors(self.displacement, "Displacements")

    def inverse(self) -> Transform:
        """Refuse inversion: a sampled field has no closed-form inverse.

        Returns
        -------
        Transform
            Never returns.

        Raises
        ------
        NotImplementedError
            Always; registration results provide their inverse transforms.
        """
        raise NotImplementedError(
            "Displacement fields have no closed-form inverse; use the inverse "
            "transform returned by registration."
        )

    def isel(self, **indexers: Any) -> "DisplacementField":
        """Select frames of a per-frame field.

        Parameters
        ----------
        **indexers : object
            Integer or slice selections keyed by dimension name.

        Returns
        -------
        DisplacementField
            Selected displacements.
        """
        return DisplacementField(
            self.displacement.isel(indexers, missing_dims="ignore", drop=True)
        )


@dataclass(frozen=True, eq=False)
class BSpline(Transform):
    """Cubic B-spline displacement on a control-point lattice: `x -> x + u(x)`.

    `u(x)` sums the coefficients of the 4 nearest control points per axis,
    weighted by uniform cubic B-spline basis functions, as in ITK's
    `BSplineTransform`. Points whose continuous control index lies outside
    `[1, n - 2]` on any axis of `n` control points get zero displacement, which
    matches ITK's valid region. A single-slice lattice is a plane and ignores
    `k`, like `DisplacementField`.

    Attributes
    ----------
    coefficients : xarray.DataArray
        VoxelData on the control lattice with a `world_component` dimension
        ordered z/y/x, optionally a `time` dimension, and
        `attrs["spatial_units"]` giving the coefficient length unit. Each
        lattice axis has at least 4 control points, or exactly 1 along `k`.

    References
    ----------
    https://itk.org/Doxygen/html/classitk_1_1BSplineTransform.html
    """

    coefficients: xr.DataArray

    def __post_init__(self) -> None:
        """Check components, units, lattice geometry and control-point counts.

        Raises
        ------
        ValueError
            If the array is not coefficient VoxelData on a cubic lattice.
        """
        _validate_lattice_vectors(self.coefficients, "B-spline coefficients")
        sizes = [self.coefficients.sizes[d] for d in VOXEL_DIMS]
        if sizes[0] == 1:
            sizes = sizes[1:]
        if min(sizes) < 4:
            raise ValueError(
                "Cubic B-spline lattices need at least 4 control points per axis, "
                "or exactly 1 along k for planes."
            )

    def inverse(self) -> Transform:
        """Refuse inversion: a B-spline has no closed-form inverse.

        Returns
        -------
        Transform
            Never returns.

        Raises
        ------
        NotImplementedError
            Always; registration results provide their inverse transforms.
        """
        raise NotImplementedError(
            "B-splines have no closed-form inverse; use the inverse transform "
            "returned by registration."
        )

    def isel(self, **indexers: Any) -> "BSpline":
        """Select frames of per-frame coefficients.

        Parameters
        ----------
        **indexers : object
            Integer or slice selections keyed by dimension name.

        Returns
        -------
        BSpline
            Selected coefficients.
        """
        return BSpline(
            self.coefficients.isel(indexers, missing_dims="ignore", drop=True)
        )


def _validate_lattice_vectors(values: xr.DataArray, name: str) -> None:
    """Check that an array holds world vectors on a VoxelData lattice.

    Parameters
    ----------
    values : xarray.DataArray
        Candidate displacements or coefficients.
    name : str
        Capitalized description used in error messages.

    Raises
    ------
    ValueError
        If components, units, dimensions or lattice geometry are invalid.
    """
    if (
        not isinstance(values, xr.DataArray)
        or "world_component" not in values.dims
        or list(values.world_component.values) != ["z", "y", "x"]
        or "spatial_units" not in values.attrs
    ):
        raise ValueError(
            f"{name} must be VoxelData with a world_component dimension "
            "ordered z/y/x and attrs['spatial_units']."
        )
    extra = set(values.dims) - {"time", "world_component", *VOXEL_DIMS}
    if extra:
        raise ValueError(f"Unsupported {name} dimensions: {sorted(map(str, extra))}.")
    validate_registration_geometry(get_field_lattice(values))


@dataclass(frozen=True)
class Composite(Transform):
    """Sequence of transforms applied last to first, as in ITK and ANTs.

    `Composite((a, b))` maps `x` to `a(b(x))`, like `a @ b`. Nested composites
    are flattened.

    Attributes
    ----------
    transforms : tuple of Transform
        Members in ITK order: the last member is applied first.
    """

    transforms: tuple[Transform, ...]

    def __post_init__(self) -> None:
        """Flatten nested composites and check members.

        Raises
        ------
        TypeError
            If a member is not a transform.
        ValueError
            If there are no members.
        """
        members: list[Transform] = []
        for member in self.transforms:
            if not isinstance(member, Transform):
                raise TypeError("Composite members must be transforms.")
            members.extend(
                member.transforms if isinstance(member, Composite) else (member,)
            )
        if not members:
            raise ValueError("Composite needs at least one transform.")
        object.__setattr__(self, "transforms", tuple(members))

    def inverse(self) -> "Composite":
        """Invert each member and reverse their order.

        Returns
        -------
        Composite
            Inverse map, if every member has one.
        """
        return Composite(tuple(t.inverse() for t in reversed(self.transforms)))

    def isel(self, **indexers: Any) -> "Composite":
        """Select the same batch from every member.

        Parameters
        ----------
        **indexers : object
            Integer or slice selections keyed by dimension name.

        Returns
        -------
        Composite
            Members on the selected batch.
        """
        return Composite(tuple(t.isel(**indexers) for t in self.transforms))


def get_field_lattice(field: xr.DataArray) -> xr.DataArray:
    """Return one displacement component as scalar VoxelData on the field lattice.

    Parameters
    ----------
    field : xarray.DataArray
        Displacement VoxelData with a `world_component` dimension.

    Returns
    -------
    xarray.DataArray
        First component with dimensions `[time,] k, j, i`.
    """
    scalar = field.isel(world_component=0, drop=True)
    return scalar.transpose(*(("time",) if "time" in scalar.dims else ()), *VOXEL_DIMS)


def flatten_transform(transform: Transform) -> tuple[Any, list[xr.DataArray]]:
    """Split a transform into a picklable structure and its arrays.

    Parameters
    ----------
    transform : Transform
        Transform to split.

    Returns
    -------
    structure : object
        Nested member types without array data.
    arrays : list of xarray.DataArray
        Stored arrays in member order.
    """
    if isinstance(transform, Affine):
        return "affine", [transform.matrix]
    if isinstance(transform, DisplacementField):
        return "displacement_field", [transform.displacement]
    if isinstance(transform, BSpline):
        return "bspline", [transform.coefficients]
    assert isinstance(transform, Composite)
    structures, arrays = [], []
    for member in transform.transforms:
        structure, member_arrays = flatten_transform(member)
        structures.append(structure)
        arrays.extend(member_arrays)
    return tuple(structures), arrays


def unflatten_transform(structure: Any, arrays: list[xr.DataArray]) -> Transform:
    """Rebuild a transform split by `flatten_transform`.

    Parameters
    ----------
    structure : object
        Nested member types.
    arrays : list of xarray.DataArray
        Stored arrays in member order.

    Returns
    -------
    Transform
        Rebuilt transform.
    """
    remaining = iter(arrays)

    def build(node: Any) -> Transform:
        """Consume the arrays of one structure node.

        Parameters
        ----------
        node : object
            Member type or tuple of member structures.

        Returns
        -------
        Transform
            Rebuilt member.
        """
        if node == "affine":
            return Affine(next(remaining))
        if node == "displacement_field":
            return DisplacementField(next(remaining))
        if node == "bspline":
            return BSpline(next(remaining))
        return Composite(tuple(build(member) for member in node))

    return build(structure)


def build_transform_nodes(transform: Transform, path: str) -> dict[str, xr.Dataset]:
    """Lay out a transform as DataTree nodes below `path`.

    Each node records its type in `attrs["transform"]`. Affine nodes hold a
    `matrix` variable, displacement nodes a `displacement` variable, B-spline
    nodes a `coefficients` variable, and composite nodes hold their members as children `0`, `1`, ... in ITK order.

    Parameters
    ----------
    transform : Transform
        Transform to store.
    path : str
        Absolute node path of the transform root.

    Returns
    -------
    dict of str to xarray.Dataset
        Datasets keyed by absolute node path.
    """
    if isinstance(transform, Affine):
        node = xr.Dataset({"matrix": transform.matrix}, attrs={"transform": "affine"})
        return {path: node}
    if isinstance(transform, DisplacementField):
        node = xr.Dataset(
            {"displacement": canonicalize_voxeldata(transform.displacement)},
            attrs={"transform": "displacement_field"},
        )
        return {path: node}
    if isinstance(transform, BSpline):
        node = xr.Dataset(
            {"coefficients": canonicalize_voxeldata(transform.coefficients)},
            attrs={"transform": "bspline"},
        )
        return {path: node}
    assert isinstance(transform, Composite)
    nodes = {path: xr.Dataset(attrs={"transform": "composite"})}
    for index, member in enumerate(transform.transforms):
        nodes.update(build_transform_nodes(member, f"{path}/{index}"))
    return nodes


def read_transform(node: xr.DataTree) -> Transform:
    """Rebuild a transform stored by `build_transform_nodes`.

    Parameters
    ----------
    node : xarray.DataTree
        Transform root node.

    Returns
    -------
    Transform
        Stored transform.

    Raises
    ------
    ValueError
        If the node does not store a transform.
    """
    kind = node.attrs.get("transform")
    if kind == "affine":
        return Affine(node.to_dataset()["matrix"])
    if kind == "displacement_field":
        return DisplacementField(node.to_dataset()["displacement"])
    if kind == "bspline":
        return BSpline(node.to_dataset()["coefficients"])
    if kind == "composite":
        return Composite(
            tuple(
                read_transform(node.children[str(i)]) for i in range(len(node.children))
            )
        )
    raise ValueError(f"Node {node.path!r} does not store a transform.")


def get_time_coordinate(arrays: list[xr.DataArray]) -> xr.DataArray | None:
    """Return the shared time coordinate of per-frame transform arrays.

    Parameters
    ----------
    arrays : list of xarray.DataArray
        Stored transform arrays.

    Returns
    -------
    xarray.DataArray or None
        Time coordinate of the first per-frame array, or None when all arrays
        are shared across frames.

    Raises
    ------
    ValueError
        If per-frame arrays disagree on time labels.
    """
    timed = [array for array in arrays if "time" in array.dims]
    if not timed:
        return None
    index = timed[0].get_index("time")
    if not all(array.get_index("time").equals(index) for array in timed[1:]):
        raise ValueError("Per-frame transform members must share time labels.")
    return timed[0]["time"]


def label_matrices(values: Any, time: xr.DataArray | None) -> xr.DataArray:
    """Label millimetre world matrices for an `Affine`.

    Parameters
    ----------
    values : numpy.ndarray or dask.array.Array
        Matrices shaped (4, 4), or (time, 4, 4) when `time` is provided.
    time : xarray.DataArray, optional
        Frame labels of a per-frame stack.

    Returns
    -------
    xarray.DataArray
        Matrices with dimensions `[time,] world_out, world_in`.
    """
    dims = MATRIX_DIMS if time is None else ("time", *MATRIX_DIMS)
    coords: dict[str, Any] = {dim: MATRIX_AXES for dim in MATRIX_DIMS}
    if time is not None:
        coords["time"] = time
    return xr.DataArray(values, dims=dims, coords=coords, attrs={"spatial_units": "mm"})


def label_displacement(
    values: Any, reference: xr.DataArray, time: xr.DataArray | None
) -> xr.DataArray:
    """Label millimetre world displacements on a reference lattice.

    Parameters
    ----------
    values : numpy.ndarray or dask.array.Array
        Displacements shaped ([time,] 3, K, J, I) with z/y/x components.
    reference : xarray.DataArray
        Spatial VoxelData defining the lattice.
    time : xarray.DataArray, optional
        Frame labels of per-frame displacements.

    Returns
    -------
    xarray.DataArray
        Displacement VoxelData with dimensions `[time,] world_component, k, j, i`.
    """
    template = reference.drop_vars("time", errors="ignore")
    if time is not None:
        template = template.expand_dims(time=time.values).assign_coords(
            {
                name: coord
                for name, coord in time.coords.items()
                if coord.dims == ("time",)
            }
        )
    dims = (() if time is None else ("time",)) + ("world_component", *VOXEL_DIMS)
    result = (
        template.expand_dims(world_component=["z", "y", "x"])
        .transpose(*dims)
        .copy(data=values)
    )
    result.attrs = {"spatial_units": "mm", "units": "mm"}
    result.name = "displacement"
    return result.drop_encoding()
