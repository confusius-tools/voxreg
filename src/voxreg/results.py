"""Registration trees, shared status codes and native-grid result assembly."""

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field

import numpy as np
import numpy.typing as npt
import torch
import xarray as xr

from voxreg.transforms import Transform, build_transform_nodes, read_transform

STATUS_LABELS: npt.NDArray[np.str_] = np.array(
    [
        "running",
        "converged",
        "insufficient_overlap",
        "invalid_metric",
        "reference",
        "max_iterations",
        "invalid_transform",
        "skipped",
    ]
)
"""Per-frame optimizer status labels shared by linear, nonlinear and staged fits."""


def assemble_result_tree(
    registered: xr.DataArray,
    valid: xr.DataArray,
    forward: Transform | None,
    diagnostics: xr.Dataset,
    inverse: Transform | None = None,
    stages: tuple[xr.Dataset, ...] | None = None,
) -> xr.DataTree:
    """Assemble node-local registration outputs into one saveable tree.

    Parameters
    ----------
    registered : xarray.DataArray
        Original intensities resampled on the fixed grid, retaining moving dtype.
    valid : xarray.DataArray
        Boolean VoxelData support mask on the registered image grid.
    forward : Transform, optional
        Fixed-world-to-moving-world pull.
    diagnostics : xarray.Dataset
        Summary fitting and execution diagnostics.
    inverse : Transform, optional
        Moving-world-to-fixed-world pull.
    stages : tuple of xarray.Dataset, optional
        Independent stage diagnostics in execution order.

    Returns
    -------
    xarray.DataTree
        Images at `images/registered` and `images/valid`, summary at
        `diagnostics`, optional transform subtrees at `forward` and `inverse`
        (read them with `result.vr.forward` and `result.vr.inverse`), and
        optional stage diagnostics at `stages/0`, etc. All spatial coordinates
        are local to leaf nodes. Lazy outputs retain shared task identities for
        a single `voxeldata.save` write.
    """
    nodes = {
        "/images": xr.Dataset({"registered": registered, "valid": valid}),
        "/diagnostics": diagnostics,
    }
    conventions = {
        "forward": "fixed-world-to-moving-world pull",
        "inverse": "moving-world-to-fixed-world pull",
    }
    for name, transform in (("forward", forward), ("inverse", inverse)):
        if transform is not None:
            transform_nodes = build_transform_nodes(transform, f"/{name}")
            transform_nodes[f"/{name}"].attrs["convention"] = conventions[name]
            nodes.update(transform_nodes)
    if stages is not None:
        nodes.update({f"/stages/{index}": data for index, data in enumerate(stages)})
    # Input storage encodings (dtype, scale, chunks) describe the source files, not
    # these derived outputs; keeping them makes `voxeldata.save` silently cast, e.g.,
    # float displacement fields to an input's int16 dtype.
    return xr.DataTree.from_dict(
        {path: node.drop_encoding() for path, node in nodes.items()}
    )


@xr.register_datatree_accessor("vr")
class RegistrationAccessor:
    """Read transforms from a `register` result tree as `result.vr`.

    Parameters
    ----------
    tree : xarray.DataTree
        Registration result, fresh or loaded with `voxeldata.load_tree`.
    """

    def __init__(self, tree: xr.DataTree) -> None:
        self._tree = tree

    def _read(self, name: str) -> Transform:
        """Read one transform subtree.

        Parameters
        ----------
        name : str
            Subtree name, `forward` or `inverse`.

        Returns
        -------
        Transform
            Stored transform.

        Raises
        ------
        ValueError
            If the tree has no such transform.
        """
        if name not in self._tree.children:
            raise ValueError(
                f"The result has no {name} transform; register with "
                "return_transforms=True."
            )
        return read_transform(self._tree.children[name])

    @property
    def forward(self) -> Transform:
        """Fixed-world-to-moving-world pull.

        Resample moving images onto the fixed grid with
        `voxreg.resample(moving, fixed, result.vr.forward)`.

        Returns
        -------
        Transform
            An `Affine` for linear models, a `Composite` for SyN.
        """
        return self._read("forward")

    @property
    def inverse(self) -> Transform:
        """Moving-world-to-fixed-world pull.

        Resample fixed images onto the moving grid with
        `voxreg.resample(fixed, moving, result.vr.inverse)`.

        Returns
        -------
        Transform
            An `Affine` for linear models, a `Composite` for SyN.
        """
        return self._read("inverse")


@dataclass(frozen=True)
class RegistrationUpdate:
    """Live optimizer state passed to the `register` callback.

    The update is only valid during the callback call. Arrays in the scalar fields
    are owned copies; images are copied from the fitting device only when
    `get_images` is called.

    Attributes
    ----------
    frame_indices : (batch,) numpy.ndarray
        Recording-wide moving frame indices of the current batch.
    n_iterations : (batch,) numpy.ndarray
        Optimizer updates taken by each frame at the current pyramid level.
    objective : (batch,) numpy.ndarray
        Trial objective of each frame; lower is better, NaN where unusable.
    """

    frame_indices: npt.NDArray[np.int64]
    n_iterations: npt.NDArray[np.int64]
    objective: npt.NDArray[np.float64]
    _load_images: Callable[[], tuple[npt.NDArray, npt.NDArray, npt.NDArray]] = (
        dataclass_field(repr=False)
    )

    def get_images(self) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """Copy the current trial images to the CPU.

        Images lie on the current fitting pyramid grid, with fitting intensity
        conditioning. Planar recordings drop the singleton `k` axis, so spatial
        axes are `(J, I)` for a single slice and `(K, J, I)` otherwise. Linear
        stages show the trial endpoint; SyN shows both trial halfway-space
        images. Computed only when called, so callbacks that ignore images add no
        transfers.

        Returns
        -------
        fixed : (batch, [K,] J, I) numpy.ndarray
            Float32 fixed image for each frame, warped to halfway space by SyN.
        moving : (batch, [K,] J, I) numpy.ndarray
            Float32 trial moving image for each frame.
        valid : (batch, [K,] J, I) numpy.ndarray
            Boolean support mask shared by the two images.
        """
        return self._load_images()


type ResidentCallback = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ],
    None,
]
"""Fitting-device callback receiving clocks, objectives and a resident image loader."""


@dataclass(frozen=True)
class LinearFit:
    """Internal complete linear state without resampled original intensities."""

    matrices: npt.NDArray[np.float64]
    diagnostics: xr.Dataset
    center: npt.NDArray[np.float64]


def build_output_template(
    moving: xr.DataArray, fixed: xr.DataArray, same_grid: bool
) -> xr.DataArray:
    """Preserve moving metadata and time coordinates on the fixed spatial grid.

    Parameters
    ----------
    moving : xarray.DataArray
        Original recording, including its time metadata.
    fixed : xarray.DataArray
        Native fixed grid defining output spatial coordinates.
    same_grid : bool
        Whether both inputs have the same native grid and coordinate units.

    Returns
    -------
    xarray.DataArray
        Output template with moving intensity metadata and fixed spatial geometry.
    """
    if same_grid:
        return moving.drop_encoding()
    template = fixed.drop_vars("time", errors="ignore").expand_dims(time=moving.time)
    template = template.assign_coords(
        {
            name: coord
            for name, coord in moving.coords.items()
            if coord.dims == ("time",)
        }
    )
    template.attrs = moving.attrs.copy()
    template.name = moving.name
    # Outputs must not inherit storage encodings of the inputs they derive from.
    return template.drop_encoding()


def build_result(
    template: xr.DataArray,
    values: npt.NDArray,
    validity: npt.NDArray[np.bool_],
    forward: Transform | None,
    diagnostics: xr.Dataset,
    inverse: Transform | None,
    spatial_input: bool,
) -> xr.DataTree:
    """Package native outputs, removing synthetic time for spatial pairs.

    Parameters
    ----------
    template : xarray.DataArray
        VoxelData output template including time and native spatial coordinates.
    values : numpy.ndarray
        Original intensities resampled on the fixed grid.
    validity : numpy.ndarray
        Boolean support of each output sample.
    forward : Transform, optional
        Forward world pulls.
    diagnostics : xarray.Dataset
        Per-frame fitting and output diagnostics.
    inverse : Transform, optional
        Inverse world pulls.
    spatial_input : bool
        Whether the original moving input had no time dimension.

    Returns
    -------
    xarray.DataTree
        Labelled image, support, transform and diagnostic outputs.
    """
    if values.ndim == 3:
        values, validity = values[:, None], validity[:, None]
    registered, valid = template.copy(data=values), template.copy(data=validity)
    valid.attrs = {"description": "Valid moving-image sample centers"}
    if spatial_input:
        registered = registered.isel(time=0, drop=True)
        valid = valid.isel(time=0, drop=True)
        diagnostics = diagnostics.isel(time=0, drop=True)
        forward = None if forward is None else forward.isel(time=0)
        inverse = None if inverse is None else inverse.isel(time=0)
    return assemble_result_tree(registered, valid, forward, diagnostics, inverse)
