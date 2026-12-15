"""Read registration transforms as arrays for comparisons in tests."""

import xarray as xr

from voxreg import Affine, sample_displacement


def get_transform_array(
    result: xr.DataTree, name: str = "forward", moving: xr.DataArray | None = None
) -> xr.DataArray:
    """Return linear matrices or dense nonlinear displacements of a result.

    Parameters
    ----------
    result : xarray.DataTree
        Registration result with transforms.
    name : {"forward", "inverse"}, default: "forward"
        Transform to read.
    moving : xarray.DataArray, optional
        Moving input, whose grid carries dense nonlinear inverses. Forward
        transforms use the registered image grid.

    Returns
    -------
    xarray.DataArray
        Affine matrices, or displacements from `voxreg.sample_displacement`.

    Raises
    ------
    ValueError
        If a nonlinear inverse is requested without the moving input.
    """
    transform = getattr(result.vr, name)
    if isinstance(transform, Affine):
        return transform.matrix
    if name == "forward":
        reference = result["images"].to_dataset()["registered"]
    elif moving is None:
        raise ValueError("Dense nonlinear inverses need the moving grid.")
    else:
        reference = moving
    if "time" in reference.dims:
        reference = reference.isel(time=0, drop=True)
    return sample_displacement(transform, reference, device="cpu")


def list_transform_variables(result: xr.DataTree) -> list[str]:
    """List variable paths stored below the `forward` and `inverse` nodes.

    Parameters
    ----------
    result : xarray.DataTree
        Registration result with transforms.

    Returns
    -------
    list of str
        Relative paths such as `forward/matrix` or `forward/1/displacement`.
    """
    return [
        f"{node.relative_to(result)}/{name}"
        for root in ("forward", "inverse")
        for node in result[root].subtree
        for name in node.data_vars
    ]
