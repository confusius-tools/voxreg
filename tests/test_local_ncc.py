"""Local NCC for linear and B-spline models under spatially varying intensity."""

import numpy as np
import pytest
import xarray as xr
from oracles import max_pull_difference
from registration_options import RegistrationOptions
from result_transforms import get_transform_array

from voxreg import Stage, position_to_world, register


def _attenuate(data, strength):
    """Multiply by a depth gain, like ultrasound attenuation along `j`."""
    depth = np.arange(data.sizes["j"])[None, :, None] / (data.sizes["j"] - 1)
    return data.copy(data=data.values * np.exp(-strength * depth))


@pytest.mark.parametrize("planar", [True, False])
def test_local_ncc_rigid_tolerates_intensity_gain(linear_pair_factory, planar):
    fixed, moving, truth = linear_pair_factory(planar, "rigid")
    biased = _attenuate(moving, 1.0)
    errors = {}
    for metric in ("ncc", "local_ncc"):
        result = register(
            biased,
            fixed,
            transform="rigid",
            metric=metric,
            max_iterations=300,
            return_transforms=True,
            device="cpu",
        )
        errors[metric] = max_pull_difference(result.vr.forward.matrix, truth, fixed)
    # A global correlation must trade alignment for the intensity gradient.
    assert errors["ncc"] > 0.5
    assert errors["local_ncc"] < 0.35
    attrs = result["diagnostics"].to_dataset().attrs
    assert attrs["metric"] == "negative squared local NCC"
    assert attrs["cc_radius"] == 2


@pytest.mark.parametrize("planar", [True, False])
def test_local_ncc_bspline_does_not_warp_to_fit_a_gain(nonlinear_pair_factory, planar):
    fixed, moving, truth, _ = nonlinear_pair_factory(planar)
    biased = _attenuate(moving, 1.0)
    ell = np.linalg.norm(
        position_to_world(fixed)[:3, 1 if planar else 0 : 3], axis=0
    ).min()
    errors = {}
    for metric in ("ncc", "local_ncc"):
        result = register(
            biased,
            fixed,
            transform="bspline",
            metric=metric,
            bspline_mesh_size=4,
            max_iterations=200,
            return_transforms=True,
            device="cpu",
        )
        field = get_transform_array(result).transpose(..., "world_component").values
        errors[metric] = np.sqrt(np.mean(np.sum((field - truth) ** 2, axis=-1))) / ell
    assert errors["ncc"] > 1.0
    assert errors["local_ncc"] < 0.5
    attrs = result["diagnostics"].to_dataset().attrs
    assert attrs["metric"] == "negative squared local NCC"
    assert attrs["cc_radius"] == 2


def test_shared_radius_applies_only_to_local_ncc_stages(linear_pair_factory):
    fixed, moving, _ = linear_pair_factory(True, "rigid")
    options: RegistrationOptions = {
        "transform": ("translation", Stage("rigid", metric="local_ncc")),
        "cc_radius": 3,
        "max_iterations": 5,
        "progress": False,
        "device": "cpu",
    }
    eager = register(moving, fixed, **options)
    stages = [node.to_dataset().attrs for node in eager["stages"].children.values()]
    assert "cc_radius" not in stages[0]
    assert stages[1]["cc_radius"] == 3
    assert stages[1]["metric"] == "negative squared local NCC"
    lazy = register(moving.expand_dims(time=[0.0]).chunk(time=1), fixed, **options)
    assert lazy["diagnostics"].to_dataset().attrs["cc_radius"] == 3
    xr.testing.assert_allclose(
        lazy["images/registered"].to_dataset().isel(time=0, drop=True).compute(),
        eager["images/registered"].to_dataset(),
    )
