"""Transform export is opt-in; disabling it must skip allocation, not fitting."""

import numpy as np
import pytest
import xarray as xr
from registration_options import RegistrationOptions
from result_transforms import get_transform_array

from voxreg import Affine, Composite, deformable, linear, register, syn


@pytest.mark.parametrize("model", ["translation", "rigid", "affine", "syn"])
@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("recording", [True, False])
def test_optional_transforms(
    linear_pair_factory, monkeypatch, device, model, planar, recording
):
    fixed, moving, _ = linear_pair_factory(planar, model="rigid")
    if recording:
        moving = xr.concat(
            [moving, moving.copy(data=np.roll(moving.values, 1, axis=-1)), moving],
            dim=xr.IndexVariable("time", [2.0, 2.1, 2.2]),
        )
    options: RegistrationOptions = {
        "transform": model,
        "device": device,
        "max_iterations": 2,
        "batch_size": 2,
        "progress": False,
    }
    target = None if recording else fixed
    exported = register(moving, target, return_transforms=True, **options)
    expected_type = Composite if model == "syn" else Affine
    assert isinstance(exported.vr.forward, expected_type)
    assert isinstance(exported.vr.inverse, expected_type)
    if model != "syn":
        np.testing.assert_allclose(
            get_transform_array(exported, "inverse").values
            @ get_transform_array(exported).values,
            np.broadcast_to(np.eye(4), get_transform_array(exported).shape),
            atol=1e-12,
        )
    assert exported["inverse"].attrs["convention"] == (
        "moving-world-to-fixed-world pull"
    )

    def unexpected(*args, **kwargs):
        raise AssertionError(
            "Transform export must not run when transforms are disabled"
        )

    for name in ("label_displacement", "label_matrices"):
        monkeypatch.setattr(deformable, name, unexpected)
    monkeypatch.setattr(syn, "label_displacement", unexpected)
    if model != "syn":
        monkeypatch.setattr(linear, "build_world_matrices", unexpected)
    omitted = register(moving, target, **options)
    assert "forward" not in omitted and "inverse" not in omitted
    xr.testing.assert_identical(
        omitted["images"].to_dataset()["registered"],
        exported["images"].to_dataset()["registered"],
    )
    xr.testing.assert_identical(
        omitted["images"].to_dataset()["valid"],
        exported["images"].to_dataset()["valid"],
    )
    # Timing alone changes when export is disabled.
    xr.testing.assert_equal(
        omitted["diagnostics"].to_dataset(), exported["diagnostics"].to_dataset()
    )
    if recording:
        np.testing.assert_array_equal(
            omitted["images"].to_dataset()["registered"][0], moving[0]
        )


@pytest.mark.parametrize("value", [None, 0, 1, "yes", np.bool_(True)])
def test_return_transforms_requires_bool(recording_factory, value):
    moving, _, _ = recording_factory()
    with pytest.raises(TypeError, match="return_transforms"):
        register(moving, return_transforms=value)
