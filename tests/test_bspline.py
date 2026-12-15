"""B-spline registration: recovery, exported transforms, pipelines and validation."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose
from registration_options import RegistrationOptions
from result_transforms import get_transform_array

from voxreg import (
    Affine,
    BSpline,
    Composite,
    Stage,
    position_to_world,
    register,
    resample,
)


def _ell(data):
    return np.linalg.norm(
        position_to_world(data)[:3, 1 if data.sizes["k"] == 1 else 0 : 3], axis=0
    ).min()


def _rms(actual, expected, ell):
    return np.sqrt(np.mean(np.sum((actual - expected) ** 2, axis=-1))) / ell


@pytest.mark.parametrize("planar", [True, False])
def test_bspline_recovers_known_deformation(nonlinear_pair_factory, planar):
    fixed, moving, truth, inverse = nonlinear_pair_factory(planar)
    source = moving.copy(deep=True)
    result = register(
        moving,
        fixed,
        transform="bspline",
        bspline_mesh_size=4,
        max_iterations=200,
        return_transforms=True,
        device="cpu",
    )
    ell = _ell(fixed)
    # The best affine cannot meet the gate, so passing it needs the B-spline.
    points = np.indices(fixed.shape).reshape(3, -1).T
    design = np.column_stack((points, np.ones(len(points))))
    best_linear = design @ np.linalg.lstsq(design, truth.reshape(-1, 3), rcond=None)[0]
    assert _rms(best_linear, truth.reshape(-1, 3), ell) > 0.25
    forward = get_transform_array(result).transpose(..., "world_component")
    backward = get_transform_array(result, "inverse", moving).transpose(
        ..., "world_component"
    )
    assert _rms(forward.values, truth, ell) < 0.25
    assert _rms(backward.values, inverse, ell) < 0.25
    diagnostics = result["diagnostics"].to_dataset()
    assert diagnostics.min_jacobian > 0
    assert diagnostics.ncc_squared > 0.98
    assert diagnostics.attrs["transform"] == "bspline"
    xr.testing.assert_identical(moving, source)

    transform = result.vr.forward
    assert isinstance(transform, Composite)
    seed, spline = transform.transforms
    assert isinstance(seed, Affine) and isinstance(spline, BSpline)
    assert_allclose(seed.matrix.values, np.eye(4))
    # A 4-cell mesh has 7 control points per axis; planes keep one slice.
    assert spline.coefficients.shape == (3, 1 if planar else 7, 7, 7)


def test_exported_bspline_reproduces_the_fitted_resampling(nonlinear_pair_factory):
    # A sheared, rotated fixed grid checks the exported lattice geometry and the
    # component basis against the fields used during fitting.
    fixed, moving, _, _ = nonlinear_pair_factory(False)
    result = register(
        moving,
        fixed,
        transform="bspline",
        bspline_mesh_size=(3, 4, 5),
        max_iterations=30,
        return_transforms=True,
        device="cpu",
    )
    spline = result.vr.forward.transforms[1]
    assert spline.coefficients.shape == (3, 6, 7, 8)
    assert np.abs(spline.coefficients.values).max() > 0.1 * _ell(fixed)
    image, valid = resample(moving, fixed, result.vr.forward, device="cpu")
    registered = result["images"].to_dataset()
    np.testing.assert_array_equal(valid.values, registered["valid"].values)
    assert_allclose(
        image.values[valid.values],
        registered["registered"].values[valid.values],
        rtol=0,
        atol=1e-5 * np.ptp(moving.values),
    )


def test_bspline_pyramid_mi_and_affine_pipeline(nonlinear_pair_factory):
    fixed, moving, _, _ = nonlinear_pair_factory(True)
    shift = fixed.copy(data=np.roll(moving.values, 1, axis=-1))
    result = register(
        shift,
        fixed,
        transform=["translation", Stage("bspline", bspline_mesh_size=4, metric="mi")],
        shrink_factors=(2, 1),
        smoothing_sigmas=(0.1, 0.0),
        max_iterations=(60, 60),
        return_transforms=True,
        device="cpu",
    )
    diagnostics = result["diagnostics"].to_dataset()
    assert diagnostics.attrs["stages"] == ["translation", "bspline"]
    assert diagnostics.attrs["metric"] == "negative Mattes mutual information"
    assert diagnostics.attrs["mesh_size"] == [4, 4, 4]
    assert diagnostics.sizes["level"] == 2
    assert diagnostics.ncc_squared > 0.97
    seed, spline = result.vr.forward.transforms
    # The translation stage seeds the B-spline, which keeps it fixed.
    assert abs(seed.matrix.values[2, 3]) > 0.5 * _ell(fixed)
    assert isinstance(spline, BSpline)


def test_lazy_bspline_matches_eager(nonlinear_pair_factory):
    fixed, moving, _, _ = nonlinear_pair_factory(True)
    recording = xr.concat(
        [moving, fixed.copy(data=np.roll(moving.values, 1, axis=-2))], "time"
    ).assign_coords(time=[0.0, 1.0])
    options: RegistrationOptions = {
        "transform": "bspline",
        "bspline_mesh_size": 4,
        "max_iterations": 20,
        "return_transforms": True,
        "device": "cpu",
        "progress": False,
    }
    eager = register(recording, fixed, **options)
    lazy = register(recording.chunk(time=1), fixed, **options)
    xr.testing.assert_allclose(
        lazy["images/registered"].to_dataset().compute(),
        eager["images/registered"].to_dataset(),
    )
    lazy_spline = lazy.vr.forward.transforms[1].coefficients
    eager_spline = eager.vr.forward.transforms[1].coefficients
    xr.testing.assert_allclose(lazy_spline.compute(), eager_spline)
    for name in ("objective", "min_jacobian", "inverse_error"):
        # Lazy tasks fit one frame each; float32 batch reductions may differ by an ulp.
        assert_allclose(
            lazy["diagnostics"].to_dataset()[name].values,
            eager["diagnostics"].to_dataset()[name].values,
            rtol=1e-5,
        )
    assert (
        lazy["diagnostics"].to_dataset().attrs["mesh_size"]
        == eager["diagnostics"].to_dataset().attrs["mesh_size"]
    )


def test_bspline_options_are_validated(nonlinear_pair_factory):
    fixed, moving, _, _ = nonlinear_pair_factory(True)
    for mesh in (0, (4, 4), (4, 4, 2.5), True):
        with pytest.raises(ValueError, match="bspline_mesh_size"):
            register(moving, fixed, transform="bspline", bspline_mesh_size=mesh)  # ty: ignore[invalid-argument-type] -- deliberate invalid-input coverage.
    with pytest.raises(ValueError, match='requires transform="bspline"'):
        register(moving, fixed, transform="rigid", bspline_mesh_size=4)
    with pytest.raises(ValueError, match="local_ncc requires transform=syn"):
        register(moving, fixed, transform="bspline", metric="local_ncc")
    with pytest.raises(ValueError, match="must be last"):
        register(moving, fixed, transform=["syn", "bspline"])
    with pytest.raises(ValueError, match="bspline_ options"):
        register(moving, fixed, transform=[Stage("affine", bspline_mesh_size=4)])


def test_bspline_keeps_fits_that_move_the_border(nonlinear_pair_factory):
    # Without a seed, the B-spline absorbs a translation all the way to the image
    # border, where its inverse has no preimage; the forward fit must survive.
    fixed, moving, _, _ = nonlinear_pair_factory(True)
    shifted = moving.copy(data=np.roll(moving.values, 2, axis=-1))
    result = register(
        shifted,
        fixed,
        transform="bspline",
        bspline_mesh_size=4,
        max_iterations=150,
        return_transforms=True,
        device="cpu",
    )
    diagnostics = result["diagnostics"].to_dataset()
    assert diagnostics.status.item() != "invalid_transform"
    assert diagnostics.min_jacobian > 0
    field = get_transform_array(result).transpose("world_component", ...).values
    border = np.concatenate([field[..., 0].ravel(), field[..., -1].ravel()])
    assert np.abs(border).max() > 0.5 * _ell(fixed)
    baseline = register(shifted, fixed, transform="translation", device="cpu")
    # Linear objectives are negative squared global NCC.
    assert diagnostics.ncc_squared > -baseline["diagnostics"].to_dataset().objective
