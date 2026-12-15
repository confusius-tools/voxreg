"""Transform types, composite evaluation and result-tree storage."""

import numpy as np
import pytest
import voxeldata as vd
import xarray as xr
from numpy.testing import assert_allclose
from oracles import to_sitk_image
from registration_options import RegistrationOptions
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from voxeldata import create_voxeldata

from voxreg import (
    Affine,
    BSpline,
    Composite,
    DisplacementField,
    position_to_world,
    register,
    resample,
    sample_displacement,
)


def make_field(rng, shape, affine, frames=None):
    """Random millimetre displacements on a VoxelData lattice."""
    grid = create_voxeldata(
        np.zeros(shape), dims=("k", "j", "i"), voxel_to_world=affine
    )
    sizes = (3, *shape) if frames is None else (frames, 3, *shape)
    values = rng.normal(scale=0.05, size=sizes)
    dims = ("world_component", "k", "j", "i")
    template = grid.expand_dims(world_component=["z", "y", "x"])
    if frames is not None:
        template = template.expand_dims(time=np.arange(frames))
        dims = ("time", *dims)
    field = template.transpose(*dims).copy(data=values)
    field.attrs = {"spatial_units": "mm"}
    return field


def reference_pull(points, matrix, field, field_affine):
    """Independent SciPy evaluation of matrix(p + u(p)) at world points."""
    voxel = np.linalg.inv(field_affine) @ np.vstack((points, np.ones(points.shape[1])))
    shape = np.array(field.shape[1:])
    inside = ((voxel[:3].T >= -0.5) & (voxel[:3].T < shape - 0.5)).all(axis=1)
    displacement = np.stack(
        [
            map_coordinates(component, voxel[:3], order=1, mode="nearest")
            for component in field
        ]
    )
    moved = points + np.where(inside, displacement, 0)
    return matrix[:3, :3] @ moved + matrix[:3, 3, None], inside


def test_composite_matches_independent_evaluation_off_grid():
    rng = np.random.default_rng(0)
    reference = create_voxeldata(
        np.zeros((6, 7, 8)),
        dims=("k", "j", "i"),
        voxel_to_world=np.diag([0.3, 0.2, 0.2, 1.0]),
    )
    # The field lattice is coarser, shifted and only partly covers the reference.
    field_affine = np.diag([0.5, 0.4, 0.3, 1.0])
    field_affine[:3, 3] = [0.4, -0.1, 0.5]
    field = make_field(rng, (4, 3, 5), field_affine)
    matrix = np.eye(4)
    matrix[:3, :3] += rng.normal(scale=0.02, size=(3, 3))
    matrix[:3, 3] = [0.1, -0.2, 0.05]
    transform = Affine(matrix) @ DisplacementField(field)

    actual = sample_displacement(transform, reference, device="cpu")

    affine = position_to_world(reference)
    voxels = np.indices(reference.shape).reshape(3, -1)
    points = affine[:3, :3] @ voxels + affine[:3, 3, None]
    pulled, inside = reference_pull(points, matrix, field.values, field_affine)
    expected = pulled - points
    assert actual.dims == ("world_component", "k", "j", "i")
    assert_allclose(actual.values.reshape(3, -1), expected, rtol=0, atol=1e-12)
    # Points outside the field see only the affine.
    assert inside.any() and not inside.all()


def test_bspline_matches_simpleitk_inside_and_outside_its_domain():
    import SimpleITK as sitk

    rng = np.random.default_rng(5)
    shape = (5, 6, 7)
    lattice = np.eye(4)
    lattice[:3, :3] = Rotation.from_euler(
        "zyx", [20, -10, 35], degrees=True
    ).as_matrix()
    lattice[:3, :3] *= [2.0, 1.5, 1.0]
    lattice[:3, 3] = [100.0, -50.0, 20.0]
    coefficients = make_field(rng, shape, lattice)
    coefficients = coefficients.copy(data=coefficients.values * 10)
    # Control indices from -0.61 to beyond n - 1, never integers: the valid
    # region's closed boundary is a discontinuity that roundoff decides.
    spacing, offset = 0.37, -0.61
    step = np.diag([spacing, spacing, spacing, 1.0])
    step[:3, 3] = offset
    reference = create_voxeldata(
        np.zeros((20, 23, 26)), dims=("k", "j", "i"), voxel_to_world=lattice @ step
    )
    actual = sample_displacement(BSpline(coefficients), reference, device="cpu")

    oracle = sitk.BSplineTransform(
        [to_sitk_image(coefficients.sel(world_component=c)) for c in "zyx"], 3
    )
    homogeneous = np.vstack(
        (np.indices(reference.shape).reshape(3, -1), np.ones((1, reference.size)))
    )
    points = (position_to_world(reference) @ homogeneous)[:3].T
    expected = np.array([oracle.TransformPoint(p) for p in points]) - points
    assert_allclose(actual.values.reshape(3, -1).T, expected, atol=1e-9)
    inside = np.abs(expected).sum(axis=1) > 0
    assert 0.01 < inside.mean() < 0.9

    lazy = sample_displacement(
        BSpline(coefficients.chunk()), reference, device="cpu"
    ).compute()
    xr.testing.assert_identical(lazy, actual)

    # A single-slice lattice ignores k: it equals k-constant coefficients.
    plane = coefficients.isel(k=[2])
    stacked = coefficients.isel(k=slice(4))
    stacked = stacked.copy(data=np.repeat(plane.values, 4, axis=1))
    planar = sample_displacement(BSpline(plane), reference, device="cpu")
    replicated = sample_displacement(BSpline(stacked), reference, device="cpu")
    planar_k = planar.values.reshape(3, reference.shape[0], -1)
    assert_allclose(planar_k, np.broadcast_to(planar_k[:, :1], planar_k.shape))
    # Inside the replicated lattice's k range, 4 equal slices sum to one slice.
    k_index = np.arange(reference.shape[0]) * spacing + offset
    rows = (k_index >= 1) & (k_index <= 2)
    assert rows.any()
    assert_allclose(
        planar_k[:, rows],
        replicated.values.reshape(3, reference.shape[0], -1)[:, rows],
        atol=1e-12,
    )


def test_composite_order_flattening_and_inverse():
    a, b = np.eye(4), np.eye(4)
    a[:3, 3] = [1, 0, 0]
    b[:3, :3] = np.diag([2.0, 1.0, 1.0])
    first, second = Affine(a), Affine(b)
    nested = Composite((first, Composite((second, first))))
    assert nested.transforms == (first, second, first)
    assert first @ second == Composite((first, second))
    reference = create_voxeldata(
        np.zeros((2, 3, 4)), dims=("k", "j", "i"), voxel_to_world=np.eye(4)
    )
    # ITK order: `first @ second` applies `second` first.
    points = np.indices(reference.shape).reshape(3, -1)
    actual = sample_displacement(first @ second, reference, device="cpu")
    expected = (a @ b)[:3, :3] @ points + (a @ b)[:3, 3, None] - points
    assert_allclose(actual.values.reshape(3, -1), expected, atol=1e-12)
    identity = sample_displacement(
        (first @ second).inverse() @ (first @ second), reference, device="cpu"
    )
    assert_allclose(identity.values, 0, atol=1e-12)
    field = make_field(np.random.default_rng(1), (2, 3, 4), np.eye(4))
    with pytest.raises(NotImplementedError, match="closed-form inverse"):
        Composite((first, DisplacementField(field))).inverse()


def test_invalid_transforms_are_rejected():
    with pytest.raises(ValueError, match=r"\(4, 4\)"):
        Affine(np.eye(3))
    with pytest.raises(ValueError, match="label per-frame"):
        Affine(np.stack([np.eye(4)] * 2))
    field = make_field(np.random.default_rng(2), (2, 3, 4), np.eye(4))
    with pytest.raises(ValueError, match="ordered z/y/x"):
        DisplacementField(field.isel(world_component=[2, 1, 0]))
    with pytest.raises(ValueError, match="spatial_units"):
        DisplacementField(field.assign_attrs(spatial_units=None).drop_attrs())
    with pytest.raises(ValueError, match="at least 4 control points"):
        BSpline(field)
    with pytest.raises(TypeError, match="transforms"):
        Composite((Affine(np.eye(4)), np.eye(4)))  # ty: ignore[invalid-argument-type] -- deliberate invalid-input coverage.
    with pytest.raises(ValueError, match="at least one"):
        Composite(())


def test_per_frame_lazy_composite_matches_eager_and_resample(monkeypatch):
    rng = np.random.default_rng(3)
    affine = np.diag([0.3, 0.2, 0.2, 1.0])
    reference = create_voxeldata(
        rng.random((5, 6, 7)), dims=("k", "j", "i"), voxel_to_world=affine
    )
    field = make_field(rng, (5, 6, 7), affine, frames=3)
    matrices = np.repeat(np.eye(4)[None], 3, axis=0)
    matrices[:, :3, 3] = rng.normal(scale=0.1, size=(3, 3))
    seeds = xr.DataArray(
        matrices,
        dims=("time", "world_out", "world_in"),
        coords={
            "time": field.time,
            "world_out": list("zyx1"),
            "world_in": list("zyx1"),
        },
    )
    eager = Composite((Affine(seeds), DisplacementField(field)))
    lazy = Composite((Affine(seeds), DisplacementField(field.chunk(time=2))))

    expected = sample_displacement(eager, reference, device="cpu")
    actual = sample_displacement(lazy, reference, device="cpu")
    assert actual.chunks is not None
    assert actual.dims == ("time", "world_component", "k", "j", "i")
    xr.testing.assert_allclose(actual.compute(), expected, rtol=0, atol=1e-12)

    recording = reference.expand_dims(time=field.time).copy()
    dense, dense_valid = resample(recording, reference, expected, device="cpu")
    from voxreg import resampling

    evaluate = resampling._evaluate_displacement
    frames = []

    def record(transform, *args):
        values = evaluate(transform, *args)
        frames.append(len(values))
        return values

    monkeypatch.setattr(resampling, "_evaluate_displacement", record)
    # Eager and lazy inputs evaluate only one frame batch at a time.
    for source, transform in ((recording, eager), (recording.chunk(time=2), lazy)):
        frames.clear()
        image, valid = resample(
            source, reference, transform, device="cpu", batch_size=2
        )
        xr.testing.assert_identical(image.compute(), dense)
        xr.testing.assert_identical(valid.compute(), dense_valid)
        assert frames and max(frames) <= 2


def test_result_accessor_round_trips_through_storage(nonlinear_pair_factory, tmp_path):
    fixed, moving, *_ = nonlinear_pair_factory(False)
    result = register(
        moving,
        fixed,
        transform="syn",
        max_iterations=2,
        return_transforms=True,
        device="cpu",
        progress=False,
    )
    forward = result.vr.forward
    assert isinstance(forward, Composite)
    assert [type(t) for t in forward.transforms] == [Affine, DisplacementField]
    assert [type(t) for t in result.vr.inverse.transforms] == [
        DisplacementField,
        Affine,
    ]
    vd.save(result, tmp_path / "result.zarr")
    with vd.load_tree(tmp_path / "result.zarr", chunks=None) as stored:
        assert stored["forward"].attrs["convention"] == (
            "fixed-world-to-moving-world pull"
        )
        for name in ("forward", "inverse"):
            grid = fixed if name == "forward" else moving
            xr.testing.assert_allclose(
                sample_displacement(getattr(stored.vr, name), grid, device="cpu"),
                sample_displacement(getattr(result.vr, name), grid, device="cpu"),
                rtol=0,
                atol=1e-12,
            )
    registered, _ = resample(moving, fixed, forward, device="cpu")
    assert_allclose(registered, result["images/registered"], rtol=0, atol=1e-5)

    without = register(
        moving, fixed, transform="rigid", max_iterations=1, progress=False
    )
    with pytest.raises(ValueError, match="return_transforms=True"):
        _ = without.vr.forward


def test_linear_result_seeds_another_registration(linear_pair_factory):
    fixed, moving, _ = linear_pair_factory(False, "rigid")
    options: RegistrationOptions = {
        "max_iterations": 2,
        "device": "cpu",
        "progress": False,
    }
    first = register(moving, fixed, return_transforms=True, **options)
    from_affine = register(moving, fixed, initial_transform=first.vr.forward, **options)
    from_matrix = register(
        moving, fixed, initial_transform=first.vr.forward.matrix, **options
    )
    xr.testing.assert_identical(
        from_affine["images/registered"], from_matrix["images/registered"]
    )
    # Composites of affines fold in ITK order: `a @ b` seeds with `A @ B`.
    shift = np.eye(4)
    shift[:3, 3] = [0.02, -0.01, 0.03]
    composite = Affine(shift) @ first.vr.forward
    from_composite = register(moving, fixed, initial_transform=composite, **options)
    from_product = register(
        moving,
        fixed,
        initial_transform=shift @ first.vr.forward.matrix.values,
        **options,
    )
    xr.testing.assert_identical(
        from_composite["images/registered"], from_product["images/registered"]
    )
    field = make_field(np.random.default_rng(4), fixed.shape, position_to_world(fixed))
    with pytest.raises(TypeError, match="nonlinear initial transforms"):
        register(
            moving,
            fixed,
            initial_transform=Affine(shift) @ DisplacementField(field),
            **options,
        )
