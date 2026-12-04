"""Offline pulls reuse physical sampling, original intensities and GPU execution."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import xarray as xr
from scipy.ndimage import map_coordinates
from voxeldata import create_voxeldata

from voxreg import position_to_world, register, resample


@pytest.mark.parametrize("model", ["translation", "rigid", "affine", "syn"])
@pytest.mark.parametrize("planar", [True, False])
def test_exported_forward_matches_registration(
    linear_pair_factory, device, model, planar
):
    fixed, moving, _ = linear_pair_factory(planar, model="rigid")
    fitted = register(
        moving,
        fixed,
        transform=model,
        return_transforms=True,
        max_iterations=2,
        device=device,
        progress=False,
    )
    assert "forward" in fitted
    assert "inverse" in fitted
    actual, valid = resample(
        moving, fixed, fitted["forward"].to_dataset()["transform"], device=device
    )
    np.testing.assert_allclose(
        actual, fitted["images"].to_dataset()["registered"], rtol=2e-6, atol=2e-6
    )
    xr.testing.assert_identical(
        valid.rename("valid"), fitted["images"].to_dataset()["valid"]
    )
    assert actual.dtype == moving.dtype
    assert actual.xindexes["z"].equals(fixed.xindexes["z"])


@pytest.mark.parametrize("model", ["translation", "rigid", "affine", "syn"])
@pytest.mark.parametrize("planar", [True, False])
def test_nearest_ties_on_half_voxel_offset_grid(device, model, planar):
    """Registration and replay select even labels at every downsampling tie."""
    rng = np.random.default_rng(3)
    shape = (1 if planar else 6, 6, 24)
    labels = rng.integers(0, 50, shape).astype(np.int32)
    moving_affine = np.diag([1.0, 1.0, 0.3, 1.0])
    moving_affine[2, 3] = 0.1
    fixed_affine = np.diag([1.0, 1.0, 0.6, 1.0])
    fixed_affine[2, 3] = 0.25
    moving = create_voxeldata(
        labels, dims=("k", "j", "i"), voxel_to_world=moving_affine
    )
    fixed = create_voxeldata(
        rng.random((shape[0], shape[1], shape[2] // 2 - 1)),
        dims=("k", "j", "i"),
        voxel_to_world=fixed_affine,
    )
    fitted = register(
        moving,
        fixed,
        transform=model,
        max_iterations=1,
        learning_rate=1e-300,
        resample_interpolation="nearest",
        return_transforms=True,
        device=device,
        progress=False,
    )
    # Fixed sample i lies exactly halfway between moving samples 2i and 2i + 1.
    expected = labels[..., 0 : 2 * fixed.sizes["i"] : 2]
    registered = fitted["images"].to_dataset()["registered"]
    np.testing.assert_array_equal(registered, expected)
    replayed, _ = resample(
        moving,
        fixed,
        fitted["forward"].to_dataset()["transform"],
        interpolation="nearest",
        device=device,
    )
    np.testing.assert_array_equal(replayed, expected)


@pytest.mark.parametrize("model", ["translation", "rigid", "affine", "syn"])
@pytest.mark.parametrize("planar", [True, False])
def test_exported_inverse_replays_known_pull(
    linear_pair_factory, device, model, planar
):
    fixed, moving, truth = linear_pair_factory(
        planar, "affine" if model == "syn" else model
    )
    fitted = register(
        moving,
        fixed,
        initial_transform=truth,
        transform=model,
        max_iterations=1,
        learning_rate=1e-20,
        return_transforms=True,
        device=device,
        progress=False,
    )
    reverse, reverse_valid = resample(
        fixed, moving, fitted["inverse"].to_dataset()["transform"], device=device
    )
    mapping = (
        np.linalg.inv(position_to_world(fixed))
        @ np.linalg.inv(truth)
        @ position_to_world(moving)
    )
    query = (
        mapping[:3, :3] @ np.indices(moving.shape).reshape(3, -1) + mapping[:3, 3, None]
    )
    size = np.asarray(fixed.shape)[:, None]
    support = np.where(
        size == 1,
        (query >= -0.5) & (query < 0.5),
        (query >= -1e-5) & (query <= size - 1 + 1e-5),
    ).all(axis=0)
    assert support.any() and not support.all()
    expected = map_coordinates(fixed.values, query, order=1, mode="nearest")
    expected[~support] = fixed.values.min()
    np.testing.assert_array_equal(reverse_valid, support.reshape(moving.shape))
    np.testing.assert_allclose(
        reverse, expected.reshape(moving.shape), rtol=0, atol=2e-10
    )


@pytest.mark.parametrize("depth,model", [(1, "translation"), (4, "syn")])
@pytest.mark.parametrize("interpolation", ["linear", "nearest", "bspline"])
def test_replay_at_sample_center_boundaries(device, depth, model, interpolation):
    """Retain a column within tolerance and fill a row just outside it."""
    shape = (depth, 8, 8)
    moving = create_voxeldata(
        np.arange(np.prod(shape), dtype=np.float64).reshape(shape),
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    seed = np.eye(4)
    seed[:3, 3] = [0, -2e-5, 1e-6]
    fitted = register(
        moving,
        moving,
        transform=model,
        initial_transform=seed,
        resample_interpolation=interpolation,
        return_transforms=True,
        max_iterations=1,
        learning_rate=1e-20,
        device=device,
    )
    replay, valid = resample(
        moving,
        moving,
        fitted["forward/transform"],
        interpolation=interpolation,
        device=device,
    )
    expected = np.ones(shape, dtype=bool)
    expected[:, 0, :] = False
    np.testing.assert_array_equal(fitted["images/valid"], expected)
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_array_equal(replay.values[~expected], moving.values.min())
    np.testing.assert_allclose(replay, fitted["images/registered"], atol=1e-10, rtol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint16])
@pytest.mark.parametrize("interpolation", ["linear", "nearest"])
def test_physical_pull_matches_scipy(device, dtype, interpolation):
    rng = np.random.default_rng(12)
    matrix = np.array(
        [[0.3, 0.04, 0, 1], [0, 0.2, 0.03, -2], [0.02, 0, 0.1, 3], [0, 0, 0, 1]]
    )
    moving = create_voxeldata(
        (rng.random((7, 9, 11)) * 100).astype(dtype),
        dims=("k", "j", "i"),
        voxel_to_world=matrix,
        k=np.arange(7) * 2 + 4,
        j=np.arange(9)[::-1] + 5,
        i=np.arange(11) * 3 + 2,
    )
    reference = moving.isel(k=slice(1, 6), j=slice(0, 7, 2), i=slice(1, 10, 2))
    pull = np.eye(4)
    pull[:3, :3] = [[1, 0.02, 0], [0, 1, -0.01], [0.01, 0, 1]]
    pull[:3, 3] = [0.11, -0.03, 0.17]
    indices = np.indices(reference.shape).reshape(3, -1)
    mapping = (
        np.linalg.inv(position_to_world(moving)) @ pull @ position_to_world(reference)
    )
    query = mapping[:3, :3] @ indices + mapping[:3, 3, None]
    expected_valid = (
        (query >= 0) & (query <= np.array(moving.shape)[:, None] - 1)
    ).all(axis=0)
    expected = map_coordinates(
        moving.values.astype(np.float64),
        query,
        order=1 if interpolation == "linear" else 0,
        mode="nearest",
    )
    expected[~expected_valid] = moving.values.min()
    if np.issubdtype(dtype, np.integer):
        expected = np.rint(expected)
    actual, valid = resample(
        moving, reference, pull, interpolation=interpolation, device=device
    )
    np.testing.assert_array_equal(valid.values.flatten(), expected_valid)
    np.testing.assert_allclose(
        actual.values.flatten(), expected.astype(dtype), rtol=2e-6, atol=2e-5
    )
    assert actual.dtype == dtype


def test_recordings_broadcast_and_batch(linear_pair_factory, device):
    fixed, moving, _ = linear_pair_factory(True, model="rigid")
    series = xr.concat(
        [moving, moving * 2, moving * 3], dim=xr.IndexVariable("time", [2.0, 3.0, 4.0])
    )
    matrices = xr.DataArray(
        np.repeat(np.eye(4)[None], 3, axis=0),
        dims=("time", "world_out", "world_in"),
        coords={
            "time": series.time,
            "world_out": ["z", "y", "x", "1"],
            "world_in": ["z", "y", "x", "1"],
        },
    )
    once, mask = resample(series, fixed, matrices, batch_size=1, device=device)
    batched, batched_mask = resample(
        series, fixed, np.eye(4), batch_size=3, device=device
    )
    xr.testing.assert_identical(once, batched)
    xr.testing.assert_identical(mask, batched_mask)
    repeated, _ = resample(moving, fixed, matrices, device=device)
    xr.testing.assert_equal(repeated.time, series.time)
    for frame in repeated:
        np.testing.assert_array_equal(frame, repeated[0])
    with pytest.raises(ValueError, match="time labels"):
        resample(series, fixed, matrices.isel(time=slice(None, None, -1)))


def test_dense_field_broadcast_and_validation(linear_pair_factory, device):
    fixed, moving, _ = linear_pair_factory(True, model="rigid")
    series = xr.concat([moving, moving * 2], dim=xr.IndexVariable("time", [3.0, 4.0]))
    fitted = register(
        series,
        fixed,
        transform="syn",
        return_transforms=True,
        max_iterations=1,
        device=device,
        progress=False,
    )
    assert "forward" in fitted
    assert "inverse" in fitted
    actual, valid = resample(
        series,
        fixed,
        fitted["forward"].to_dataset()["transform"],
        batch_size=1,
        device=device,
    )
    np.testing.assert_allclose(
        actual, fitted["images"].to_dataset()["registered"], rtol=2e-6, atol=2e-6
    )
    xr.testing.assert_identical(
        valid.rename("valid"), fitted["images"].to_dataset()["valid"]
    )
    spatial_field = fitted["forward"].to_dataset()["transform"].isel(time=0, drop=True)
    a, _ = resample(series, fixed, spatial_field, device=device)
    b, _ = resample(
        series,
        fixed,
        xr.concat([spatial_field, spatial_field], dim=series.time),
        device=device,
    )
    xr.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-14)
    reverse, _ = resample(
        fixed, moving, fitted["inverse"].to_dataset()["transform"], device=device
    )
    np.testing.assert_array_equal(reverse.time, series.time)
    with pytest.raises(ValueError, match="reference grid"):
        resample(moving, fixed.isel(i=slice(1, None)), spatial_field)
    bad = spatial_field.assign_attrs(spatial_units="voxels")
    with pytest.raises(ValueError, match="mm"):
        resample(moving, fixed, bad)
    with pytest.raises(ValueError, match="ordered z/y/x"):
        resample(moving, fixed, spatial_field.isel(world_component=[2, 1, 0]))


@pytest.mark.parametrize("shared", [False, True])
def test_reversed_syn_field_matches_flipped_output(linear_pair_factory, device, shared):
    fixed, moving, _ = linear_pair_factory(True, model="rigid")
    series = xr.concat([moving, moving * 2], dim=xr.IndexVariable("time", [3, 4]))
    fitted = register(
        series,
        fixed,
        transform="syn",
        return_transforms=True,
        max_iterations=1,
        device=device,
        progress=False,
    )
    field = fitted["forward"].to_dataset()["transform"]
    if shared:
        field = field.isel(time=0, drop=True)
    expected, valid = resample(series, fixed, field, batch_size=1, device=device)
    flip = slice(None, None, -1)
    actual, supported = resample(
        series, fixed.isel(i=flip), field.isel(i=flip), batch_size=1, device=device
    )
    xr.testing.assert_allclose(actual, expected.isel(i=flip), rtol=2e-6, atol=2e-6)
    xr.testing.assert_identical(supported, valid.isel(i=flip))


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("interpolation", ["linear", "nearest"])
def test_dense_translation_matches_matrix(device, planar, interpolation):
    shape = (1 if planar else 5, 7, 9)
    moving = create_voxeldata(
        np.random.default_rng(3).uniform(1, 10, shape).astype(np.float32),
        dims=("k", "j", "i"),
        voxel_to_world=np.diag([0.2, 0.1, 0.1, 1]),
    )
    offset = [0.0 if planar else 0.04, 0.03, -0.02]
    field = xr.concat(
        [moving.copy(data=np.full(shape, x)) for x in offset],
        dim=xr.IndexVariable("world_component", ["z", "y", "x"]),
    ).transpose("k", "j", "i", "world_component")
    field.attrs = {"representation": "displacement", "spatial_units": "mm"}
    matrix = np.eye(4)
    matrix[:3, 3] = offset
    dense, dense_valid = resample(
        moving, moving, field, device=device, interpolation=interpolation
    )
    linear, linear_valid = resample(
        moving, moving, matrix, device=device, interpolation=interpolation
    )
    xr.testing.assert_allclose(dense, linear, rtol=2e-6, atol=2e-6)
    xr.testing.assert_identical(dense_valid, linear_valid)


@pytest.mark.parametrize("width", [7, 10, 18])
@pytest.mark.parametrize("dense", [False, True])
def test_nearest_labels_at_and_beside_half_voxels(width, dense, device):
    """Select the even voxel at each tie and the closer voxel just beside it."""
    labels = create_voxeldata(
        np.arange(2 * 3 * width, dtype=np.uint16).reshape(2, 3, width),
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    reference = labels.isel(i=slice(0, 1))
    left = np.arange(width - 1)
    ties = left + 0.5
    # One float from a tie is still a tie; 1e-6 voxels is decisively beside it.
    positions = np.concatenate(
        (ties - 1e-6, np.nextafter(ties, -np.inf), ties, np.nextafter(ties, np.inf))
    )
    positions = np.concatenate((positions, ties + 1e-6))
    even = left + left % 2
    expected = np.concatenate((left, even, even, even, left + 1))
    transforms = np.repeat(np.eye(4)[None], len(positions), axis=0)
    transforms[:, 2, 3] = positions
    if dense:
        grid = reference.expand_dims(
            time=np.arange(len(positions)), world_component=["z", "y", "x"]
        )
        shifts = transforms[:, :3, 3, None, None, None]
        transforms = grid.copy(data=np.broadcast_to(shifts, grid.shape)).assign_attrs(
            representation="displacement", spatial_units="mm"
        )

    actual, valid = resample(
        labels, reference, transforms, interpolation="nearest", device=device
    )
    np.testing.assert_array_equal(
        actual.values[..., 0], labels.values[..., expected].transpose(2, 0, 1)
    )
    assert valid.values.all()


def test_singleton_support_and_labels(device):
    moving = create_voxeldata(
        np.arange(20, dtype=np.uint16).reshape(1, 4, 5),
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    for image in (moving, moving > 10):
        actual, valid = resample(
            image, moving, np.eye(4), interpolation="nearest", device=device
        )
        xr.testing.assert_identical(actual, image)
        assert valid.values.all()
    for depth, supported in [(-0.5, True), (0.49, True), (0.5, False)]:
        pull = np.eye(4)
        pull[0, 3] = depth
        _, valid = resample(
            moving, moving, pull, interpolation="nearest", device=device
        )
        assert valid.values.all() == supported
    reference = create_voxeldata(
        np.zeros((3, 4, 5)), dims=("k", "j", "i"), voxel_to_world=np.eye(4)
    )
    actual, valid = resample(
        moving.astype(np.float32), reference, np.eye(4), device=device
    )
    np.testing.assert_array_equal(actual[0], moving[0])
    assert valid[0].values.all() and not valid[1:].values.any()


@pytest.mark.parametrize("moving_slice", [False, True])
@pytest.mark.parametrize("interpolation", ["linear", "nearest"])
def test_mixed_support_matches_registration_and_scipy(
    device, moving_slice, interpolation
):
    """Exported mixed pulls retain finite voxel support on every source axis."""
    from oracles import voxel

    shape = (1, 4, 5) if moving_slice else (4, 4, 5)
    moving = voxel(np.arange(np.prod(shape), dtype=float).reshape(shape), np.eye(4))
    affine = np.eye(4)
    affine[:3, 3] = -0.5
    affine[0, 0] = 0.25
    reference = voxel(np.arange(180, dtype=float).reshape(6, 5, 6), affine)
    if not moving_slice:
        reference = reference.isel(k=slice(0, 1))
    fitted = register(
        moving,
        reference,
        transform="translation",
        return_transforms=True,
        resample_interpolation=interpolation,
        learning_rate=1e-20,
        max_iterations=1,
        progress=False,
        device=device,
    )
    assert "forward" in fitted
    actual, valid = resample(
        moving,
        reference,
        fitted["forward"].to_dataset()["transform"],
        interpolation=interpolation,
        device=device,
    )
    query = (
        affine[:3, :3] @ np.indices(reference.shape).reshape(3, -1)
        + affine[:3, 3, None]
    )
    expected_valid = ((query >= -0.5) & (query < np.array(shape)[:, None] - 0.5)).all(
        axis=0
    )
    expected = map_coordinates(
        moving.values,
        query if interpolation == "linear" else np.rint(query),
        order=1 if interpolation == "linear" else 0,
        mode="nearest",
        prefilter=False,
    )
    expected[~expected_valid] = moving.values.min()
    np.testing.assert_array_equal(valid.values.ravel(), expected_valid)
    np.testing.assert_allclose(actual.values.ravel(), expected, atol=1e-12)
    xr.testing.assert_identical(
        valid.rename("valid"), fitted["images"].to_dataset()["valid"]
    )
    xr.testing.assert_allclose(actual, fitted["images"].to_dataset()["registered"])


@pytest.mark.parametrize(
    "bad, message",
    [
        (np.zeros((4, 4)), "homogeneous"),
        (np.diag([0, 1, 1, 1]), "nonsingular"),
        (np.eye(3), "shaped"),
        (np.full((4, 4), np.nan), "finite"),
        (np.empty((0, 4, 4)), "nonempty"),
    ],
)
def test_invalid_matrices(linear_pair_factory, bad, message):
    fixed, moving, _ = linear_pair_factory(True)
    with pytest.raises(ValueError, match=message):
        resample(moving, fixed, bad)


@pytest.mark.parametrize(
    "options",
    [
        {"batch_size": 0},
        {"batch_size": True},
        {"device": "bad"},
        {"interpolation": "cubic"},
    ],
)
def test_invalid_options(linear_pair_factory, options):
    fixed, moving, _ = linear_pair_factory(True)
    with pytest.raises(ValueError):
        resample(moving, fixed, np.eye(4), **options)


def test_invalid_inputs(linear_pair_factory):
    fixed, moving, _ = linear_pair_factory(True)
    with pytest.raises(ValueError, match="nearest"):
        resample(moving > 0, fixed, np.eye(4))
    with pytest.raises(ValueError, match="finite"):
        resample(moving.copy(data=np.full(moving.shape, np.nan)), fixed, np.eye(4))
    with pytest.raises(ValueError, match="2\\*\\*53"):
        resample(
            moving.copy(data=np.full(moving.shape, 2**54, dtype=np.int64)),
            fixed,
            np.eye(4),
        )


@pytest.mark.parametrize("bad_labels", ["missing", "scalar", "duplicate"])
@pytest.mark.parametrize("on_transform", [False, True])
def test_rejects_invalid_time_coordinates(
    linear_pair_factory, bad_labels, on_transform
):
    """Reject malformed labels before broadcasting or allocating sampling grids."""
    fixed, moving, _ = linear_pair_factory(True)
    labeled = (
        xr.DataArray(
            np.repeat(np.eye(4)[None], 2, axis=0),
            dims=("time", "world_out", "world_in"),
            coords={
                "time": [0, 1],
                "world_out": ["z", "y", "x", "1"],
                "world_in": ["z", "y", "x", "1"],
            },
        )
        if on_transform
        else xr.concat([moving, moving], dim=xr.IndexVariable("time", [0, 1]))
    )
    if bad_labels == "missing":
        labeled = labeled.drop_vars("time")
    elif bad_labels == "scalar":
        labeled = labeled.drop_indexes("time").assign_coords(time=0)
    else:
        labeled = labeled.assign_coords(time=[0, 0])
    with pytest.raises(ValueError, match="time"):
        resample(
            moving if on_transform else labeled,
            fixed,
            labeled if on_transform else np.eye(4),
        )


@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("depth", [1, 3])
def test_linear_identity_preserves_voxel_values(field, depth, device):
    """An identity pull on an oblique grid must reproduce every source voxel."""
    shape = (depth, 5, 250)
    affine = np.eye(4)
    affine[:3, :3] = [[1.1, 0.2, 0], [0, 0.7, -0.1], [0.05, 0, 1.3]]
    moving = create_voxeldata(
        np.random.default_rng(123).choice([0, 2**52], shape).astype(np.int64),
        dims=("k", "j", "i"),
        voxel_to_world=affine,
    )
    transform = np.eye(4)
    if field:
        transform = xr.zeros_like(moving).expand_dims(
            world_component=["z", "y", "x"], axis=-1
        )
        transform.attrs = {"representation": "displacement", "spatial_units": "mm"}
    actual, valid = resample(moving, moving, transform, device=device)
    np.testing.assert_array_equal(actual.values, moving.values)
    assert valid.values.all()


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_linear_pull_at_centers_and_between_neighbors(device, dtype):
    """A single pull copies even columns and interpolates odd columns."""
    data = np.random.default_rng(124).choice([0, 2**52], (1, 5, 250)).astype(dtype)
    moving = create_voxeldata(data, dims=("k", "j", "i"), voxel_to_world=np.eye(4))
    transform = np.eye(4)
    transform[2, 2] = 0.5
    actual, valid = resample(moving, moving, transform, device=device)
    left = data[..., :125]
    np.testing.assert_array_equal(actual.values[..., ::2], left)
    np.testing.assert_array_equal(
        actual.values[..., 1::2], (left + data[..., 1:126]) / 2
    )
    assert valid.values.all()


def test_integer_linear_batch_matches_native_voxel_weights(device):
    """Different pulls in one batch preserve half ties and all eight corner weights."""
    # Two frames span multiple interpolation blocks, including a partial last block.
    shape = (14, 96, 100)
    values = np.random.default_rng(203).integers(-1000, 1000, shape, dtype=np.int64)
    values[0, 0, :3] = [0, 1, 2]
    image = create_voxeldata(values, dims=("k", "j", "i"), voxel_to_world=np.eye(4))
    matrices = np.stack([np.eye(4), np.eye(4)])
    matrices[0, 2, 3] = 0.5
    matrices[1, :3, 3] = [-0.25, 0.5, 0.75]
    matrices[1, 2, 1] = -0.125
    actual, valid = resample(image, image, matrices, device=device, batch_size=2)

    indices = np.indices(shape).reshape(3, -1)
    for frame in range(len(matrices)):
        query = matrices[frame, :3, :3] @ indices + matrices[frame, :3, 3, None]
        inside = ((0 <= query) & (query <= np.array(shape)[:, None] - 1)).all(axis=0)
        expected = map_coordinates(
            values.astype(np.float64), query, order=1, mode="nearest"
        )
        expected[~inside] = values.min()
        np.testing.assert_array_equal(valid[frame], inside.reshape(shape))
        np.testing.assert_array_equal(actual[frame], np.rint(expected).reshape(shape))
    np.testing.assert_array_equal(actual[0, 0, 0, :2], [0, 2])


@pytest.mark.parametrize("planar", [True, False])
def test_linear_native_double_and_cpu_shared_point_tiles(monkeypatch, planar, device):
    shape = (1 if planar else 3, 5, 7)
    moving = create_voxeldata(
        np.arange(np.prod(shape), dtype=np.float32).reshape(shape),
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    calls = []
    native = F.grid_sample

    def sample(source, grid, **options):
        calls.append((source.shape, source.stride(0), source.dtype, grid.dtype))
        return native(source, grid, **options)

    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    monkeypatch.setattr(F, "grid_sample", sample)
    transform = np.eye(4)
    transform[2, 2:] = [0.875, 0.125]
    try:
        actual, valid = resample(moving, moving, transform, device=device)
    finally:
        torch.set_num_threads(threads)
    np.testing.assert_array_equal(
        actual.values, moving.values + 0.125 * (1 - np.arange(7))
    )
    assert valid.values.all()
    assert len(calls) == 1
    sampled_shape, stride, source_dtype, grid_dtype = calls[0]
    assert source_dtype == grid_dtype == torch.float64
    if planar:
        assert sampled_shape == (1, 1, 5, 7)
    elif device == "cpu":
        # 105 points require padding across four shared-image tasks.
        assert sampled_shape == (4, 1, 3, 5, 7)
        assert stride == 0
    else:
        assert sampled_shape == (1, 1, 3, 5, 7)


@pytest.mark.parametrize("field", [False, True])
def test_shared_queries_preserve_inputs_and_batches(field, device):
    shape = (3, 5, 7)
    moving = create_voxeldata(
        np.random.default_rng(14).uniform(1, 10, shape).astype(np.float32),
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    series = xr.concat(
        [moving, moving * 2, moving * 3],
        dim=xr.IndexVariable("time", [2.0, 4.0, 8.0]),
    )
    if field:
        mapping = xr.concat(
            [moving.copy(data=np.full(shape, value)) for value in (0.1, -0.2, 0.3)],
            dim=xr.IndexVariable("world_component", ["z", "y", "x"]),
        ).transpose("k", "j", "i", "world_component")
        mapping.attrs = {"representation": "displacement", "spatial_units": "mm"}
    else:
        mapping = np.eye(4)
        mapping[:3, 3] = [0.1, -0.2, 0.3]
    before_image = series.copy(deep=True)
    before_map = (
        mapping.copy(deep=True) if isinstance(mapping, xr.DataArray) else mapping.copy()
    )
    once, once_valid = resample(series, moving, mapping, batch_size=1, device=device)
    batched, valid = resample(series, moving, mapping, batch_size=3, device=device)
    xr.testing.assert_identical(once, batched)
    xr.testing.assert_identical(once_valid, valid)
    xr.testing.assert_identical(series, before_image)
    if field:
        xr.testing.assert_identical(mapping, before_map)
    else:
        np.testing.assert_array_equal(mapping, before_map)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_linear_singleton_faces_remain_half_open(axis, device):
    shape = [3, 5, 7]
    shape[axis] = 1
    moving = create_voxeldata(
        np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 17,
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    for offset, supported in [
        (-0.5, True),
        (np.nextafter(0.5, -np.inf), True),
        (0.5, False),
    ]:
        mapping = np.eye(4)
        mapping[axis, 3] = offset
        actual, valid = resample(moving, moving, mapping, device=device)
        assert valid.values.all() == supported
        expected = moving.values if supported else np.full(shape, moving.values.min())
        np.testing.assert_array_equal(actual.values, expected)


@pytest.mark.parametrize("interpolation", ["nearest", "linear", "bspline"])
def test_half_voxel_shift_at_large_world_origin(interpolation, device):
    """Changing the shared grid origin preserves both shifted values and support."""
    data = np.arange(10, dtype=np.float64).reshape(1, 2, 5)
    transforms = np.repeat(np.eye(4)[None], 2, axis=0)
    transforms[:, 2, 3] = [0.5, -0.5]
    near = create_voxeldata(data, dims=("k", "j", "i"), voxel_to_world=np.eye(4))
    expected, valid = resample(
        near, near, transforms, interpolation=interpolation, device=device
    )
    np.testing.assert_array_equal(
        valid.values[:, 0, 0],
        [[True, True, True, True, False], [False, True, True, True, True]],
    )
    for origin in (2**52, -(2**52)):
        affine = np.eye(4)
        affine[2, 3] = origin
        far = create_voxeldata(data, dims=("k", "j", "i"), voxel_to_world=affine)
        actual, supported = resample(
            far, far, transforms, interpolation=interpolation, device=device
        )
        np.testing.assert_array_equal(actual.values, expected.values)
        np.testing.assert_array_equal(supported.values, valid.values)


@pytest.mark.parametrize(
    "source_origin,reference_origin", [(0.5, -(2**52)), (2**52, -0.5)]
)
def test_large_translation_preserves_fractional_grid_origin(
    source_origin, reference_origin, device
):
    """A large translation between grids leaves a known half-voxel shift."""
    data = np.array([[[1.0, 3.0, 5.0]]])
    affine = np.eye(4)
    affine[2, 3] = source_origin
    moving = create_voxeldata(data, dims=("k", "j", "i"), voxel_to_world=affine)
    affine = np.eye(4)
    affine[2, 3] = reference_origin
    reference = create_voxeldata(data, dims=("k", "j", "i"), voxel_to_world=affine)
    transform = np.eye(4)
    transform[2, 3] = 2**52
    actual, valid = resample(moving, reference, transform, device=device)
    np.testing.assert_array_equal(actual.values, [[[1.0, 2.0, 4.0]]])
    np.testing.assert_array_equal(valid.values, [[[False, True, True]]])


def test_composition_overflow_uses_physical_mapping(device):
    moving = create_voxeldata(
        np.full((1, 1, 1), 7, dtype=np.float32),
        dims=("k", "j", "i"),
        voxel_to_world=np.diag([10.0, 10.0, 10.0, 1.0]),
    )
    actual, valid = resample(
        moving, moving, np.diag([4e307, 4e307, 4e307, 1.0]), device=device
    )
    np.testing.assert_array_equal(actual.values, moving.values)
    assert valid.values.all()


def test_nonfinite_physical_queries_still_fail(device):
    moving = create_voxeldata(
        np.ones((2, 2, 2), dtype=np.float32),
        dims=("k", "j", "i"),
        voxel_to_world=np.diag([0.5, 0.5, 0.5, 1.0]),
    )
    mapping = np.eye(4)
    mapping[0, 3] = np.finfo(np.float64).max
    with pytest.raises(ValueError, match="nonfinite sampling coordinates"):
        resample(moving, moving, mapping, device=device)


def test_finite_outside_queries_keep_minimum_fill(device):
    moving = create_voxeldata(
        np.arange(4, dtype=np.float32).reshape(1, 2, 2) + 7,
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    mapping = np.eye(4)
    mapping[2, 3] = 1e308
    actual, valid = resample(moving, moving, mapping, device=device)
    assert not valid.values.any()
    np.testing.assert_array_equal(actual.values, np.full(moving.shape, 7))


def test_linear_keeps_double_coordinate_cells(device):
    values = np.zeros((1, 2, 3), dtype=np.float32)
    values[..., 2] = 1e8
    moving = create_voxeldata(values, dims=("k", "j", "i"), voxel_to_world=np.eye(4))
    reference = moving.isel(j=slice(0, 1), i=slice(1, 2))
    mapping = np.eye(4)
    mapping[2, 3] = 2.0**-30
    actual, valid = resample(moving, reference, mapping, device=device)
    assert valid.values.all()
    # A float32 sampler rounds this query onto the knot and incorrectly returns zero.
    np.testing.assert_array_equal(
        actual.values, np.full(reference.shape, np.float32(1e8 * 2.0**-30))
    )


def test_cpu_linear_honors_explicit_device_under_default_context():
    moving = create_voxeldata(
        np.arange(15, dtype=np.float32).reshape(1, 3, 5),
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    with torch.device("meta"):
        actual, valid = resample(moving, moving, np.eye(4), device="cpu")
    np.testing.assert_array_equal(actual.values, moving.values)
    assert valid.values.all()
