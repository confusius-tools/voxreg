"""Shared translation/rigid/affine engine: physical pulls, not frozen chains."""

# ruff: noqa: B009 -- ITK generates these attributes dynamically; getattr keeps typing accurate.

import numpy as np
import pytest
import torch
import xarray as xr
from registration_options import RegistrationOptions
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from voxeldata import create_voxeldata

from voxreg import position_to_world, register
from voxreg.sampling import (
    build_world_matrices,
    make_grid,
    recover_initial_parameters,
    sample_rigid,
)
from voxreg.transforms import check_affine_parameters, configure_transform


def points(data):
    return position_to_world(data) @ np.vstack(
        (np.indices(data.shape).reshape(3, -1), np.ones((1, data.size)))
    )


def error(a, b, data):
    ell = np.linalg.norm(
        position_to_world(data)[:3, :3][:, np.array(data.shape) > 1], axis=0
    ).min()
    return (
        np.linalg.norm(((np.asarray(a) - np.asarray(b)) @ points(data))[:3], axis=0)
        / ell
    )


@pytest.mark.parametrize("model", ["rigid", "affine"])
def test_nonparallel_planes_refine_image_motion_after_geometry_alignment(
    linear_pair_factory, model, device
):
    fixed, moving, truth = linear_pair_factory(True, model)
    placement = np.eye(4)
    placement[:3, :3] = Rotation.from_rotvec([0, 0.3, 0]).as_matrix()
    placement[:3, 3] = [2, 1, -1]
    center = (position_to_world(fixed) @ np.r_[(np.array(fixed.shape) - 1) / 2, 1])[:3]
    spin = np.eye(4)
    spin[:3, :3] = Rotation.from_rotvec([0.07, 0, 0]).as_matrix()
    spin[:3, 3] = center - spin[:3, :3] @ center
    placement = placement @ spin
    moving = create_voxeldata(
        moving.values,
        dims=moving.dims,
        voxel_to_world=placement @ position_to_world(moving),
    )
    truth = placement @ truth
    kwargs: RegistrationOptions = {
        "transform": model,
        "initialization": "align_planes",
        "max_iterations": 400,
        "convergence_window_size": 401,
        "progress": False,
    }
    result = register(moving, fixed, return_transforms=True, device=device, **kwargs)
    assert (
        np.sqrt(
            np.mean(
                error(result["forward"].to_dataset()["transform"], truth, fixed) ** 2
            )
        )
        < 0.25
    )
    assert result["diagnostics"].to_dataset().objective < -0.999
    if device == "cuda":
        cpu = register(moving, fixed, return_transforms=True, device="cpu", **kwargs)
        assert (
            error(
                result["forward"].to_dataset()["transform"],
                cpu["forward"].to_dataset()["transform"],
                fixed,
            ).max()
            < 0.01
        )


@pytest.mark.parametrize("planar", [False, True])
@pytest.mark.parametrize("model", ["translation", "rigid", "affine"])
def test_seed_roundtrip_and_itk_oracle(linear_pair_factory, planar, model):
    import itk

    fixed, moving, truth = linear_pair_factory(planar, model)
    grid = configure_transform(make_grid(fixed, moving), fixed, model)
    parameters = recover_initial_parameters(truth, grid, 1)
    native = getattr(itk, "AffineTransform")[itk.D, 3].New()
    native.SetCenter(tuple(grid.center))
    native.SetMatrix(itk.matrix_from_array(truth[:3, :3]))
    native.SetTranslation(
        tuple(truth[:3, 3] + (truth[:3, :3] - np.eye(3)) @ grid.center)
    )
    expected = np.array(
        [native.TransformPoint(tuple(p[:3])) for p in points(fixed).T]
    ).T
    actual = build_world_matrices(parameters, grid)[0]
    np.testing.assert_allclose(
        (actual @ points(fixed))[:3], expected, rtol=0, atol=3e-14
    )
    failed = moving.copy(data=np.ones(moving.shape))
    r = register(
        failed,
        fixed,
        return_transforms=True,
        transform=model,
        initialization=truth,
        max_iterations=1,
    )
    assert "forward" in r
    np.testing.assert_allclose(
        r["forward"].to_dataset()["transform"], actual, atol=3e-14, rtol=0
    )
    assert r["diagnostics"].to_dataset().status == "invalid_metric"
    for key in ("linear_ii", "linear_zz"):
        if key in r["diagnostics"].to_dataset():
            assert r["diagnostics"].to_dataset()[key] == pytest.approx(
                (grid.basis.T @ truth[:3, :3] @ grid.basis)[0, 0]
            )


@pytest.mark.parametrize("planar", [False, True])
@pytest.mark.parametrize("model", ["translation", "affine"])
def test_seeded_sampling_scipy_and_gradients(
    linear_pair_factory, planar, model, device
):
    fixed, moving, truth = linear_pair_factory(planar, model)
    # Make the pivot visibly different from the geometric midpoint.
    pivot = position_to_world(fixed) @ np.r_[(np.array(fixed.shape) - 1) * 0.35, 1]
    grid = configure_transform(
        make_grid(fixed, moving, device=device, center=pivot[:3]), fixed, model
    )
    state = recover_initial_parameters(truth, grid, 1)
    state[:, -grid.basis.shape[1] :] += np.linspace(0.013, 0.021, grid.basis.shape[1])
    p = torch.tensor(state, device=device, requires_grad=True)
    values = moving.values[0] if planar else moving.values
    images = torch.tensor(values[None], device=device)
    assert torch.autograd.gradcheck(
        lambda state: sample_rigid(images, state, grid)[0].sum(),
        (p,),
        eps=1e-6,
        atol=2e-5,
        rtol=2e-4,
    )
    sampled, valid = sample_rigid(images, p, grid)
    matrix = build_world_matrices(p.detach().cpu().numpy(), grid)[0]
    coordinates = (np.linalg.inv(position_to_world(moving)) @ matrix @ points(fixed))[
        :3
    ]
    expected = map_coordinates(
        moving.values, coordinates, order=1, mode="nearest", prefilter=False
    )
    np.testing.assert_allclose(
        sampled.detach().cpu().numpy().reshape(-1), expected, atol=2e-13, rtol=0
    )
    assert valid.all()
    assert (
        len(grid.parameter_scale) == (6 if planar else 12)
        if model == "affine"
        else len(grid.parameter_scale) == (2 if planar else 3)
    )
    # Dense unweighted RMS displacements independently verify entry-wise scales.
    distances = (points(fixed)[:3] - pivot[:3, None]).T @ grid.basis
    ell = np.linalg.norm(
        position_to_world(fixed)[:3, :3][:, np.array(fixed.shape) > 1], axis=0
    ).min()
    scales = np.full(grid.basis.shape[1], ell)
    if model == "affine":
        scales = np.r_[
            np.tile(ell / np.sqrt(np.mean(distances**2, axis=0)), grid.basis.shape[1]),
            scales,
        ]
    np.testing.assert_allclose(grid.parameter_scale.cpu(), scales, rtol=2e-13)


@pytest.mark.parametrize("planar", [False, True])
@pytest.mark.parametrize("model", ["translation", "rigid", "affine"])
def test_fitting_truth_and_cpu_cuda_precision(
    linear_pair_factory, planar, model, device
):
    fixed, moving, truth = linear_pair_factory(planar, model)
    if model == "rigid":
        # Even the best translation-only fit must fail this rotation control.
        translation_only = np.eye(4)
        translation_only[:3, 3] = ((truth - np.eye(4)) @ points(fixed))[:3].mean(axis=1)
        assert np.sqrt(np.mean(error(translation_only, truth, fixed) ** 2)) > 0.25
    results = []
    for backend in ("cpu", device) if device == "cuda" else (device,):
        r = register(
            moving,
            fixed,
            return_transforms=True,
            transform=model,
            initialization="center_moments",
            max_iterations=160,
            convergence_window_size=161,
            device=backend,
            progress=False,
        )
        delta = error(r["forward"].to_dataset()["transform"], truth, fixed)
        assert np.sqrt(np.mean(delta**2)) < 0.25
        assert r["diagnostics"].to_dataset().objective < -0.99
        assert r["diagnostics"].to_dataset().status == "max_iterations"
        results.append(r)
    if len(results) > 1:
        assert (
            error(
                results[0]["forward"].to_dataset()["transform"],
                results[1]["forward"].to_dataset()["transform"],
                fixed,
            ).max()
            < 0.01
        )
        np.testing.assert_array_equal(
            results[0]["diagnostics"].to_dataset().n_iterations,
            results[1]["diagnostics"].to_dataset().n_iterations,
        )


@pytest.mark.parametrize("model", ["translation", "affine"])
def test_series_batch_reference_and_explicit_seed(recording_factory, model, device):
    data, _, _ = recording_factory(oblique=True, strided=True)
    options: RegistrationOptions = {
        "transform": model,
        "max_iterations": 100,
        "convergence_window_size": 101,
        "progress": False,
        "initialization": "center_moments",
        "device": device,
    }
    a = register(data, return_transforms=True, batch_size=1, **options)
    assert "forward" in a
    b = register(data, return_transforms=True, batch_size=3, **options)
    assert "forward" in b
    fixed = data.isel(time=0, drop=True)
    for first, second in zip(
        a["forward"].to_dataset()["transform"].values,
        b["forward"].to_dataset()["transform"].values,
        strict=True,
    ):
        assert error(first, second, fixed).max() < 0.01
    np.testing.assert_array_equal(
        a["diagnostics"].to_dataset().n_iterations,
        b["diagnostics"].to_dataset().n_iterations,
    )
    np.testing.assert_array_equal(a["forward"].to_dataset()["transform"][0], np.eye(4))
    np.testing.assert_array_equal(a["images"].to_dataset()["registered"][0], data[0])
    c = register(
        data,
        return_transforms=True,
        transform=model,
        initialization=a["forward"].to_dataset()["transform"],
        max_iterations=1,
        progress=False,
    )
    assert c["diagnostics"].to_dataset().status[0] == "reference"
    bad = a["forward"].to_dataset()["transform"].copy(deep=True)
    bad.values[0, :3, 3] += (
        0.1 * make_grid(data.isel(time=0, drop=True), data).basis[:, 0]
    )
    with pytest.raises(ValueError, match="implicit reference"):
        register(
            data,
            return_transforms=True,
            transform=model,
            initialization=bad,
            progress=False,
        )


@pytest.mark.parametrize("model", ["translation", "affine"])
def test_same_grid_slice_kernel_against_independent_path(recording_factory, model):
    data, _, _ = recording_factory(oblique=True, strided=True)
    fixed = data.isel(time=0, drop=True)
    moving = data.isel(time=1, drop=True)
    grid = configure_transform(make_grid(fixed, moving), fixed, model)
    p = grid.parameter_scale.new_zeros((1, len(grid.parameter_scale)))
    p[0, -2:] = p.new_tensor([0.02, -0.03])
    if model == "affine":
        p[0, :4] = p.new_tensor([0.01, -0.02, 0.015, -0.005])
    images = torch.tensor(moving.values.astype(np.float64))
    actual, valid = sample_rigid(images, p, grid)
    matrix = build_world_matrices(p, grid)[0]
    coords = (np.linalg.inv(position_to_world(moving)) @ matrix @ points(fixed))[:3]
    expected = map_coordinates(
        moving.values.astype(np.float64),
        coords,
        order=1,
        mode="nearest",
        prefilter=False,
    )
    np.testing.assert_allclose(actual.numpy().reshape(-1), expected, atol=2e-13, rtol=0)
    expected_valid = (
        (coords >= -1e-5) & (coords <= np.array(moving.shape)[:, None] - 1 + 1e-5)
    ).all(axis=0)
    np.testing.assert_array_equal(valid.numpy().reshape(-1), expected_valid)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 4)),
        np.diag([0, 1, 1, 1]),
        np.diag([1e-10, 1, 1, 1]),
        np.full((4, 4), np.nan),
        np.ones((3, 3)),
    ],
)
def test_invalid_affine_seed(linear_pair_factory, bad):
    fixed, moving, _ = linear_pair_factory(False)
    with pytest.raises(ValueError):
        register(moving, fixed, transform="affine", initialization=bad, progress=False)


@pytest.mark.parametrize("model", ["translation", "rigid"])
def test_restricted_models_reject_nonmatching_seed(linear_pair_factory, model):
    fixed, moving, truth = linear_pair_factory(False)
    with pytest.raises(ValueError, match="identity linear|proper rigid"):
        register(moving, fixed, transform=model, initialization=truth, progress=False)
    with pytest.raises(ValueError, match="proper rigid"):
        register(moving, fixed, initialization=truth, progress=False)


@pytest.mark.parametrize("planar", [False, True])
def test_affine_seed_is_refined_as_full_pose_not_frozen_prefix(
    linear_pair_factory, planar
):
    fixed, moving, truth = linear_pair_factory(planar)
    normal = position_to_world(fixed)[:3, 0]
    normal /= np.linalg.norm(normal)
    shift = np.array([20.0, -12.0, 8.0])
    if planar:
        shift -= normal * np.dot(normal, shift)
    affine = position_to_world(moving)
    affine[:3, 3] += shift
    moving = create_voxeldata(
        moving.values.copy(), dims=moving.dims, voxel_to_world=affine
    )
    truth = truth.copy()
    truth[:3, 3] += shift
    grid = make_grid(fixed, moving)
    seed = truth.copy()
    seed[:3, :3] += grid.basis @ (np.eye(grid.basis.shape[1]) * 0.01) @ grid.basis.T
    seed[:3, 3] -= (seed[:3, :3] - truth[:3, :3]) @ grid.center
    seed[:3, 3] += grid.basis @ np.full(grid.basis.shape[1], 0.03)
    r = register(
        moving,
        fixed,
        return_transforms=True,
        transform="affine",
        initialization=seed,
        max_iterations=160,
        convergence_window_size=161,
        progress=False,
    )
    assert "forward" in r
    before = np.sqrt(np.mean(error(seed, truth, fixed) ** 2))
    after = np.sqrt(
        np.mean(error(r["forward"].to_dataset()["transform"], truth, fixed) ** 2)
    )
    assert after < 0.25 and after < before / 4
    assert (
        np.max(
            np.abs(r["forward"].to_dataset()["transform"].values[:3, :3] - seed[:3, :3])
        )
        > 1e-4
    )


@pytest.mark.parametrize("planar", [False, True])
def test_affine_final_interpolation_preserves_float64_detail(
    linear_pair_factory, planar
):
    fixed, moving, truth = linear_pair_factory(planar)
    fixed = fixed.copy(data=2.0**30 + fixed.values * 0.001)
    moving = moving.copy(data=2.0**30 + moving.values * 0.001)
    r = register(
        moving,
        fixed,
        return_transforms=True,
        transform="affine",
        initialization=truth,
        max_iterations=1,
        progress=False,
    )
    assert "forward" in r
    coordinates = (
        np.linalg.inv(position_to_world(moving))
        @ r["forward"].to_dataset()["transform"].values
        @ points(fixed)
    )[:3]
    expected = map_coordinates(
        moving.values, coordinates, order=1, mode="nearest", prefilter=False
    ).reshape(fixed.shape)
    assert (
        r["images"].to_dataset()["registered"].dtype == np.float64
        and r["images"].to_dataset()["valid"].all()
    )
    assert np.unique(r["images"].to_dataset()["registered"]).size > 100
    np.testing.assert_allclose(
        r["images"].to_dataset()["registered"], expected, atol=1e-6, rtol=0
    )


def test_reflecting_affine_seed_is_preserved(linear_pair_factory):
    fixed, moving, truth = linear_pair_factory(False)
    truth[:3, 0] *= -1
    failed = moving.copy(data=np.ones(moving.shape))
    r = register(
        failed,
        fixed,
        return_transforms=True,
        transform="affine",
        initialization=truth,
        max_iterations=1,
        progress=False,
    )
    assert "forward" in r
    np.testing.assert_allclose(
        r["forward"].to_dataset()["transform"], truth, atol=3e-14, rtol=0
    )


@pytest.mark.parametrize("model", ["translation", "affine"])
def test_planar_seed_cannot_change_unidentifiable_normal(linear_pair_factory, model):
    fixed, moving, _ = linear_pair_factory(True)
    af = position_to_world(fixed)
    normal = af[:3, 0] / np.linalg.norm(af[:3, 0])
    bad = np.eye(4)
    bad[:3, 3] = normal
    with pytest.raises(ValueError, match="preserve the fixed plane"):
        register(moving, fixed, transform=model, initialization=bad, progress=False)


def test_affine_candidate_guard_is_per_frame_and_keeps_best(
    linear_pair_factory, monkeypatch
):
    from voxreg import linear

    fixed, moving, _ = linear_pair_factory(False)
    series = xr.concat([moving, moving], dim=xr.IndexVariable("time", [0, 1]))
    original = linear.sample_rigid
    seen = []

    def sample(images, parameters, grid, **kwargs):
        # Observe candidate states without changing the production sampler.
        sampled, valid = original(images, parameters, grid, **kwargs)
        seen.append(parameters.detach().clone())
        return sampled, valid

    monkeypatch.setattr(linear, "sample_rigid", sample)
    # Test the runtime predicate directly on a batch with singular and negative maps.
    grid = configure_transform(make_grid(fixed, moving), fixed, "affine")
    p = grid.parameter_scale.new_zeros((3, 12))
    p[0, 0] = -1
    p[1, 0] = -2
    valid, sign = check_affine_parameters(p, grid)
    np.testing.assert_array_equal(valid, [False, True, True])
    np.testing.assert_array_equal(sign, [0, -1, 1])
    # A large learning rate crosses orientation or loses support; fallback is valid.
    r = register(
        series,
        fixed,
        return_transforms=True,
        transform="affine",
        learning_rate=100,
        max_iterations=2,
        progress=False,
    )
    assert "forward" in r
    assert np.isfinite(r["forward"].to_dataset()["transform"]).all()
    assert np.all(
        np.abs(np.linalg.det(r["forward"].to_dataset()["transform"].values[:, :3, :3]))
        > 1e-8
    )
    assert set(r["diagnostics"].to_dataset().status.values) <= {
        "invalid_transform",
        "insufficient_overlap",
    }
    assert any((item.abs() > 1).any() for item in seen)


def test_invalid_affine_frame_does_not_stop_companions(
    linear_pair_factory, monkeypatch
):
    from voxreg import linear

    fixed, moving, _ = linear_pair_factory(False)
    series = xr.concat([moving, moving], dim=xr.IndexVariable("time", [0, 1]))
    original = linear.check_affine_parameters
    calls = 0

    def properties(parameters, grid):
        nonlocal calls
        valid, sign = original(parameters, grid)
        # Once frame 0 stops, compaction drops it from the evaluated batch.
        if calls > 0 and len(valid) == 2:
            valid[0] = False
        calls += 1
        return valid, sign

    monkeypatch.setattr(linear, "check_affine_parameters", properties)
    result = register(
        series,
        fixed,
        return_transforms=True,
        transform="affine",
        max_iterations=2,
        progress=False,
    )
    assert "forward" in result
    np.testing.assert_array_equal(
        result["diagnostics"].to_dataset().n_iterations, [0, 2]
    )
    np.testing.assert_array_equal(
        result["diagnostics"].to_dataset().status,
        ["invalid_transform", "max_iterations"],
    )
    np.testing.assert_array_equal(
        result["forward"].to_dataset()["transform"][0], np.eye(4)
    )


def test_default_is_identical_to_explicit_rigid(recording_factory):
    data, _, _ = recording_factory()
    a = register(data, return_transforms=True, max_iterations=5, progress=False)
    b = register(
        data,
        return_transforms=True,
        transform="rigid",
        max_iterations=5,
        progress=False,
    )
    for field in (
        "images/registered",
        "images/valid",
        "forward/transform",
        "diagnostics",
    ):
        xr.testing.assert_equal(a[field], b[field])


@pytest.mark.parametrize("bad", ["euler", "nonrigid", None, 3])
def test_invalid_transform_family(bad, recording_factory):
    data, _, _ = recording_factory()
    with pytest.raises(ValueError, match="transform must"):
        register(data, transform=bad, progress=False)


def test_stopped_frames_leave_the_evaluated_batch(recording_factory, monkeypatch):
    """Frames that fail at once stop costing work and leave companions unchanged."""
    from voxreg import linear

    data, _, _ = recording_factory()
    fixed = data.isel(time=0, drop=True)
    moving = xr.concat([data.isel(time=[1])] + [data.isel(time=[1]) * 0] * 3, "time")
    moving = moving.assign_coords(time=np.arange(4.0))
    sample = linear.sample_rigid
    sizes = []

    def counted_sample(images, *args, **kwargs):
        sizes.append(len(images))
        return sample(images, *args, **kwargs)

    monkeypatch.setattr(linear, "sample_rigid", counted_sample)
    options: RegistrationOptions = {
        "device": "cpu",
        "max_iterations": 20,
        "progress": False,
    }
    batch = register(moving, fixed, return_transforms=True, **options)
    assert sizes[0] == 4
    # Diagnostics sample the full batch after fitting.
    assert sizes[1:-2] == [1] * (len(sizes) - 3)
    alone = register(moving.isel(time=[0]), fixed, return_transforms=True, **options)
    np.testing.assert_array_equal(
        batch["diagnostics"].to_dataset().status,
        ["max_iterations"] + ["invalid_metric"] * 3,
    )
    np.testing.assert_array_equal(
        batch["forward"].to_dataset()["transform"][0],
        alone["forward"].to_dataset()["transform"][0],
    )


def test_rigid_diagnostics_record_their_rotation_center(linear_pair_factory):
    """Centered rigid parameters are interpretable without an initialization."""
    fixed, moving, _ = linear_pair_factory(False)
    result = register(moving, fixed, max_iterations=1, device="cpu", progress=False)
    center = position_to_world(fixed) @ np.r_[(np.array(fixed.shape) - 1) / 2, 1]
    np.testing.assert_allclose(
        result["diagnostics"].to_dataset().attrs["rotation_center_zyx_mm"],
        center[:3],
        rtol=0,
        atol=1e-9,
    )
