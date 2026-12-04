"""Public SyN contracts: independent nonlinear truth, original samples and batches."""

import numpy as np
import pytest
import torch
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal
from registration_options import RegistrationOptions
from scipy.ndimage import map_coordinates
from voxeldata import create_voxeldata

from voxreg import position_to_world, register
from voxreg.metrics import compute_local_ncc
from voxreg.sampling import sample_displaced


def test_syn_local_correlation_preserves_fit_on_a_bright_background(
    recording_factory, device
):
    """An additive intensity offset preserves both motion and metric validity."""
    recording, _, _ = recording_factory()
    recording = recording.isel(j=slice(16), i=slice(16))
    # These increments remain exactly representable after adding 10,000 in float32.
    texture = np.random.default_rng(42).integers(0, 1025, (1, 16, 16))
    texture = texture.astype(np.float32) / 1024
    recording = recording.copy(
        data=np.stack((texture, np.roll(texture, 1, axis=-1), np.ones_like(texture)))
    )
    fits = []
    for background in (0, 10_000):
        moving = recording.copy(data=recording.values + background)
        result = register(
            moving,
            moving.isel(time=0, drop=True),
            transform="syn",
            device=device,
            max_iterations=3,
            return_transforms=True,
            progress=False,
        )
        diagnostics = result["diagnostics"].to_dataset()
        assert_array_equal(
            diagnostics.status, ["max_iterations"] * 2 + ["invalid_metric"]
        )
        assert_allclose(diagnostics.objective[0], -1, atol=1e-6)
        assert np.isnan(diagnostics.objective[2].item())
        field = result["forward"].to_dataset()["transform"]
        assert np.abs(field.isel(time=1).values).max() > 0
        fits.append((field, diagnostics.objective[:2]))
    for original, bright in zip(*fits, strict=True):
        assert_allclose(original, bright, rtol=0, atol=1e-6)


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize(
    "options",
    [
        {"syn_cc_radius": 2, "syn_update_sigma": 1.5, "syn_total_sigma": 0.5},
        {"syn_cc_radius": 1},
        {"syn_update_sigma": 0.0},
        {"syn_total_sigma": 0.0},
        {"syn_update_sigma": np.float64(0.8), "syn_total_sigma": np.int64(1)},
    ],
)
def test_public_syn_controls(nonlinear_pair_factory, device, planar, options):
    fixed, moving, _, _ = nonlinear_pair_factory(planar)
    common: RegistrationOptions = {
        "transform": "syn",
        "return_transforms": True,
        "max_iterations": 3,
        "device": device,
        "progress": False,
    }
    baseline = register(moving, fixed, **common)
    result = register(moving, fixed, **common, **options)
    for public, diagnostic, default in (
        ("syn_cc_radius", "cc_radius", 2),
        ("syn_update_sigma", "update_sigma_voxels", 1.5),
        ("syn_total_sigma", "total_sigma_voxels", 0.5),
    ):
        assert result["diagnostics"].to_dataset().attrs[diagnostic] == options.get(
            public, default
        )
    assert result["diagnostics"].to_dataset().n_iterations.item() == 3
    assert np.isfinite(result["diagnostics"].to_dataset().objective).all()
    assert result["diagnostics"].to_dataset().min_jacobian.item() > 0
    assert "forward" in result
    assert "forward" in baseline
    if options == {
        "syn_cc_radius": 2,
        "syn_update_sigma": 1.5,
        "syn_total_sigma": 0.5,
    }:
        xr.testing.assert_identical(
            result["images"].to_dataset()["registered"],
            baseline["images"].to_dataset()["registered"],
        )
        xr.testing.assert_identical(
            result["images"].to_dataset()["valid"],
            baseline["images"].to_dataset()["valid"],
        )
        xr.testing.assert_identical(
            result["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component"),
            baseline["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component"),
        )
        xr.testing.assert_identical(
            result["inverse"]
            .to_dataset()["transform"]
            .transpose(..., "world_component"),
            baseline["inverse"]
            .to_dataset()["transform"]
            .transpose(..., "world_component"),
        )
    else:
        assert not np.array_equal(
            result["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component")
            .values,
            baseline["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component")
            .values,
        )


@pytest.mark.parametrize(
    "name, values",
    [
        ("syn_cc_radius", [0, -1, 1.5, True, None, "2", np.nan, np.inf]),
        ("syn_update_sigma", [-1, True, None, "1.5", np.nan, np.inf, -np.inf]),
        ("syn_total_sigma", [-1, True, None, "0.5", np.nan, np.inf, -np.inf]),
    ],
)
def test_public_syn_controls_validate(linear_pair_factory, name, values):
    fixed, moving, _ = linear_pair_factory(True, "rigid")
    for value in values:
        with pytest.raises(ValueError, match=name):
            register(moving, fixed, transform="syn", **{name: value})


@pytest.mark.parametrize("transform", ["translation", "rigid", "affine"])
@pytest.mark.parametrize(
    "options",
    [
        {"syn_cc_radius": 3},
        {"syn_update_sigma": 0},
        {"syn_total_sigma": 0},
    ],
)
def test_public_syn_controls_reject_linear_models(
    linear_pair_factory, transform, options
):
    fixed, moving, _ = linear_pair_factory(True, "rigid")
    with pytest.raises(ValueError, match='require transform="syn"'):
        register(moving, fixed, transform=transform, **options)


@pytest.mark.parametrize("shape", [(23, 31), (7, 9, 11)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_local_ncc_rejects_roundoff_in_constant_neighborhoods(device, shape, dtype):
    values = torch.full(
        (2, *shape), 0.1, device=device, dtype=dtype, requires_grad=True
    )
    loss, meaningful = compute_local_ncc(
        values, values.detach(), torch.ones_like(values, dtype=torch.bool), 2
    )
    assert not meaningful.any()
    assert torch.equal(loss, torch.zeros_like(loss))
    gradient = torch.autograd.grad(loss.sum(), values)[0]
    assert torch.equal(gradient, torch.zeros_like(gradient))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_local_ncc_follows_fitting_tensor_precision(device, dtype):
    values = torch.arange(40, dtype=dtype, device=device).reshape(2, 4, 5) / 40
    moving = values.sin().requires_grad_()
    fixed = (values * 3).cos()
    valid = torch.ones_like(moving, dtype=torch.bool)
    loss, meaningful = compute_local_ncc(moving, fixed, valid, radius=1)
    assert loss.dtype == dtype and meaningful.all() and torch.isfinite(loss).all()
    gradient = torch.autograd.grad(loss.sum(), moving)[0]
    assert gradient.dtype == dtype and torch.isfinite(gradient).all()


def _ell(data):
    return np.linalg.norm(
        position_to_world(data)[:3, 1 if data.sizes["k"] == 1 else 0 : 3], axis=0
    ).min()


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("fixed_budget", [False, True])
@pytest.mark.parametrize("axis_aligned", [False, True])
def test_syn_known_nonlinear_recovery(
    nonlinear_pair_factory, device, planar, fixed_budget, axis_aligned
):
    fixed, moving, truth, inverse = nonlinear_pair_factory(
        planar, axis_aligned=axis_aligned
    )
    source = moving.copy(deep=True)
    budget: RegistrationOptions = (
        {"max_iterations": 120, "convergence_window_size": 1000} if fixed_budget else {}
    )
    result = register(
        moving,
        fixed,
        return_transforms=True,
        transform="syn",
        device=device,
        **budget,
    )
    ell = _ell(fixed)
    points = np.indices(fixed.shape).reshape(3, -1).T
    design = np.column_stack((points, np.ones(len(points))))
    best_linear = design @ np.linalg.lstsq(design, truth.reshape(-1, 3), rcond=None)[0]
    # Even the best affine correspondence cannot meet the nonlinear truth gate.
    assert (
        np.sqrt(np.mean(np.sum((best_linear - truth.reshape(-1, 3)) ** 2, axis=1)))
        / ell
        > 0.25
    )
    for actual, expected in [
        (
            result["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component"),
            truth,
        ),
        (
            result["inverse"]
            .to_dataset()["transform"]
            .transpose(..., "world_component"),
            inverse,
        ),
    ]:
        assert actual is not None
        assert actual.dims == ("k", "j", "i", "world_component")
        assert actual.dtype == np.float64
        assert list(actual.world_component.values) == ["z", "y", "x"]
        assert actual.attrs["representation"] == "displacement"
        assert (
            np.sqrt(np.mean(np.sum((actual.values - expected) ** 2, axis=-1))) / ell
            < 0.25
        )
    assert result["diagnostics"].to_dataset().min_jacobian > 0
    assert np.isfinite(result["diagnostics"].to_dataset().inverse_error)
    assert result["diagnostics"].to_dataset().ncc_squared > 0.98
    assert result["images"].to_dataset()["registered"].dims == fixed.dims
    assert result["images"].to_dataset()["registered"].dtype == moving.dtype
    assert result["images"].to_dataset()["registered"].attrs == moving.attrs
    xr.testing.assert_identical(moving, source)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("fixed_budget", [False, True])
@pytest.mark.parametrize("axis_aligned", [False, True])
def test_syn_cpu_cuda_point_gate(
    nonlinear_pair_factory, planar, fixed_budget, axis_aligned
):
    fixed, moving, _, _ = nonlinear_pair_factory(planar, axis_aligned=axis_aligned)
    budget: RegistrationOptions = (
        {"max_iterations": 120, "convergence_window_size": 1000} if fixed_budget else {}
    )
    results = [
        register(
            moving,
            fixed,
            return_transforms=True,
            transform="syn",
            device=d,
            **budget,
        )
        for d in ("cpu", "cuda")
    ]
    for group in ("forward", "inverse"):
        difference = (
            results[0][group]
            .to_dataset()["transform"]
            .transpose(..., "world_component")
            .values
            - results[1][group]
            .to_dataset()["transform"]
            .transpose(..., "world_component")
            .values
        )
        assert np.linalg.norm(difference, axis=-1).max() / _ell(fixed) < 0.01


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.uint16])
def test_syn_complete_seed_and_original_output(
    linear_pair_factory, device, planar, dtype
):
    fixed, moving, seed = linear_pair_factory(planar, "affine")
    if dtype == np.uint16:
        moving = moving.copy(data=np.rint(moving.values * 3000).astype(dtype))
    else:
        moving = moving.copy(data=2**30 + moving.values.astype(dtype) * 0.001)
        fixed = fixed.copy(data=2**30 + fixed.values.astype(dtype) * 0.001)
    moving.name = "power"
    moving.attrs.update(units="power", subject="unchanged")
    original = moving.copy(deep=True)
    r = register(
        moving,
        fixed,
        return_transforms=True,
        transform="syn",
        initial_transform=seed,
        device=device,
        max_iterations=1,
        learning_rate=1e-12,
    )
    assert "inverse" in r
    assert "forward" in r
    points = position_to_world(fixed) @ np.vstack(
        (np.indices(fixed.shape).reshape(3, -1), np.ones((1, fixed.size)))
    )
    expected = ((seed @ points) - points)[:3].T.reshape(*fixed.shape, 3)
    assert_allclose(
        r["forward"].to_dataset()["transform"].transpose(..., "world_component").values,
        expected,
        rtol=0,
        atol=2e-12,
    )
    mapped = (
        np.linalg.inv(position_to_world(moving))
        @ np.vstack(
            (
                (
                    points[:3].T
                    + r["forward"]
                    .to_dataset()["transform"]
                    .transpose(..., "world_component")
                    .values.reshape(-1, 3)
                ).T,
                np.ones((1, fixed.size)),
            )
        )
    )[:3]
    valid = (
        (mapped >= -1e-5) & (mapped <= np.array(moving.shape)[:, None] - 1 + 1e-5)
    ).all(axis=0)
    sampled = map_coordinates(
        moving.values.astype(float), mapped, order=1, mode="nearest", prefilter=False
    )
    sampled = np.where(valid, sampled, moving.values.min()).reshape(fixed.shape)
    if dtype == np.uint16:
        sampled = np.rint(sampled).clip(0, np.iinfo(dtype).max).astype(dtype)
    assert_allclose(
        r["images"].to_dataset()["registered"].values,
        sampled,
        rtol=0,
        atol=0 if dtype == np.uint16 else 8 * np.spacing(float(moving.values.max())),
    )
    assert_array_equal(
        r["images"].to_dataset()["valid"].values, valid.reshape(fixed.shape)
    )
    assert (
        r["images"].to_dataset()["registered"].xindexes["z"].equals(fixed.xindexes["z"])
    )
    assert (
        r["inverse"]
        .to_dataset()["transform"]
        .transpose(..., "world_component")
        .xindexes["z"]
        .equals(moving.xindexes["z"])
    )
    assert (
        r["images"].to_dataset()["registered"].name == "registered"
        and r["images"].to_dataset()["registered"].attrs == moving.attrs
    )
    xr.testing.assert_identical(moving, original)


@pytest.mark.parametrize("planar", [True, False])
def test_syn_reference_failure_isolation_and_chunks(
    nonlinear_pair_factory, device, planar
):
    fixed, moving, truth, _ = nonlinear_pair_factory(planar)
    recording = xr.concat(
        [fixed, moving, moving.copy(data=np.full_like(moving.values, 0.5))],
        dim=xr.IndexVariable("time", [2.0, 4.0, 8.0]),
    )
    recording = recording.assign_coords(acquisition=("time", [10, 11, 12]))
    recording.attrs = moving.attrs.copy()
    recording.name = moving.name
    results = []
    for batch in [1, 3]:
        events = []
        result = register(
            recording,
            return_transforms=True,
            transform="syn",
            device=device,
            max_iterations=60,
            convergence_window_size=1000,
            batch_size=batch,
            progress=lambda n, total, events=events: events.append((n, total)),
        )
        assert "forward" in result
        results.append(result)
        assert events[-1] == (3, 3)
        assert_array_equal(result["images"].to_dataset()["registered"][0], recording[0])
        assert_array_equal(
            result["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component")[0],
            0,
        )
        assert_array_equal(
            result["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component")[2],
            0,
        )
        assert list(result["diagnostics"].to_dataset().status.values) == [
            "reference",
            "max_iterations",
            "invalid_metric",
        ]
        assert_array_equal(result["diagnostics"].to_dataset().n_iterations, [0, 60, 0])
        assert_array_equal(
            result["images"].to_dataset()["registered"].time, recording.time
        )
        assert_array_equal(
            result["images"].to_dataset()["registered"].acquisition,
            recording.acquisition,
        )
        assert (
            np.sqrt(
                np.mean(
                    np.sum(
                        (
                            result["forward"]
                            .to_dataset()["transform"]
                            .transpose(..., "world_component")[1]
                            .values
                            - truth
                        )
                        ** 2,
                        axis=-1,
                    )
                )
            )
            / _ell(fixed)
            < 0.25
        )
    assert "forward" in results[0] and "forward" in results[1]
    assert (
        np.linalg.norm(
            results[0]["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component")
            .values
            - results[1]["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component")
            .values,
            axis=-1,
        ).max()
        / _ell(fixed)
        < 0.01
    )


def test_syn_callback_ownership_and_exceptions(nonlinear_pair_factory):
    fixed, moving, _, _ = nonlinear_pair_factory(True)
    reports = []

    def callback(update):
        reports.append(
            (
                update.frame_indices.copy(),
                update.n_iterations.copy(),
                update.objective.copy(),
            )
        )
        update.frame_indices[:] = -100
        update.n_iterations[:] = -100
        update.objective[:] = np.nan

    result = register(
        moving,
        fixed,
        transform="syn",
        max_iterations=3,
        callback_interval=2,
        callback=callback,
    )
    assert [int(n[0]) for _, n, _ in reports] == [0, 2, 3]
    assert np.isfinite(result["diagnostics"].to_dataset().objective)

    def fail(_update):
        raise RuntimeError("caller error")

    with pytest.raises(RuntimeError, match="caller error"):
        register(
            moving,
            fixed,
            transform="syn",
            max_iterations=1,
            callback=fail,
        )


def test_syn_rejects_mixed_and_reflected_seed(
    slice_volume_pair_factory, linear_pair_factory
):
    volume, plane, _ = slice_volume_pair_factory("rigid")
    with pytest.raises(ValueError, match="mixed-dimensional"):
        register(plane, volume, transform="syn")
    fixed, moving, _ = linear_pair_factory(False)
    reflection = np.eye(4)
    reflection[0, 0] = -1
    with pytest.raises(ValueError, match="orientation"):
        register(moving, fixed, transform="syn", initial_transform=reflection)


@pytest.mark.parametrize("planar", [True, False])
def test_displaced_interpolation_identity_and_gradients(
    nonlinear_pair_factory, device, planar
):
    _, moving, _, _ = nonlinear_pair_factory(planar)
    data = moving.values[0] if planar else moving.values
    image = torch.tensor(data[None], device=device)
    identity = torch.stack(
        torch.meshgrid(
            *(
                torch.linspace(-1, 1, n, device=device, dtype=torch.float64)
                for n in data.shape
            ),
            indexing="ij",
        ),
        dim=-1,
    ).flip(-1)[None]
    assert_array_equal(sample_displaced(image, identity, "linear").cpu(), data[None])
    # Double output keeps fractional detail; no float32 interpolation hidden inside.
    query = (identity * 0.8 + 0.013).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda p: sample_displaced(image.double(), p, "linear"),
        (query,),
        fast_mode=True,
        eps=1e-6,
        atol=1e-5,
    )


@pytest.mark.parametrize("planar", [True, False])
def test_syn_float32_working_fields_keep_double_geometry_and_original_data(
    nonlinear_pair_factory, monkeypatch, device, planar
):
    from voxreg import syn

    fixed, moving, *_ = nonlinear_pair_factory(planar)
    fixed = fixed.copy(data=2**30 + fixed.values.astype(np.float64) * 0.001)
    moving = moving.copy(data=2**30 + moving.values.astype(np.float64) * 0.001)
    untouched = moving.copy(deep=True)
    candidate, inverse = syn._build_candidate_fields, syn.invert_final_field
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    calls = []

    def candidate_checked(uf, um, gf, gm, grid, *args):
        assert all(t.dtype == torch.float32 for t in (uf, um, gf, gm))
        assert grid.indices.dtype == grid.inverse_lattice.dtype == torch.float32
        assert grid.basis.dtype == grid.lattice.dtype == torch.float64
        calls.append("candidate")
        result = candidate(uf, um, gf, gm, grid, *args)
        assert result[0].dtype == result[1].dtype == torch.float32
        return result

    def inverse_checked(field, grid):
        assert field.dtype == grid.indices.dtype == torch.float64
        calls.append("inverse")
        return inverse(field, grid)

    monkeypatch.setattr(syn, "_build_candidate_fields", candidate_checked)
    monkeypatch.setattr(syn, "invert_final_field", inverse_checked)
    result = register(
        moving,
        fixed,
        transform="syn",
        device=device,
        max_iterations=2,
        return_transforms=True,
    )
    assert calls.count("candidate") == calls.count("inverse") == 2
    assert flags == (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    assert "forward" in result and "inverse" in result
    assert (
        result["forward"]
        .to_dataset()["transform"]
        .transpose(..., "world_component")
        .dtype
        == result["inverse"]
        .to_dataset()["transform"]
        .transpose(..., "world_component")
        .dtype
        == np.float64
    )
    assert result["images"].to_dataset()["registered"].dtype == np.float64
    assert (
        float(
            result["images"].to_dataset()["registered"].max()
            - result["images"].to_dataset()["registered"].min()
        )
        > 0
    )
    xr.testing.assert_identical(moving, untouched)


@pytest.mark.parametrize("planar", [True, False])
def test_syn_float32_fitting_is_independent_of_large_world_origin(
    nonlinear_pair_factory, device, planar
):
    from oracles import voxel

    fixed, moving, *_ = nonlinear_pair_factory(planar)
    affine = position_to_world(fixed).copy()
    affine[:3, 3] += [1e9, -2e9, 3e9]
    options: RegistrationOptions = {
        "transform": "syn",
        "device": device,
        "max_iterations": 4,
        "return_transforms": True,
    }
    original = register(moving, fixed, **options)
    shifted = register(
        voxel(moving.values, affine), voxel(fixed.values, affine), **options
    )
    assert "forward" in original and "forward" in shifted
    assert np.any(
        original["forward"]
        .to_dataset()["transform"]
        .transpose(..., "world_component")
        .values
        != 0
    )
    assert_allclose(
        shifted["forward"].to_dataset()["transform"].transpose(..., "world_component"),
        original["forward"].to_dataset()["transform"].transpose(..., "world_component"),
        rtol=0,
        atol=1e-9,
    )
    assert_array_equal(
        shifted["images"].to_dataset()["registered"],
        original["images"].to_dataset()["registered"],
    )
    assert_array_equal(
        shifted["images"].to_dataset()["valid"],
        original["images"].to_dataset()["valid"],
    )


def test_syn_rejects_unrepresentable_float32_working_lattice(nonlinear_pair_factory):
    from oracles import voxel

    fixed, moving, *_ = nonlinear_pair_factory(False)
    affine = np.diag([1e-40, 1e-40, 1e-40, 1.0])
    with pytest.raises(ValueError, match="working lattice.*float32"):
        register(
            voxel(moving.values, affine),
            voxel(fixed.values, affine),
            transform="syn",
            max_iterations=1,
        )


@pytest.mark.parametrize("planar", [True, False])
def test_syn_exchange_symmetry_is_not_one_way(nonlinear_pair_factory, device, planar):
    fixed, moving, _, _ = nonlinear_pair_factory(planar)
    options: RegistrationOptions = {
        "transform": "syn",
        "device": device,
        "max_iterations": 40,
        "convergence_window_size": 1000,
    }
    forward = register(moving, fixed, return_transforms=True, **options)
    assert "inverse" in forward
    backward = register(fixed, moving, return_transforms=True, **options)
    assert "forward" in backward
    # A same-domain mathematical symmetry check, not anatomical accuracy evidence.
    assert (
        np.linalg.norm(
            forward["inverse"]
            .to_dataset()["transform"]
            .transpose(..., "world_component")
            .values
            - backward["forward"]
            .to_dataset()["transform"]
            .transpose(..., "world_component")
            .values,
            axis=-1,
        ).max()
        / _ell(fixed)
        < 0.001
    )


def test_displaced_nearest_uses_even_ties():
    image = torch.arange(5, dtype=torch.float64)[None, None].expand(1, 3, 5)
    query = torch.tensor(
        [[[[-0.75, 0], [-0.25, 0], [0.25, 0], [0.75, 0]]]], dtype=torch.float64
    )
    assert_array_equal(sample_displaced(image, query, "nearest"), [[[0, 2, 2, 4]]])


@pytest.mark.parametrize("shape", [(6, 7), (4, 5, 6)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_local_ncc_against_explicit_neighborhoods(device, shape, dtype):
    rng = np.random.default_rng(55)
    x, y = rng.normal(size=(2, *shape)), rng.normal(size=(2, *shape))
    if dtype == torch.float32:
        x, y = x.astype(np.float32), y.astype(np.float32)
    valid = rng.uniform(size=x.shape) > 0.2
    expected = []
    for frame in range(2):
        scores = []
        for point in np.ndindex(shape):
            region = tuple(slice(max(0, p - 1), p + 2) for p in point)
            mask = valid[frame][region]
            if valid[(frame, *point)] and mask.sum() > 1:
                scores.append(
                    np.corrcoef(x[frame][region][mask], y[frame][region][mask])[0, 1]
                    ** 2
                )
        expected.append(-np.mean(scores))
    actual, meaningful = compute_local_ncc(
        torch.tensor(x, device=device),
        torch.tensor(y, device=device),
        torch.tensor(valid, device=device),
        1,
    )
    assert meaningful.all()
    assert_allclose(
        actual.cpu(), expected, rtol=0, atol=2e-6 if dtype == torch.float32 else 1e-13
    )


@pytest.mark.parametrize("planar", [True, False])
def test_syn_chunked_field_exports_match_single_chunk(
    nonlinear_pair_factory, monkeypatch, device, planar
):
    from voxreg import syn

    fixed, moving, *_ = nonlinear_pair_factory(planar)
    # Two frames with different seeds exercise batched chunks and affine terms.
    recording = xr.concat(
        [moving, moving * 1.01], dim="time", coords="minimal"
    ).assign_coords(time=[0.0, 1.0])
    center = position_to_world(fixed) @ np.r_[(np.array(fixed.shape) - 1) / 2, 1]
    # In-plane seeds keep plane inputs valid; volumes accept them unchanged.
    basis = np.linalg.qr(position_to_world(fixed)[:3, 1:3])[0]
    seeds = np.repeat(np.eye(4)[None], 2, axis=0)
    for frame, angle in enumerate((0.03, -0.02)):
        cos, sin = np.cos(angle), np.sin(angle)
        intrinsic = np.array([[cos, -sin], [sin, cos]]) * [[1.02], [0.98]]
        linear = np.eye(3) + basis @ (intrinsic - np.eye(2)) @ basis.T
        seeds[frame, :3, :3] = linear
        seeds[frame, :3, 3] = center[:3] - linear @ center[:3] + basis @ [0.03, -0.02]
    options: RegistrationOptions = {
        "transform": "syn",
        "device": device,
        "max_iterations": 3,
        "batch_size": 2,
        "initial_transform": seeds,
        "return_transforms": True,
        "progress": False,
    }
    single = register(recording, fixed, **options)
    # A one-byte target forces one-voxel chunks through every export step.
    monkeypatch.setattr(syn, "_EXPORT_CHUNK_BYTES", 1)
    chunked = register(recording, fixed, **options)
    for name in ("forward", "inverse"):
        expected = single[name].to_dataset()["transform"]
        actual = chunked[name].to_dataset()["transform"]
        assert actual.dtype == np.float64
        assert actual.dims == expected.dims
        assert_allclose(actual.values, expected.values, rtol=0, atol=1e-12)
    # The export carries both the affine seed and a fitted residual.
    world = (
        np.moveaxis(np.indices(moving.shape), 0, -1)
        @ position_to_world(moving)[:3, :3].T
        + position_to_world(moving)[:3, 3]
    )
    affine_only = np.stack(
        [
            world @ (np.linalg.inv(s)[:3, :3] - np.eye(3)).T + np.linalg.inv(s)[:3, 3]
            for s in seeds
        ]
    )
    residual = (
        actual.transpose("time", ..., "world_component").values.reshape(
            affine_only.shape
        )
        - affine_only
    )
    assert np.abs(affine_only).max() > 0.01
    assert np.abs(residual).max() > 1e-4


@pytest.mark.parametrize(
    "shape, shrink_factors",
    [((2, 12, 12), (1,)), ((5, 12, 12), (4, 1)), ((12, 2, 12), (1,))],
)
def test_syn_rejects_axes_with_two_samples(shape, shrink_factors):
    """Pinned field boundaries would leave every two-sample axis undeformed."""
    rng = np.random.default_rng(0)
    image = create_voxeldata(
        rng.random(shape, dtype=np.float32),
        dims=("k", "j", "i"),
        voxel_to_world=np.eye(4),
    )
    with pytest.raises(ValueError, match="two at shrink factor"):
        register(
            image,
            image,
            transform="syn",
            shrink_factors=shrink_factors,
            smoothing_sigmas=(0.0,) * len(shrink_factors),
            device="cpu",
            progress=False,
        )


@pytest.mark.parametrize("planar", [True, False])
def test_syn_inverse_export_round_trips_through_forward(nonlinear_pair_factory, planar):
    """Moving points pulled by the inverse and then the forward map return home."""
    fixed, moving, *_ = nonlinear_pair_factory(planar)
    # Distinct moving shape and origin separate the two export lattices.
    moving = moving.isel(j=slice(2, -1), i=slice(1, -3))
    af, am = position_to_world(fixed), position_to_world(moving)
    center = af @ np.r_[(np.array(fixed.shape) - 1) / 2, 1]
    basis = np.linalg.qr(af[:3, 1:3])[0]
    cos, sin = np.cos(0.12), np.sin(0.12)
    intrinsic = np.array([[cos, -sin], [sin, cos]]) * [[1.06], [0.95]]
    seed = np.eye(4)
    seed[:3, :3] = np.eye(3) + basis @ (intrinsic - np.eye(2)) @ basis.T
    seed[:3, 3] = center[:3] - seed[:3, :3] @ center[:3] + basis @ [0.4, -0.3]
    fitted = register(
        moving,
        fixed,
        transform="syn",
        device="cpu",
        max_iterations=40,
        initial_transform=seed,
        return_transforms=True,
        progress=False,
    )
    forward, inverse = (
        fitted[name].to_dataset()["transform"].transpose("world_component", ...).values
        for name in ("forward", "inverse")
    )
    points = np.moveaxis(np.indices(moving.shape), 0, -1) @ am[:3, :3].T + am[:3, 3]
    pulled = points + np.moveaxis(inverse, 0, -1)
    seed_inverse = np.linalg.inv(seed)
    residual = pulled - (points @ seed_inverse[:3, :3].T + seed_inverse[:3, 3])
    # A meaningful nonlinear residual makes the round trip sensitive to direction.
    assert np.abs(residual).max() > 0.2
    voxels = (pulled - af[:3, 3]) @ np.linalg.inv(af[:3, :3]).T
    upper = np.array(fixed.shape) - 1
    inside = np.all((voxels[..., 1:] >= 0) & (voxels[..., 1:] <= upper[1:]), axis=-1)
    if planar:
        inside &= np.abs(voxels[..., 0]) < 1e-6
        coordinates, components = voxels[inside][:, 1:].T, forward[:, 0]
    else:
        inside &= (voxels[..., 0] >= 0) & (voxels[..., 0] <= upper[0])
        coordinates, components = voxels[inside].T, forward
    assert inside.mean() > 0.9
    returned = pulled[inside] + np.stack(
        [map_coordinates(component, coordinates, order=1) for component in components],
        axis=-1,
    )
    assert_allclose(returned, points[inside], rtol=0, atol=0.05)
