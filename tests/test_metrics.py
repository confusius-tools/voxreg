"""MI density/gradient oracles and integration across fitting domains."""

import numpy as np
import pytest
import torch
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal
from oracles import max_pull_difference
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter

from voxreg import Stage, position_to_world, register, resample
from voxreg.metrics import Metric, compute_local_ncc
from voxreg.preparation import prepare_fitting_images


def _mi_reference(
    moving: np.ndarray, fixed: np.ndarray, valid: np.ndarray, bins: int
) -> np.ndarray:
    """Evaluate dense Mattes histograms with SciPy's cubic B-spline basis.

    Parameters
    ----------
    moving, fixed : numpy.ndarray
        Normalized per-frame intensities.
    valid : numpy.ndarray
        Valid sample pairs per frame.
    bins : int
        Histogram bins, including padding.

    Returns
    -------
    numpy.ndarray
        Negative mutual information per frame.
    """
    cubic = BSpline.basis_element([-2, -1, 0, 1, 2], extrapolate=False)
    result = []
    for a, b, mask in zip(moving, fixed, valid, strict=True):
        a, b = a[mask], b[mask]
        centers = np.arange(bins)
        moving_weights = np.nan_to_num(cubic(a[:, None] * (bins - 4) + 2 - centers))
        fixed_bins = np.minimum((b * (bins - 4) + 2).astype(int), bins - 3)
        joint = np.eye(bins)[fixed_bins].T @ moving_weights
        joint /= joint.sum()
        independent = np.outer(joint.sum(axis=1), joint.sum(axis=0))
        nonzero = joint > 0
        result.append(
            -np.sum(joint[nonzero] * np.log(joint[nonzero] / independent[nonzero]))
        )
    return np.asarray(result)


def test_mi_masked_density_chunking_and_frame_independence(device):
    rng = np.random.default_rng(751)
    x, y = rng.uniform(0, 1, (2, 3, 65, 65))
    x[:, 0, :2] = y[:, 0, :2] = [0, 1]
    valid = rng.uniform(size=x.shape) > 0.3
    valid[:, 0, :2] = True
    a = torch.tensor(x, device=device, dtype=torch.float64)
    b = torch.tensor(y, device=device, dtype=torch.float64)
    mask = torch.tensor(valid, device=device)
    expected = _mi_reference(x, y, valid, 9)
    metric = Metric("mi", 9)
    loss, good = metric(a, b, mask)
    assert good.all()
    assert_allclose(loss.cpu(), expected, rtol=0, atol=1e-12)
    for frame in range(len(a)):
        selection = slice(frame, frame + 1)
        single, _ = metric(a[selection], b[selection], mask[selection])
        assert_allclose(single.cpu(), expected[frame], rtol=0, atol=1e-12)
    changed = a.clone()
    changed[~mask] = torch.nan
    actual, good = metric(changed, b, mask)
    assert good.all()
    assert_allclose(actual.cpu(), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bins", [7, 32])
def test_mattes_value_and_moving_gradient_match_itk(bins):
    """Match ITK's value and the derivative of that value under translation."""
    import SimpleITK as sitk

    rng = np.random.default_rng(42)
    moving, fixed = rng.uniform(0.1, 0.9, (2, 13, 17))
    moving[0, :2] = fixed[0, :2] = [0, 1]
    support = np.ones(fixed.shape, dtype=np.uint8)
    support[:, -1] = 0
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(bins)
    registration.SetMetricFixedMask(sitk.GetImageFromArray(support))
    registration.SetInterpolator(sitk.sitkLinear)
    fixed_image = sitk.GetImageFromArray(fixed)
    moving_image = sitk.GetImageFromArray(moving)

    def itk_loss(offset: float) -> float:
        """Return the dense ITK metric at a horizontal offset.

        Parameters
        ----------
        offset : float
            Horizontal displacement in pixels.

        Returns
        -------
        float
            Negative Mattes MI in nats.
        """
        registration.SetInitialTransform(sitk.TranslationTransform(2, (offset, 0.0)))
        return registration.MetricEvaluate(fixed_image, moving_image)

    offset = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    left = torch.from_numpy(moving[None, :, :-1])
    right = torch.from_numpy(moving[None, :, 1:])
    samples = left + (right - left) * offset
    loss, good = Metric("mi", bins)(
        samples,
        torch.from_numpy(fixed[:, :-1]),
        torch.ones_like(samples, dtype=torch.bool),
    )
    assert good.item()
    assert_allclose(loss.item(), itk_loss(offset.item()), rtol=0, atol=1e-12)
    (gradient,) = torch.autograd.grad(loss.sum(), offset)
    step = 1e-6
    expected = (itk_loss(offset.item() + step) - itk_loss(offset.item() - step)) / (
        2 * step
    )
    assert abs(expected) > 1e-3
    assert_allclose(gradient.item(), expected, rtol=0, atol=1e-8)


def test_mattes_moving_gradient_and_invalid_support():
    a = (
        torch.linspace(0.17, 0.83, 18, dtype=torch.float64)
        .reshape(2, 9)
        .requires_grad_()
    )
    b = (
        torch.linspace(0.76, 0.11, 18, dtype=torch.float64)
        .reshape(2, 9)
        .requires_grad_()
    )
    valid = torch.ones_like(a, dtype=torch.bool)
    valid[:, 2] = False
    metric = Metric("mi", 9)
    assert torch.autograd.gradcheck(lambda x: metric(x, b, valid)[0], (a,))
    loss, _ = metric(a, b, valid)
    moving_gradient, fixed_gradient = torch.autograd.grad(
        loss.sum(), (a, b), allow_unused=True
    )
    assert fixed_gradient is None
    assert_array_equal(moving_gradient[:, 2], 0)
    assert moving_gradient.abs().sum() > 0
    for mask in (torch.zeros_like(valid), torch.arange(9)[None].expand(2, -1) == 0):
        loss, good = metric(a, b, mask)
        assert_array_equal(good, False)
        assert_array_equal(loss.detach(), 0)
    loss, good = metric(torch.ones_like(a), b, valid)
    assert_array_equal(good, False)
    assert_array_equal(loss.detach(), 0)


def test_mi_backward_does_not_retain_full_bin_weights():
    x = torch.linspace(0, 1, 10003)[None].requires_grad_()
    y = x.detach().square()
    shapes = []

    def save(tensor):
        shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        loss, good = Metric("mi")(x, y, torch.ones_like(x, dtype=torch.bool))
        loss.sum().backward()
    assert good.all()
    assert all(len(shape) != 3 or shape[1] <= 4096 for shape in shapes)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_mi_native_ranges_are_per_image_and_keep_double_contrast():
    fixed = np.array([[1e12, 1e12 + 1, 1e12 + 4]])
    moving = np.stack((fixed * 3 + 8, fixed * 7 - 2))
    fit, target = prepare_fitting_images(moving, fixed, metric="mi")
    assert_allclose(fit, np.broadcast_to([[0, 0.25, 1]], fit.shape), rtol=0, atol=1e-7)
    assert_allclose(target, [[0, 0.25, 1]], rtol=0, atol=1e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mi_native_range_handles_extreme_finite_values(dtype):
    scale = np.finfo(dtype).max
    values = np.array([[[-scale, 0, scale]]], dtype=dtype)
    original = values.copy()
    fit, target = prepare_fitting_images(values, values[0], metric="mi")
    assert_allclose(fit, [[[0, 0.5, 1]]], rtol=0, atol=1e-7)
    assert_allclose(target, [[0, 0.5, 1]], rtol=0, atol=1e-7)
    assert_array_equal(values, original)


@pytest.mark.parametrize("planar", [True, False])
def test_mi_nonlinear_contrast_recovers_independent_physical_truth(
    linear_pair_factory, planar
):
    fixed, moving, truth = linear_pair_factory(planar, "translation")
    moving = moving.copy(data=moving.values**2)
    result = register(
        moving,
        fixed,
        transform="translation",
        metric="mi",
        mi_bins=16,
        max_iterations=60,
        convergence_window_size=1000,
        return_transforms=True,
        progress=False,
        shrink_factors=(2, 1),
        smoothing_sigmas=(0.18, 0),
    )
    assert "forward" in result
    lattice = position_to_world(fixed)
    ell = np.linalg.norm(lattice[:3, :3], axis=0)[np.array(fixed.shape) > 1].min()
    points = lattice @ np.vstack(
        (np.indices(fixed.shape).reshape(3, -1), np.ones((1, fixed.size)))
    )
    residual = ((result["forward"].to_dataset()["transform"].values - truth) @ points)[
        :3
    ].T
    assert np.sqrt(np.mean(np.sum(residual**2, axis=-1))) / ell <= 0.30


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("model", ["translation", "rigid", "affine"])
def test_mi_masks_pyramids_and_original_intensity_output(
    linear_pair_factory, device, planar, model
):
    fixed, moving, _ = linear_pair_factory(planar, "rigid")
    moving = moving.copy(data=moving.values**2)
    mask = fixed.copy(data=np.ones(fixed.shape, dtype=bool))
    mask.values[..., :3] = False
    reports = []
    result = register(
        moving,
        fixed,
        transform=model,
        device=device,
        metric="mi",
        mi_bins=12,
        fixed_mask=mask,
        max_iterations=2,
        shrink_factors=(2, 1),
        smoothing_sigmas=(0.18, 0),
        return_transforms=True,
        progress=False,
        callback=lambda update: reports.append(update.objective),
    )
    assert (
        result["diagnostics"].to_dataset().attrs["metric"]
        == "negative Mattes mutual information"
    )
    assert result["diagnostics"].to_dataset().attrs["objective_units"] == "nats"
    assert result["diagnostics"].to_dataset().attrs["mi_bins"] == 12
    assert np.isfinite(result["diagnostics"].to_dataset().objective).all()
    assert result["diagnostics"].to_dataset().level_objective.shape[-1] == 2
    assert reports and all(np.isfinite(loss).all() for loss in reports)
    assert "forward" in result
    output, valid = resample(moving, fixed, result["forward"].to_dataset()["transform"])
    assert_allclose(
        result["images"].to_dataset()["registered"], output, rtol=0, atol=2e-6
    )
    assert_array_equal(result["images"].to_dataset()["valid"], valid)


@pytest.mark.parametrize("terminal_metric", ["ncc", "local_ncc"])
def test_mi_stages_motion_failure_isolation_and_overrides(
    linear_pair_factory, device, terminal_metric
):
    fixed, _, _ = linear_pair_factory(True, "rigid")
    moving = xr.concat(
        [fixed, fixed.copy(data=np.roll(fixed.values, 1, axis=-1)), fixed],
        dim=xr.IndexVariable("time", [1, 3, 5]),
    )
    mask = moving.copy(data=np.ones(moving.shape, dtype=bool))
    mask.values[2] = False
    results = []
    for source, batch in ((moving, 1), (moving, 3), (moving.chunk(time=1), 1)):
        result = register(
            source,
            transform=(
                Stage("rigid", metric="mi", mi_bins=8),
                Stage("syn", metric=terminal_metric),
            ),
            moving_mask=mask,
            device=device,
            metric="mi",
            max_iterations=2,
            batch_size=batch,
            return_transforms=True,
            progress=False,
        )
        result = result.compute(scheduler="synchronous")
        assert "stages" in result
        linear_diagnostics = result["stages/0"].to_dataset()
        assert (
            linear_diagnostics.attrs["metric"] == "negative Mattes mutual information"
        )
        assert linear_diagnostics.attrs["mi_bins"] == 8
        assert (
            linear_diagnostics.attrs["mi_kernel"]
            == "fixed boxcar, moving cubic B-spline"
        )
        assert result["stages/1"].to_dataset().attrs["metric"] == (
            "negative squared global NCC"
            if terminal_metric == "ncc"
            else "negative squared local NCC"
        )
        assert_array_equal(
            result["diagnostics"].to_dataset().status,
            ["reference", "max_iterations", "insufficient_overlap"],
        )
        assert_array_equal(result["images"].to_dataset()["registered"][0], moving[0])
        results.append(result)
    for actual in results[1:]:
        assert (
            max_pull_difference(
                results[0]["forward"].to_dataset()["transform"],
                actual["forward"].to_dataset()["transform"],
                fixed,
            )
            < 0.01
        )
        assert_allclose(
            actual["stages/0"].to_dataset().objective,
            results[0]["stages/0"].to_dataset().objective,
            atol=2e-6,
            rtol=0,
        )


@pytest.mark.parametrize(
    "options",
    [
        {"metric": "mattes"},
        {"metric": "local_ncc"},
        {"mi_bins": 4},
        {"mi_bins": 257},
        {"mi_bins": True},
        {"metric": "mi", "transform": "syn"},
    ],
)
def test_metric_validation_before_fitting(linear_pair_factory, options):
    fixed, moving, _ = linear_pair_factory(True, "rigid")
    with pytest.raises(ValueError, match="metric|mi_"):
        register(moving, fixed, **options, progress=False)


@pytest.mark.parametrize(
    "later, message",
    [(Stage("affine", metric="mi", mi_bins=4), "mi_bins"), ("syn", "SyN.*Mattes MI")],
)
@pytest.mark.parametrize("lazy", [False, True])
def test_mi_later_stage_validation_is_eager(
    linear_pair_factory, monkeypatch, later, message, lazy
):
    from voxreg import linear

    fixed, moving, _ = linear_pair_factory(True, "rigid")

    def unexpected(*args, **kwargs):
        pytest.fail("invalid metric reached fitting")

    monkeypatch.setattr(linear, "_optimize", unexpected)
    if lazy:
        moving = moving.expand_dims(time=[0]).chunk(time=1)
    with pytest.raises(ValueError, match=message):
        register(moving, fixed, transform=("rigid", later), metric="mi", progress=False)


@pytest.mark.parametrize("offset", [0.0, 1.0, 1000.0])
def test_float32_local_ncc_survives_large_intensity_offsets(offset):
    """Shift-invariant local correlation keeps float32 precision under offsets."""
    rng = np.random.default_rng(5)
    a = gaussian_filter(rng.random((20, 20, 20)), 1.5)
    b = 0.8 * a + 0.2 * gaussian_filter(rng.random((20, 20, 20)), 1.5)
    scale = 1e-4 * max(offset, 1)
    x, y = (
        (offset + scale * (a - a.mean()) / a.std())[None],
        (offset + scale * (b - b.mean()) / b.std())[None],
    )
    valid = torch.ones(x.shape, dtype=torch.bool)
    expected, expected_meaningful = compute_local_ncc(
        torch.tensor(x), torch.tensor(y), valid, 2
    )
    actual, meaningful = compute_local_ncc(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        valid,
        2,
    )
    assert expected_meaningful.item() and meaningful.item()
    assert expected.item() < -0.5
    assert_allclose(actual.item(), expected.item(), rtol=1e-3)
