"""Opt-in metric observation must not alter registration or frame progress."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from registration_options import RegistrationOptions
from result_transforms import list_transform_variables

from voxreg import register


@pytest.mark.parametrize("transform", ["rigid", "syn"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_reports_stop_with_last_active_frame(
    recording_factory, device, transform, batch_size
):
    data, _, _ = recording_factory()
    data.values[2] = 0
    events = []
    result = register(
        data,
        transform=transform,
        batch_size=batch_size,
        max_iterations=4,
        fixed_mask=data.isel(time=0, drop=True) > 0,
        callback_interval=1,
        callback=lambda update: events.append(
            (update.frame_indices, update.n_iterations)
        ),
        device=device,
        progress=False,
    )
    diagnostics = result["diagnostics"].to_dataset()
    assert_array_equal(
        diagnostics.status, ["reference", "max_iterations", "invalid_metric"]
    )
    assert_array_equal(diagnostics.n_iterations, [0, 4, 0])
    for frame in range(3):
        clocks = [
            steps[frames == frame].item() for frames, steps in events if frame in frames
        ]
        expected = list(range(5)) if frame == 1 else [0] * (1 if batch_size == 1 else 5)
        assert clocks == expected


@pytest.mark.parametrize("transform", ["rigid", "affine"])
def test_callback_preserves_results_and_reports_frame_clocks(
    recording_factory, device, transform
):
    data, _, _ = recording_factory()
    options: RegistrationOptions = {
        "device": device,
        "transform": transform,
        "batch_size": 2,
        "max_iterations": 5,
        "convergence_window_size": 6,
        "progress": False,
    }
    baseline = register(data, return_transforms=True, **options)
    events = []
    reported = register(
        data,
        return_transforms=True,
        **options,
        callback=lambda update: events.append(
            (update.frame_indices, update.n_iterations, update.objective)
        ),
        callback_interval=2,
    )
    for name in [
        "images/registered",
        "images/valid",
        *list_transform_variables(baseline),
    ]:
        assert_array_equal(reported[name].values, baseline[name].values)
    for name in baseline["diagnostics"].to_dataset():
        assert_array_equal(
            reported["diagnostics"].to_dataset()[name],
            baseline["diagnostics"].to_dataset()[name],
        )
    assert len(events) == 8
    # At step zero the identity pull compares each native frame to the reference.
    expected_loss = -(np.corrcoef(data.values.reshape(len(data), -1))[0] ** 2)
    for offset in [0, 4]:
        frame_indices = events[offset][0]
        assert_array_equal(frame_indices, np.arange(0, 2) if offset == 0 else [2])
        np.testing.assert_allclose(
            events[offset][2], expected_loss[frame_indices], atol=1e-6, rtol=0
        )
        for event, expected_clock in zip(
            events[offset : offset + 4], [0, 2, 4, 5], strict=True
        ):
            frames, steps, metric = event
            assert frames.dtype == steps.dtype == np.int64
            assert metric.dtype == np.float64
            assert_array_equal(steps[frames != 0], expected_clock)
            assert np.isfinite(metric).all()
            # Float64 callback storage does not increase float32 fitting precision.
            tolerance = 4 * np.finfo(np.float32).eps
            assert ((metric >= -1 - tolerance) & (metric <= 0)).all()
            assert_array_equal(steps[frames == 0], 0)


def test_callback_arrays_are_owned_and_invalid_metrics_are_nan(
    recording_factory, device
):
    data, _, _ = recording_factory()
    data = data.copy(deep=True)
    data.values[1] = 0
    options: RegistrationOptions = {
        "device": device,
        "batch_size": 2,
        "max_iterations": 3,
        "progress": False,
    }
    baseline = register(data, return_transforms=True, **options)
    seen = []

    def mutate(update):
        seen.append(
            (
                update.frame_indices.copy(),
                update.n_iterations.copy(),
                update.objective.copy(),
            )
        )
        update.frame_indices[:] = 999
        update.n_iterations[:] = 999
        update.objective[:] = np.nan

    reported = register(
        data,
        return_transforms=True,
        **options,
        callback=mutate,
        callback_interval=1,
    )
    for name in [
        "images/registered",
        "images/valid",
        *list_transform_variables(baseline),
    ]:
        assert_array_equal(reported[name].values, baseline[name].values)
    for frames, steps, metric in seen:
        assert not (frames == 999).any()
        if 1 in frames:
            assert np.isnan(metric[frames == 1]).all()
            assert (steps[frames == 1] == 0).all()


@pytest.mark.parametrize("interval", [0, -1, True, 1.5])
def test_callback_interval_validation(recording_factory, interval):
    data, _, _ = recording_factory()
    with pytest.raises(ValueError, match="callback_interval"):
        register(data, callback_interval=interval)


def test_callback_validation_and_errors_propagate(recording_factory):
    data, _, _ = recording_factory()
    before = data.values.copy()
    with pytest.raises(TypeError, match="callback"):
        register(data, callback=False)  # ty: ignore[invalid-argument-type] -- deliberate invalid-input coverage.

    def fail(_update):
        raise RuntimeError("metric display failed")

    with pytest.raises(RuntimeError, match="metric display failed"):
        register(data, callback=fail)
    assert_array_equal(data.values, before)


@pytest.mark.parametrize("transform", ["rigid", "syn"])
def test_get_images_returns_owned_initial_trial_pairs(
    recording_factory, device, transform
):
    data, _, _ = recording_factory()
    snapshots = []

    def collect(update):
        if (update.n_iterations == 0).all():
            snapshots.append((update.frame_indices.copy(), update.get_images()))

    register(
        data,
        transform=transform,
        batch_size=2,
        max_iterations=2,
        callback=collect,
        callback_interval=1,
        device=device,
        progress=False,
    )
    assert [frames.tolist() for frames, _ in snapshots] == [[0, 1], [2]]
    for frames, (fixed, moving, valid) in snapshots:
        assert valid.dtype == bool
        # Fitting conditions intensities per image, so step-zero images match the
        # unmoved frames up to a positive affine rescaling.
        for index, frame in enumerate(frames):
            assert (
                np.corrcoef(fixed[index].ravel(), data.values[0].ravel())[0, 1] > 0.9999
            )
            assert (
                np.corrcoef(moving[index].ravel(), data.values[frame].ravel())[0, 1]
                > 0.9999
            )
        # Planar fitting grids drop the singleton acquisition axis.
        assert valid.shape == moving.shape == fixed.shape
        assert moving.shape[0] == len(frames)
        fixed[:] = 0
        moving[:] = 0
