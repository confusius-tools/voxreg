"""Shared synthetic inputs and reference loader for inverse-export checks."""

import importlib.util
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from voxeldata import create_voxeldata

from voxreg.fields import make_field_grid

HERE = Path(__file__).parent


REFERENCE_REVISION = "567a938a0f7828f01e58b9c22e19e3691e39b5cb"
"""voxreg revision whose unchunked inverse export is the reference."""


def load_reference():
    """Load the pre-change syn module from git under a private name."""
    path = Path(tempfile.mkdtemp()) / "syn_reference.py"
    path.write_text(
        subprocess.run(
            ["git", "show", f"{REFERENCE_REVISION}:src/voxreg/syn.py"],
            cwd=HERE,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    spec = importlib.util.spec_from_file_location("syn_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_volume(shape, spacing, angles, origin, frames=1):
    """Create an oblique (time, k, j, i) VoxelData recording of zeros."""
    direction = Rotation.from_euler("zyx", angles, degrees=True).as_matrix()
    return create_voxeldata(
        np.zeros((frames, *shape), dtype=np.float32),
        dims=("time", "k", "j", "i"),
        spacing=spacing,
        origin=origin,
        direction=direction,
        dt=1.0,
    )


def make_case(
    fixed_shape,
    moving_shape,
    *,
    batch,
    planar=False,
    device="cuda",
    seed=0,
    fixed_spacing=None,
    moving_spacing=None,
    amplitude=0.05,
):
    """Return residual, grid, matrices, fixed, moving for a nonidentity export."""
    rng = np.random.default_rng(seed)
    if planar:
        fixed_shape = (1, *fixed_shape)
        moving_shape = (1, *moving_shape)
    fixed_spacing = fixed_spacing or (0.1, 0.11, 0.09)
    moving_spacing = moving_spacing or (0.12, 0.1, 0.095)
    fixed_angles = (0, 0, 0) if planar else (7, -4, 3)
    moving_angles = (0, 0, 0) if planar else (-5, 6, 2)
    fixed = make_volume(fixed_shape, fixed_spacing, fixed_angles, (1.0, -2.0, 0.5))
    moving = make_volume(
        moving_shape, moving_spacing, moving_angles, (0.6, -1.7, 0.9), frames=batch
    )
    fixed = fixed.isel(time=0)
    grid = make_field_grid(fixed, device=device)
    components = len(grid.shape)
    # Smooth low-frequency residual so sampling exercises interpolation.
    coarse = torch.tensor(
        rng.normal(size=(batch, components, *[4] * components)) * amplitude,
        device=device,
    )
    residual = torch.nn.functional.interpolate(
        coarse,
        size=grid.shape,
        mode="bilinear" if components == 2 else "trilinear",
        align_corners=True,
    ).contiguous()
    residual = residual.masked_fill(grid.boundary, 0)
    matrices = np.repeat(np.eye(4)[None], batch, axis=0)
    for b in range(batch):
        if planar:
            # Planes keep in-plane rigid-plus-shear seeds.
            a = np.eye(3)
            a[1:, 1:] = Rotation.from_euler("z", 3 + b, degrees=True).as_matrix()[
                :2, :2
            ] @ np.array([[1.03, 0.02], [-0.01, 0.97]])
        else:
            a = Rotation.from_euler(
                "zyx", (4 + b, -3, 2), degrees=True
            ).as_matrix() @ np.array(
                [[1.04, 0.03, 0.0], [0.01, 0.97, -0.02], [0.0, 0.02, 1.02]]
            )
        matrices[b, :3, :3] = a
        matrices[b, :3, 3] = rng.normal(scale=0.2, size=3)
        if planar:
            matrices[b, 0, 3] = 0
    return residual, grid, matrices, fixed, moving
