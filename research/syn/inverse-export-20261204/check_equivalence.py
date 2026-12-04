"""Compare chunked inverse export with the pre-change implementation on CUDA."""

import json

import numpy as np
import torch
from harness import load_reference, make_case

from voxreg import syn

reference = load_reference()
cases = [
    # name, fixed shape, moving shape, batch, planar, forced chunk bytes
    ("3d-b1-single", (20, 24, 18), (22, 17, 25), 1, False, None),
    ("3d-b3-single", (20, 24, 18), (22, 17, 25), 3, False, None),
    ("3d-b3-chunks", (20, 24, 18), (22, 17, 25), 3, False, 240 * 3 * 37),
    ("3d-b2-tiny-chunks", (12, 10, 14), (9, 13, 11), 2, False, 240 * 2 * 7),
    ("3d-b2-one-voxel", (8, 9, 7), (5, 6, 4), 2, False, 1),
    ("2d-b1-single", (40, 36), (33, 47), 1, True, None),
    ("2d-b4-chunks", (40, 36), (33, 47), 4, True, 240 * 4 * 101),
]
default_bytes = syn._EXPORT_CHUNK_BYTES


def export_reference(kind, residual, grid, matrices, fixed, moving):
    """Return the unchunked export at the reference revision on the host."""
    if kind == "forward":
        field = reference._build_world_field(residual, grid, matrices, fixed)
    else:
        field = reference._build_inverse_world_field(
            residual, grid, matrices, fixed, moving
        )
    return field.cpu().numpy()


def export_chunked(kind, residual, grid, matrices, fixed, moving):
    """Return the chunked export written into a host array."""
    if kind == "forward":
        return syn._build_world_field(residual, grid, matrices, fixed)
    return syn._build_inverse_world_field(residual, grid, matrices, fixed, moving)


report = []
for kind in ("inverse", "forward"):
    for name, fixed_shape, moving_shape, batch, planar, chunk_bytes in cases:
        residual, grid, matrices, fixed, moving = make_case(
            fixed_shape, moving_shape, batch=batch, planar=planar
        )
        arguments = (grid, matrices, fixed, moving)
        expected = export_reference(kind, residual, *arguments)
        without_residual = export_reference(
            kind, torch.zeros_like(residual), *arguments
        )
        syn._EXPORT_CHUNK_BYTES = chunk_bytes or default_bytes
        step = syn._select_export_step(batch)
        actual = export_chunked(kind, residual, *arguments)
        syn._EXPORT_CHUNK_BYTES = default_bytes
        count = int(np.prod(expected.shape[2:]))
        difference = np.abs(actual - expected)
        report.append(
            {
                "export": kind,
                "case": name,
                "output_shape": list(actual.shape),
                "chunks": -(-count // step),
                "max_abs_diff_mm": float(difference.max()),
                "bitwise_equal": bool(np.array_equal(actual, expected)),
                "max_affine_part_mm": float(np.abs(without_residual).max()),
                "max_residual_part_mm": float(
                    np.abs(expected - without_residual).max()
                ),
                "residual_nonzero_fraction": float(
                    (np.abs(expected - without_residual) > 1e-6).mean()
                ),
            }
        )
        assert actual.dtype == np.float64
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
print(json.dumps(report, indent=1))
