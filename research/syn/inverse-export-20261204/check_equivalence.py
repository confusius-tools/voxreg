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
default_bytes = syn._INVERSE_EXPORT_CHUNK_BYTES
report = []
for name, fixed_shape, moving_shape, batch, planar, chunk_bytes in cases:
    residual, grid, matrices, fixed, moving = make_case(
        fixed_shape, moving_shape, batch=batch, planar=planar
    )
    expected = (
        reference._build_inverse_world_field(residual, grid, matrices, fixed, moving)
        .cpu()
        .numpy()
    )
    without_residual = (
        reference._build_inverse_world_field(
            torch.zeros_like(residual), grid, matrices, fixed, moving
        )
        .cpu()
        .numpy()
    )
    syn._INVERSE_EXPORT_CHUNK_BYTES = chunk_bytes or default_bytes
    step = max(
        1,
        syn._INVERSE_EXPORT_CHUNK_BYTES
        // (syn._INVERSE_EXPORT_BYTES_PER_POINT * batch),
    )
    actual = syn._build_inverse_world_field(residual, grid, matrices, fixed, moving)
    syn._INVERSE_EXPORT_CHUNK_BYTES = default_bytes
    count = int(np.prod(expected.shape[2:]))
    difference = np.abs(actual - expected)
    report.append(
        {
            "case": name,
            "output_shape": list(actual.shape),
            "chunks": -(-count // step),
            "max_abs_diff_mm": float(difference.max()),
            "bitwise_equal": bool(np.array_equal(actual, expected)),
            "max_affine_part_mm": float(np.abs(without_residual).max()),
            "max_residual_part_mm": float(np.abs(expected - without_residual).max()),
            "residual_nonzero_fraction": float(
                (np.abs(expected - without_residual) > 1e-6).mean()
            ),
        }
    )
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
print(json.dumps(report, indent=1))
