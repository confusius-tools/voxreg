"""Recheck small forward exports with 50 timed repeats per measurement."""

import bench
import numpy as np
from harness import make_case

from voxreg import syn


def recheck(shape, batch):
    """Print reference and chunked forward-export timings twice."""
    residual, grid, matrices, fixed, _ = make_case(shape, shape, batch=batch)
    arguments = (residual, grid, matrices, fixed)
    out = np.empty((batch, 3, *shape))
    for trial in range(2):
        old = bench.measure(
            lambda: bench.reference._build_world_field(*arguments).cpu().numpy(),
            repeats=50,
            warmups=5,
        )
        new = bench.measure(
            lambda: syn._build_world_field(*arguments, out=out),
            repeats=50,
            warmups=5,
        )
        print(
            f"{shape} batch {batch} trial {trial}: "
            f"reference {old['median_s']:.4f} s (min {old['min_s']:.4f}), "
            f"chunked {new['median_s']:.4f} s (min {new['min_s']:.4f})"
        )


if __name__ == "__main__":
    for shape, batch in (((32, 32, 32), 8), ((96, 96, 96), 4), ((96, 96, 96), 1)):
        recheck(shape, batch)
