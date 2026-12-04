"""Benchmark inverse-export time and peak CUDA memory, separate from fitting.

Usage: python bench.py OUTPUT.json [--sweep | --forward]
"""

import gc
import json
import sys
from time import perf_counter

import numpy as np
import torch
from harness import load_reference, make_case

from voxreg import syn

reference = load_reference()
WARMUPS, REPEATS = 2, 5


def measure(function, repeats=REPEATS, warmups=WARMUPS):
    """Return median seconds and peak allocated bytes above the pre-call level."""
    for _ in range(warmups):
        function()
    torch.cuda.synchronize()
    times, peaks = [], []
    for _ in range(repeats):
        gc.collect()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result = function()
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
        peaks.append(torch.cuda.max_memory_allocated() - base)
        del result
    return {
        "median_s": float(np.median(times)),
        "min_s": float(np.min(times)),
        "max_s": float(np.max(times)),
        "peak_export_bytes": int(max(peaks)),
    }


def run_reference(case):
    """Pre-change path: full device field, then a host copy."""
    return reference._build_inverse_world_field(*case).cpu().numpy()


def run_new(case, out=None):
    """Chunked path writing into a host array."""
    return syn._build_inverse_world_field(*case, out=out)


def bench_case(name, fixed_shape, moving_shape, batch, planar, spacing, reps):
    case = make_case(
        fixed_shape,
        moving_shape,
        batch=batch,
        planar=planar,
        fixed_spacing=spacing,
        moving_spacing=spacing,
    )
    voxels = int(np.prod(moving_shape))
    row = {
        "case": name,
        "fixed_shape": fixed_shape,
        "moving_shape": moving_shape,
        "batch": batch,
        "output_gib": batch * 3 * voxels * 8 / 2**30,
        "residual_gib": case[0].numel() * 8 / 2**30,
    }
    try:
        row["reference"] = measure(lambda: run_reference(case), repeats=reps)
    except torch.OutOfMemoryError as error:
        row["reference"] = {"error": "OutOfMemoryError", "message": str(error)[:200]}
    gc.collect()
    torch.cuda.empty_cache()
    out = np.empty((batch, 3, *moving_shape))
    row["chunked_preallocated"] = measure(lambda: run_new(case, out), repeats=reps)
    row["chunked_allocating"] = measure(lambda: run_new(case), repeats=reps)
    row["bytes_per_point_reference"] = (
        row["reference"].get("peak_export_bytes", np.nan) / (voxels * batch)
        if "peak_export_bytes" in row["reference"]
        else None
    )
    case = out = None  # Release device and host buffers before the next case.
    gc.collect()
    torch.cuda.empty_cache()
    return row


def bench_forward_case(name, fixed_shape, batch, planar, spacing, reps):
    """Benchmark the forward export, whose output lies on the fixed grid."""
    case = make_case(
        fixed_shape,
        fixed_shape,
        batch=batch,
        planar=planar,
        fixed_spacing=spacing,
        moving_spacing=spacing,
    )
    residual, grid, matrices, fixed, _ = case
    arguments = (residual, grid, matrices, fixed)
    row = {
        "case": name,
        "fixed_shape": fixed_shape,
        "batch": batch,
        "output_gib": batch * 3 * int(np.prod(fixed_shape)) * 8 / 2**30,
        "residual_gib": residual.numel() * 8 / 2**30,
    }
    try:
        row["reference"] = measure(
            lambda: reference._build_world_field(*arguments).cpu().numpy(),
            repeats=reps,
        )
    except torch.OutOfMemoryError as error:
        row["reference"] = {"error": "OutOfMemoryError", "message": str(error)[:200]}
    gc.collect()
    torch.cuda.empty_cache()
    out = np.empty((batch, 3, *fixed_shape))
    row["chunked_preallocated"] = measure(
        lambda: syn._build_world_field(*arguments, out=out), repeats=reps
    )
    case = arguments = residual = out = None  # Release buffers before the next case.
    gc.collect()
    torch.cuda.empty_cache()
    return row


def sweep(name, fixed_shape, moving_shape, batch, spacing):
    """Time and memory against the internal chunk target."""
    case = make_case(
        fixed_shape,
        moving_shape,
        batch=batch,
        fixed_spacing=spacing,
        moving_spacing=spacing,
    )
    out = np.empty((batch, 3, *moving_shape))
    rows = []
    default = syn._EXPORT_CHUNK_BYTES
    for mib in (32, 64, 128, 256, 512, 1024, 2048):
        syn._EXPORT_CHUNK_BYTES = mib * 2**20
        result = measure(lambda: run_new(case, out), repeats=3, warmups=1)
        rows.append({"case": name, "target_mib": mib, **result})
        print(rows[-1], flush=True)
    syn._EXPORT_CHUNK_BYTES = default
    return rows


if __name__ == "__main__":
    output = sys.argv[1]
    ald = (576, 305, 444)
    um25 = (0.025, 0.025, 0.025)
    results = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "chunk_target_bytes": syn._EXPORT_CHUNK_BYTES,
        "bytes_per_point_constant": syn._EXPORT_BYTES_PER_POINT,
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "cases": [],
    }
    if "--forward" in sys.argv:
        specs = [
            ("2d-small-b1", (64, 64), 1, True, None, REPEATS),
            ("2d-fusi-b64", (128, 128), 64, True, None, REPEATS),
            ("3d-small-b1", (32, 32, 32), 1, False, None, REPEATS),
            ("3d-small-b8", (32, 32, 32), 8, False, None, REPEATS),
            ("3d-medium-b1", (96, 96, 96), 1, False, None, REPEATS),
            ("3d-medium-b4", (96, 96, 96), 4, False, None, REPEATS),
            ("3d-ald029-sized-fixed", ald, 1, False, um25, 3),
        ]
        for spec in specs:
            row = bench_forward_case(*spec)
            print(json.dumps(row), flush=True)
            results["cases"].append(row)
    elif "--sweep" in sys.argv:
        results["sweep"] = sweep("ald029-like", (288, 152, 222), ald, 1, um25)
    else:
        specs = [
            ("2d-small-b1", (64, 64), (64, 64), 1, True, None, REPEATS),
            ("2d-fusi-b64", (128, 128), (128, 128), 64, True, None, REPEATS),
            ("3d-small-b1", (32, 32, 32), (32, 32, 32), 1, False, None, REPEATS),
            ("3d-small-b8", (32, 32, 32), (32, 32, 32), 8, False, None, REPEATS),
            ("3d-medium-b1", (96, 96, 96), (96, 96, 96), 1, False, None, REPEATS),
            ("3d-medium-b4", (96, 96, 96), (96, 96, 96), 4, False, None, REPEATS),
            ("3d-ald029-moving", (288, 152, 222), ald, 1, False, um25, 3),
            ("3d-ald029-both-full", ald, ald, 1, False, um25, 3),
        ]
        for spec in specs:
            row = bench_case(*spec)
            print(json.dumps(row), flush=True)
            results["cases"].append(row)
    with open(output, "w") as handle:
        json.dump(results, handle, indent=1)
