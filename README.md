[![PyPI version](https://img.shields.io/pypi/v/voxreg?style=flat-square&color=d93a54&label=PyPI)](https://pypi.org/project/voxreg/)
[![Python versions](https://img.shields.io/pypi/pyversions/voxreg?style=flat-square&color=0099e5&logo=python&logoColor=white)](https://pypi.org/project/voxreg/)
[![License](https://img.shields.io/github/license/confusius-tools/voxreg?style=flat-square&color=3ad9a4)](https://github.com/confusius-tools/voxreg/blob/main/LICENSE)
[![ConfUSIus preprint DOI](https://img.shields.io/badge/DOI-10.64898%2F2026.10.27.762250-8b7ff7?style=flat-square)](https://doi.org/10.64898/2026.10.27.762250)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?style=flat-square&logo=discord&logoColor=white)](https://discord.gg/mZd87tgmy2)

# voxreg

> [!NOTE]
> voxreg is in **alpha**: APIs may still change, and anatomical registration quality is
> not yet validated.

Batched physical-space image registration with [PyTorch](https://pytorch.org) and
[VoxelData](https://github.com/confusius-tools/voxeldata) arrays.

- Translation, rigid, affine, symmetric nonlinear (SyN) and cubic B-spline registration.
- Single image pairs or motion correction of recordings, on CPU or CUDA.
- Fixed and moving images on different grids, with original intensities and dtype
  retained.
- Dask recordings processed in bounded time chunks.

## Installation

```bash
uv add voxreg
```

Requires Python 3.12–3.14. CUDA requires a compatible GPU and PyTorch build.

## Quick Start

```python
import voxeldata as vd
import voxreg

recording = vd.load_array("recording.zarr", chunks={})
result = voxreg.register(recording)  # Rigid, to the first frame.

corrected = result["images/registered"]
print(result["diagnostics"])
vd.save(result, "registration.zarr")
```

For an image pair, pass the fixed image, and request the transforms to apply them to
other data in the same space as the moving image:

```python
result = voxreg.register(
    moving, fixed, transform=("rigid", "affine", "syn"), return_transforms=True
)
resampled, valid = voxreg.resample(other, fixed, result.vr.forward)
```

Transforms map fixed to moving world points, in z/y/x order and mm. CUDA is used when
available; pass `device="cpu"` to disable it.

See the [documentation](https://confusius.tools/voxreg/latest) for the API reference.

## Relationship to ConfUSIus

voxreg is developed alongside [ConfUSIus](https://github.com/confusius-tools/confusius),
a functional ultrasound imaging toolkit. If you use voxreg in your research, please cite
the [ConfUSIus preprint](https://doi.org/10.64898/2026.10.27.762250).

## Development

```bash
uv sync            # Install dependencies.
just test          # Run tests.
just pre-commit    # Run linting, formatting, type and docstring checks.
just docs          # Build the documentation.
```

[DESIGN.md](DESIGN.md) records conventions, design decisions and known limits, and
[benchmarks/README.md](benchmarks/README.md) the benchmark protocol and results.

## License

BSD-3-Clause. See `LICENSE`.
