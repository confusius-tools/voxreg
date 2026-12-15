---
hide:
    - navigation
    - toc
---

<!-- Suppress the auto-injected page-title h1 from Zensical's content template.
     Visually hidden (not display:none) so screen readers still see the h1. -->
<h1 class="sr-only">voxreg</h1>

<div class="hero-banner" markdown>

<p class="hero-title">vox<span class="hero-accent">reg</span></p>

<p class="hero-tagline">Batched physical-space image registration with PyTorch and VoxelData arrays.</p>

<div class="hero-badges" markdown="span">
[![PyPI version](https://img.shields.io/pypi/v/voxreg?style=flat-square&color=d93a54&label=PyPI)](https://pypi.org/project/voxreg/){ target="_blank" rel="noopener noreferrer" }
[![Python versions](https://img.shields.io/pypi/pyversions/voxreg?style=flat-square&color=0099e5&logo=python&logoColor=white)](https://pypi.org/project/voxreg/){ target="_blank" rel="noopener noreferrer" }
[![License](https://img.shields.io/github/license/confusius-tools/voxreg?style=flat-square&color=3ad9a4)](https://github.com/confusius-tools/voxreg/blob/main/LICENSE){ target="_blank" rel="noopener noreferrer" }
[![ConfUSIus preprint DOI](https://img.shields.io/badge/DOI-10.64898%2F2026.10.27.762250-8b7ff7?style=flat-square)](https://doi.org/10.64898/2026.10.27.762250){ target="_blank" rel="noopener noreferrer" }
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?style=flat-square&logo=discord&logoColor=white)](https://discord.gg/mZd87tgmy2){ target="_blank" rel="noopener noreferrer" }
</div>

</div>

!!! warning "Research Prototype"
    voxreg is a **research prototype** and anatomical registration quality is not yet
    validated. APIs may change without notice. Join us on
    [Discord](https://discord.gg/mZd87tgmy2) or open an [issue on
    GitHub](https://github.com/confusius-tools/voxreg/issues) for questions and feature
    requests.

## :lucide-download: Installation

Requires Python 3.12–3.14.

```bash
pip install voxreg
```

CUDA requires a compatible GPU and PyTorch installation.

## :lucide-zap: Quick Start

```python
import voxeldata as vd
import voxreg

recording = vd.load_array("recording.zarr", chunks={})
result = voxreg.register(recording)

corrected = result["images/registered"]
valid = result["images/valid"]
print(result["diagnostics"])
vd.save(result, "registration.zarr")
```

For a recording, the first frame is the default reference and is preserved exactly.
For a single image pair, pass `voxreg.register(moving, fixed)`. Inputs follow the
[VoxelData](https://confusius.tools/voxeldata/) model, and transforms use world
z/y/x coordinates in mm.

## :lucide-rocket: Features

<div class="grid cards" markdown>

-   [:lucide-layers:{ .lg .middle } **Staged Registration**](api/registration.md)

    ---

    Translation, rigid, affine, symmetric nonlinear (SyN) and B-spline stages,
    with multi-resolution fitting and per-stage overrides.

-   [:lucide-film:{ .lg .middle } **Motion Correction**](api/registration.md)

    ---

    Register every frame of a recording to a reference in batches, on CPU or CUDA.

-   [:lucide-grid-3x3:{ .lg .middle } **Resampling**](api/resampling.md)

    ---

    Apply affine, displacement-field, B-spline or composite transforms to images
    and labelled maps, keeping original intensities and dtype.

-   [:lucide-hard-drive:{ .lg .middle } **Lazy Recordings**](api/lazy.md)

    ---

    Register and resample Dask-backed recordings larger than memory, writing
    results incrementally.

</div>
