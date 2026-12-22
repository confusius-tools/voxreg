---
icon: lucide/layers
---

# Registration

## Result Tree

`register` returns an `xarray.DataTree`:

```text
/
├── images       registered, valid (VoxelData on the fixed grid)
├── diagnostics  per-frame fit and execution diagnostics
├── forward      fixed→moving transform (with return_transforms=True)
├── inverse      moving→fixed transform (with return_transforms=True)
└── stages       0, 1, ... per-stage diagnostics (pipelines only)
```

`valid` marks output samples supported by the moving image; outside samples hold
the frame's minimum. Outputs keep the moving dtype and time labels. Read a node's
Dataset with `result["diagnostics"].to_dataset()`.

## Stages and Pyramids

Pass a sequence to run a pipeline. Shared arguments apply to every stage, and
`Stage` overrides options for one stage:

```python
result = voxreg.register(
    moving, fixed,
    transform=("rigid", "affine", voxreg.Stage("syn", max_iterations=(50, 25))),
    shrink_factors=(2, 1),
    smoothing_sigmas=(0.1, 0.0),  # Gaussian standard deviations in mm
    max_iterations=(100, 50),
)
```

Stages follow translation → rigid → affine → SyN or B-spline, skipping models as
needed; the nonlinear model must be last. Each stage starts from the previous
complete transform and fits the original images. A frame that fails keeps its
best valid transform and skips later stages. `result["stages/0"]`, ... hold each
stage's diagnostics; `result["diagnostics"]` summarizes the final stage.

Every model accepts a coarse→fine pyramid: `shrink_factors` are nonincreasing
integers and `smoothing_sigmas` Gaussian standard deviations in mm, one per level.
`max_iterations` can be one value or one per level. Choose sigmas for your voxel
spacing; there is no preset. Output is always resampled on the original fixed
grid. Per-level counts, statuses and objectives are in the diagnostics; objectives
from different levels or stages are not comparable.

::: voxreg.register

::: voxreg.Stage

::: voxreg.RegistrationUpdate
