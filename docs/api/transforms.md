---
icon: lucide/waypoints
---

# Transforms

## Registration Transforms

With `return_transforms=True`, `result.vr.forward` maps fixed world points to
moving world points (**z/y/x, mm**), and `result.vr.inverse` the reverse:

| Model | `forward` | `inverse` |
| --- | --- | --- |
| Linear | `Affine(A)`: `moving = A @ fixed` | `Affine(A⁻¹)` |
| SyN | `Composite((Affine(A), DisplacementField(u)))`: `p ↦ A(p + u(p))` | `Composite((DisplacementField(v), Affine(A⁻¹)))` |
| B-spline | `Composite((Affine(A), BSpline(c)))` | Same form as SyN |

Composites list members in ITK order, last applied first. Residual fields and
B-spline lattices live on the fixed grid. Fields have dimensions
`([time,] world_component, k, j, i)`. `vd.save` and `vd.load_tree` round-trip
the transforms, and `voxreg.sample_displacement(transform, grid)` evaluates any
of them as one dense field.

Apply transforms without fitting with `voxreg.resample`:

```python
result = voxreg.register(moving, fixed, return_transforms=True)
resampled, valid = voxreg.resample(moving, fixed, result.vr.forward)
reverse, reverse_valid = voxreg.resample(fixed, moving, result.vr.inverse)
```

::: voxreg.Transform

::: voxreg.Affine

::: voxreg.DisplacementField

::: voxreg.BSpline

::: voxreg.Composite
