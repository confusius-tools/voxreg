# Roadmap

Open work only; completed items live in the Git history. Work one item at a time,
then stop for review and a separate commit.

- **Rerun the benchmark matrix.** Results date from `9107b0e`; float32 roundoff,
  Mattes MI, SyN export and finished-frame changes have landed since. A Coruscant
  run of the SyN cases and the lazy rigid, SyN and resampling sweeps is in progress. Update the items below
  from it. [Latest results](PERFORMANCE.md#coruscant-fixed-200-run)
- **Step size for large offsets.** With the default `learning_rate=0.1`, Adam
  moves about 0.1 voxel per update, so the ConfUSIus pair's 8.5-voxel offset
  needs about 135 updates and stops short at the 100-update default.
  [Evidence](VALIDATION.md#real-data-comparisons)
- **CPU 3D+t SyN memory.** The 100-frame CPU recording peaks at 22 GiB, about
  twice FireANTs. Measure how much comes from resident float64 exports versus
  fitting batches before changing either.
- **Planar CUDA SyN speed.** voxreg remains about 16% slower than FireANTs on the
  100-frame planar recording. Profiling points at launch and field-operation
  overhead rather than the metric. [Known characteristics](PERFORMANCE.md#known-characteristics)
- **Anatomical accuracy.** Build image-pair, recording and atlas cases on their
  native grids, set quality limits for each workflow, then measure how intensity
  preprocessing, mutual information and coarse-to-fine fitting affect accuracy and
  runtime. [Real-data evidence and limits](VALIDATION.md#real-data-comparisons)
- **B-spline benchmark and ConfUSIus switch.** Add B-spline rows to the
  resident benchmark matrix, with SimpleITK's B-spline registration as the
  comparison, then replace ConfUSIus's SimpleITK calls with `transform="bspline"`.
- **Nonlinear initial transforms.** `initial_transform` accepts affines and
  all-affine composites, folded into the sampling geometry, as in FireANTs. ITK
  and ANTs also hold a nonlinear transform fixed in front of the fit. Supporting
  that means evaluating it, with its chain-rule gradient, at the trial points of
  every iteration in each sampler and lazy path. Worth it once chained nonlinear
  refinement (for example SyN, then B-spline) has a real workflow.
