# Roadmap

Open work only; completed items live in the Git history. Work one item at a time,
then stop for review and a separate commit.

- **Rerun the benchmark matrix.** The fixed-200 run at `9107b0e` passes every
  voxreg case, including 3D SyN on CPU and CUDA. Rerun it at the current revision:
  Mattes MI replaced Gaussian MI, SyN export and finished-frame work changed, and
  the NCC fixes changed float32 trajectories at roundoff level. Update the memory
  and speed items below from the new results. [Latest results](PERFORMANCE.md#coruscant-fixed-200-run)
- **CPU 3D+t SyN memory.** The 100-frame CPU recording peaks at 22 GiB, about
  twice FireANTs. Measure how much comes from resident float64 exports versus
  fitting batches before changing either.
- **Planar CUDA SyN speed.** voxreg remains about 16% slower than FireANTs on the
  100-frame planar recording. Profiling points at launch and field-operation
  overhead rather than the metric. [Known characteristics](PERFORMANCE.md#known-performance-characteristics)
- **Lazy SyN and memory scaling.** Extend the cold-input lazy benchmark to SyN,
  keeping input chunks and fitting batches fixed.
- **Anatomical accuracy.** Build image-pair, recording and atlas cases on their
  native grids, set quality limits for each workflow, then measure how intensity
  preprocessing, mutual information and coarse-to-fine fitting affect accuracy and
  runtime. [Real-data evidence and limits](VALIDATION.md#real-data-comparisons-historical)
- **B-spline registration.** Add a free-form B-spline stage and a `BSpline`
  transform type next to `Affine`, `DisplacementField` and `Composite`, so
  ConfUSIus can drop SimpleITK. SimpleITK remains a dev-only reference for
  transform evaluation tests.
- **Nonlinear initial transforms.** `initial_transform` accepts affines and
  all-affine composites, folded into the sampling geometry, as in FireANTs. ITK
  and ANTs also hold a nonlinear transform fixed in front of the fit. Supporting
  that means evaluating it, with its chain-rule gradient, at the trial points of
  every iteration in each sampler and lazy path. Worth it once chained nonlinear
  refinement (for example SyN, then B-spline) has a real workflow.
