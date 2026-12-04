# Performance

Minimize whole-call runtime while passing the accuracy gates and fitting in
memory. [BENCHMARK.md](BENCHMARK.md) defines the protocol and commands for
**voxreg, FireANTs and ANTsPy**. Run registration and resampling serially in
fresh output directories; each matrix has 45 configurations.

Report five complete calls (first included), median [min–max], first-call time,
peak RAM/VRAM and accuracy. Timing, memory and accuracy use separate workers
with identical staged inputs. Pin voxreg/FireANTs batching across phases;
ANTsPy processes one frame at a time. Keep hosts, revisions and operations
separate. Failed accuracy gates cannot qualify as speed improvements.

Registration benchmarks use **200 fixed outer updates** on all backends (eager
registration v4; lazy v3). ANTs accuracy logs verify actual counts with a
convergence window larger than the budget; timing/memory omit verbose logging.
Production registration defaults are unchanged (100 updates).

Raw results cited below live in the benchmark host's local, unversioned
`artifacts/` directory; this file records their summaries.

## Current implementation

- Compact physical sampling maps, cached CPU queries and single-volume partitioning.
- Float32 SyN fitting images, NCC and working fields with native `grid_sample`.
- Float64 master geometry, linear parameters, final inversion and field export.
- Direct Jacobians for exact axis permutations/reversals; general oblique/sheared
  fallback and candidate rejection checks.
- Final sampling of original intensities with dtype preservation.
- Linear fitting batches drop stopped frames once at most half remain active;
  untransformed ROI samples are computed once per level.
- Dense SyN exports in bounded device chunks written into one host array.

See the [precision contract](DESIGN.md#precision-output-and-execution).

The separate [lazy streaming benchmark](BENCHMARK.md#lazy-streaming-benchmark)
measures verified cold-input read/compute/buffered-Zarr writes, with isolated
timing, memory and accuracy phases. Routine `--size-gib 1 4` sweeps hold the
128 MiB chunk and fitting/worker policy fixed to compare baseline/peak RAM.
GiB-scale inputs remain opt-in; oversized inputs are a separate stronger check.

## Mac CPU comparison

On 2026-11-24 we compared `d25645d` (before the twelve roadmap fixes) with
`051f60d` on the same arm64 Mac. Both revisions used Python 3.14.10, PyTorch
2.14.1 and four CPU threads. Times below are milliseconds per call, reported as
median [min–max] across five warm calls. All four workloads passed their accuracy
checks on both revisions. [Commands and workload details](BENCHMARK.md#quick-cpu-comparison-across-commits)

| Workload | Before (ms) | After (ms) | Change in median |
| --- | ---: | ---: | ---: |
| Rigid motion correction, four slices | 276 [269–287] | 290 [277–364] | +4.9% |
| SyN, small volume pair | 1,534 [1,431–1,682] | 1,507 [1,440–1,820] | −1.8% |
| Linear resampling, float32 volume | 25.45 [24.81–26.72] | 28.28 [26.59–30.90] | +11.1% |
| Linear resampling, int64 volume | 26.88 [26.26–29.47] | 46.58 [44.56–49.95] | +73.3% |

The registration timing ranges overlap. The clearest slowdown was fractional
linear resampling of int64 images. From the parent of `b177ca6` to that commit
alone, the median rose from 25.53 to 46.36 ms (+81.5%). That commit changed how
integer images are sampled to preserve precision. Both revisions produced the
expected rounded values and support mask on this fractional translation.

Repeating the comparison with two CPU threads gave +12.2% for float32
resampling and +71.9% for int64. Registration varied more. The two-thread
medians rose 9.9% for rigid and 15.4% for SyN, with overlapping timing ranges
for both models.

We also checked 3D SyN accuracy separately on the standard 80 × 150 × 80 grid
at `051f60d`. With one frame per batch and 200 updates per fit, the pair's
root-mean-square transform error was **0.2318 voxels**. The recording's first
frame stayed unchanged, and the next two frames measured **0.2036** and
**0.2180**. Each passed the existing 0.30-voxel limit. The full 100-frame
recording, CUDA, memory use and the other libraries were outside this Mac run;
the [fixed-200 Coruscant run](#coruscant-fixed-200-run) covers them.

### Linear resampling follow-up

We reran the same four workloads after optimizing CPU resampling. Each column
below compares a baseline with the working tree on the same Mac. Values are
medians of five calls in milliseconds. Both revisions passed every accuracy check
in each run.

| Workload | Before the roadmap fixes → optimized (4 threads) | Before the speed fix → optimized (2 threads) |
| --- | ---: | ---: |
| Rigid motion correction, four slices | 267.28 → 269.07 | 273.01 → 272.82 |
| SyN, small volume pair | 1,384.34 → 1,387.61 | 1,402.82 → 1,415.71 |
| Linear resampling, float32 | 24.55 → 7.05 | 31.54 → 9.60 |
| Linear resampling, int64 | 25.48 → 10.86 | 45.47 → 11.49 |

The four-thread baseline was `d25645d`. The two-thread baseline was `051f60d`,
which already included the precision fixes. Affine resampling now builds
coordinates from three short axis vectors. For the benchmark's one-axis shift,
integer interpolation reads only the two contributing neighbors. It still uses
voxel coordinates for exact rounding.

In a separate four-thread spot check, we timed int64 pulls that combined rotation
and translation. The median went from 25.85 to 22.07 ms for a matrix pull and
from 40.29 to 37.13 ms for a dense displacement field, comparing
`d25645d` with the optimized working tree.

For a three-axis fractional shift of an 80 × 150 × 80 int64 volume, a single
fresh process per version reached 403, 500 and 407 MiB of peak memory for the
matrix pull at `d25645d`, `051f60d` and the optimized working tree respectively.
The corresponding displacement-field runs reached 470, 565 and 447 MiB. These
whole-process readings include the Python environment and input data.

### CPU profile of a dense warp on 100 slices

At `9574708`, applying the existing benchmark's displacement field to 100
float32 slices (150 × 128, batches of 32, four Mac CPU threads) took 26.16 ms
in voxreg and 13.05 ms in the FireANTs CPU adapter. Both passed the SciPy
intensity check and matched its validity mask. These are medians of 14 warm
calls per backend. Alternating instrumented calls took 26.05 and 13.04 ms.

| Measured work | voxreg (ms) | FireANTs adapter (ms) |
| --- | ---: | ---: |
| Construct sampling positions | 7.73 | 8.99 |
| Build validity mask | 3.17 | 1.77 |
| Detect and restore exact voxel centers | 4.92 | — |
| Prepare sampler grid and image dtype | 4.01 | Included below |
| Interpolate | 1.81 | 1.59 |

Each row is a separate median. Whole-call totals also include setup, input
checks, copies and output assembly. The FireANTs interpolation measurement
includes casting its grid to float32. Voxreg samples with float64 coordinates.

In a separate experiment, forming all the x positions together, then y and z,
reduced the slice replay from 26.31 to 19.24 ms. The same change **slowed a
3D volume** (80 × 150 × 80) from 27.33 to 40.78 ms. These are medians of 12
paired warm calls per implementation. Both produced identical images and masks
on the two workloads. The measured opportunity is specific to planar CPU replay.

## Coruscant fixed-200 run

Run `coruscant-fixed200-20261112-182802` (i9-14900K, RTX 5070, eight CPU threads,
clean tree at `9107b0e`, protocol v4, 200 updates, five calls) passes **41/45**
registration and **45/45** resampling cases, plus all lazy cases. Every voxreg
case passes on CPU and CUDA, including 3D SyN pairs and the 100-frame 3D SyN
recording (worst 0.232 voxels). The four failures are FireANTs 3D SyN on CPU and
CUDA (0.304–0.362 voxels). ANTsPy passes every case.

| SyN workload | Backend | Median s | Peak RAM GiB | Peak VRAM GiB | Worst RMS (vox) |
| --- | --- | ---: | ---: | ---: | ---: |
| 2D+t, 100 frames | voxreg CUDA | 2.56 | 2.07 | 0.32 | 0.173 |
| | FireANTs CUDA | 2.21 | 2.22 | 0.17 | 0.218 |
| | voxreg CPU | 25.5 | 1.06 | | 0.170 |
| | ANTsPy | 97.7 | 0.27 | | 0.135 |
| 3D pair | voxreg CUDA | 1.94 | 1.95 | 0.64 | 0.232 |
| | FireANTs CUDA | 2.31 | 2.18 | 0.31 | 0.304 (fail) |
| | voxreg CPU | 44.6 | 1.41 | | 0.232 |
| | ANTsPy | 188 | 0.50 | | 0.183 |
| 3D+t, 100 frames | voxreg CUDA | 195 | 3.53 | 0.70 | 0.232 |
| | FireANTs CUDA | 229 | 3.20 | 0.34 | 0.304 (fail) |
| | voxreg CPU | 3,648 | 22.0 | | 0.232 |
| | ANTsPy | 18,562 | 1.22 | | 0.183 |

Planar CUDA SyN remains about 16% slower than FireANTs; volume CUDA SyN is faster
and passes where FireANTs fails. CPU 3D+t SyN peaks at 22 GiB, about twice
FireANTs, because the recording-wide float64 exports and fitting batches are
resident together. The earlier 100-update baseline (`052488f`, 37/45, with
voxreg 3D SyN at 0.306 voxels) is superseded.

## Lazy streaming

Lazy revision `2b1c787` (protocol v2, 64-frame 128 MiB tasks, fitting batches of
16, one 4 GiB worker, CUDA) completes fixed-policy 1/4 GiB sweeps. Times include
metadata/graph construction, cold reads, compute and one buffered output write;
cache handling is excluded.

| Operation | Input GiB | Median seconds | Peak process-tree RAM GiB | GPU allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| Rigid registration | 1 | 41.147 | 3.566 | 0.744 |
| Rigid registration | 4 | 164.921 | 3.966 | 0.744 |
| Known-map resampling | 1 | 1.765 | 2.319 | 0.676 |
| Known-map resampling | 4 | 6.753 | 2.376 | 0.676 |

Baseline process-tree RSS is about 1.45 GiB. Fourfold input growth costs
4.01x/3.83x runtime and 11.2%/2.5% more peak RAM for registration/resampling; GPU
allocation is unchanged. Brief registration worker pauses occur at 4 GiB and
resume. This supports bounded working-state scaling over the measured range, not
a universal or larger-than-RAM qualification.

## Known performance characteristics

- **Small isolated pairs on CUDA.** A single small 2D pair can be slower on CUDA
  than on CPU: an October 2026 profile of a 112×128 rigid pair took about 200 ms
  on CUDA versus 74 ms on CPU (8 threads), with about 209 microsecond-scale
  kernels per update and the GPU busy roughly 11% of the time. A static
  CUDA-graph replay of the optimizer was about 4.7× faster but is not
  implemented. `device="auto"` still selects CUDA; pass `device="cpu"` for
  isolated small pairs. Batching frames amortizes this overhead.
- **CPU thread scaling saturates.** 24 threads were slower than 8 on a 32-volume
  rigid control, dominated by large-tensor reductions.
- **`torch.compile` was rejected** for NCC and SyN: cold compilation took 10–37 s,
  parallel CUDA compilation was fragile, Dynamo hit specialization limits, and no
  whole-call gain was qualified.
- **SyN profile.** On 2026-11-11 (RTX 5080 Laptop, TF32 off, 100 updates), an
  instrumented planar CUDA call put about 833 ms in candidate updates (281 ms
  smoothing, 176 ms Jacobians), 364 ms in midpoint objectives and 274 ms in final
  inversions. The cost is launch and field-operation overhead, not NCC. Cached
  Gaussian kernels, paired inverse solves, paired Jacobian checks, cached support
  arithmetic, convolution-based local-NCC sums and reused inverse buffers each
  gave under 1% or changed trajectories, and were rejected. Removing Jacobian
  guards or double finalization is not an acceptable way to close the gap.
- **Dense transform export.** Forward and inverse SyN fields are evaluated in
  bounded chunks (see the [design](DESIGN.md#precision-output-and-execution)).
  On an RTX 5070, the ALD029 inverse (576×305×444, 1.74 GiB) previously ran out of
  memory; it now completes in 1.03 s with a 245 MiB peak, and a forward export
  of the same size in 0.70 s with 130 MiB. Time was flat for chunk targets of
  32–256 MiB, so chunk size is not public. Small exports run as one chunk. On a
  32-thread CPU, chunking costs about 20% over one unchunked pass.
- **Finished frames.** One active linear frame batched with seven frames that
  failed at once runs as fast as the frame alone (0.72 s versus 4.40 s before
  batch compaction, 48×56×64 CPU volume, 60 updates). Releasing the final trial's
  autograd graph before SyN finalization cut a 64³×4 CUDA pyramid peak from 702
  to 501 MiB.

## Next measurements

Rerun the fixed-200 matrix at the current revision, since local NCC centering,
batch compaction and nearest-tie handling changed float32 trajectories at roundoff
level. Reduce CPU 3D+t SyN peak memory and the planar CUDA SyN gap with
controlled diagnostics, retaining changes only when repeated measurements improve
runtime without weakening accuracy, support or precision. Rerun affected workloads after changes rather than repeating the
completed matrices without a new question.
ANTsPy uses its Python API and retains its own optimizer, with metric-convergence
stopping disabled for the fixed-work benchmark. Matching outer iteration counts
does not establish algorithmic equivalence or equal inner inversion work.
