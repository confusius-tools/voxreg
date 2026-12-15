# Performance

Goal: minimal whole-call runtime that passes the accuracy gates and fits in
memory. [BENCHMARK.md](BENCHMARK.md) defines the protocol; a failed accuracy
gate never counts as a speedup. Raw results live in the benchmark host's
unversioned `artifacts/` directory; this file records their summaries.

## Coruscant fixed-200 run

Run `coruscant-fixed200-20261112-182802` (i9-14900K, RTX 5070, eight threads,
`9107b0e`, protocol v4, 200 updates, five calls) passes **41/45** registration
and **45/45** resampling cases, plus all lazy cases. Every voxreg case passes; the
four failures are FireANTs 3D SyN on CPU and CUDA (0.304–0.362 voxels). ANTsPy
passes every case.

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

Planar CUDA SyN is about 16% slower than FireANTs; volume CUDA SyN is faster and
passes where FireANTs fails. CPU 3D+t SyN peaks at 22 GiB, about twice FireANTs,
because recording-wide float64 exports and fitting batches are resident together.

## Lazy streaming

Revision `2b1c787` (lazy protocol v2, 64-frame 128 MiB tasks, fitting batches of
16, one 4 GiB worker, CUDA). Times include graph construction, cold reads,
compute and one buffered write.

| Operation | Input GiB | Median s | Peak RAM GiB | GPU allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| Rigid registration | 1 | 41.1 | 3.57 | 0.744 |
| Rigid registration | 4 | 164.9 | 3.97 | 0.744 |
| Known-map resampling | 1 | 1.77 | 2.32 | 0.676 |
| Known-map resampling | 4 | 6.75 | 2.38 | 0.676 |

Baseline RSS is about 1.45 GiB. Four times the input costs 4.0×/3.8× runtime and
11%/2.5% more peak RAM for registration/resampling, with unchanged GPU memory:
bounded working state over this range, not a larger-than-RAM qualification.

## B-spline versus SyN

December 2026, RTX 5080 Laptop and Core Ultra 9 275HX, 200 updates without early
stopping, default SyN, B-spline mesh 6 for the slice pair and 10 otherwise, best
of repeated calls:

| Workload | SyN CUDA | B-spline CUDA | SyN CPU | B-spline CPU |
| --- | ---: | ---: | ---: | ---: |
| ConfUSIus slice pair, 112 × 128 | 0.66 s | 0.43 s | 0.93 s | 0.32 s |
| Synthetic 2D+t, 100 frames | 3.49 s | 1.79 s | 38.9 s | 6.4 s |
| Synthetic 3D pair, 80 × 150 × 80 | 2.77 s | 0.76 s | 72 s | 17 s |

On the ConfUSIus example with its own settings, SimpleITK's B-spline took 7.4 s
against 0.18 s for voxreg on CPU ([details](VALIDATION.md#real-data-comparisons)).

## Mac CPU comparisons

On 2026-11-24, `d25645d` and `051f60d` on one arm64 Mac (four threads, medians
of five warm calls, all accuracy checks passing):

| Workload | Before (ms) | After (ms) | Change |
| --- | ---: | ---: | ---: |
| Rigid motion correction, four slices | 276 | 290 | +4.9% |
| SyN, small volume pair | 1,534 | 1,507 | −1.8% |
| Linear resampling, float32 volume | 25.45 | 28.28 | +11.1% |
| Linear resampling, int64 volume | 26.88 | 46.58 | +73.3% |

The int64 slowdown came from `b177ca6`, which made integer sampling exact.
Building affine coordinates from three axis vectors and reading only contributing
neighbours then brought float32 resampling to 7.05 ms and int64 to 10.86 ms.

Applying a dense field to 100 float32 slices at `9574708` took 26.2 ms in voxreg
and 13.1 ms in the FireANTs CPU adapter, mostly in building positions (7.7 ms),
validity masks (3.2 ms) and restoring exact voxel centres (4.9 ms); interpolation
itself took 1.8 ms. Forming all x positions together, then y and z, cut the slice
replay to 19.2 ms but slowed an 80 × 150 × 80 volume from 27.3 to 40.8 ms, so it
was not adopted.

## Known characteristics

- **Small pairs on CUDA.** A single 112 × 128 rigid pair took about 200 ms on
  CUDA against 74 ms on eight CPU threads: about 209 tiny kernels per update kept
  the GPU 11% busy. A CUDA-graph replay of the optimizer was 4.7× faster but is
  not implemented. Pass `device="cpu"` for isolated small pairs; batching
  amortizes the overhead.
- **CPU threads saturate.** 24 threads were slower than 8 on a 32-volume rigid
  control, dominated by large-tensor reductions.
- **`torch.compile` was rejected** for NCC and SyN: 10–37 s cold compilation,
  fragile parallel CUDA compilation and no qualified whole-call gain.
- **SyN profile.** A planar CUDA call (100 updates) spent about 833 ms in updates
  (281 ms smoothing, 176 ms Jacobians), 364 ms in objectives and 274 ms in
  inversions: launch and field-operation overhead, not NCC. Kernel caching,
  paired solves, convolution-based local NCC and buffer reuse each gave under 1%
  or changed trajectories. Removing Jacobian guards or double finalization is not
  an acceptable way to close the FireANTs gap.
- **Mattes MI** was 1.75–4.2× faster than the former Gaussian MI on CPU but
  7–81% slower on CUDA.
- **Dense exports.** Chunked evaluation exports a 576 × 305 × 444 inverse
  (1.74 GiB) in 1.03 s with a 245 MiB device peak, where it previously ran out of
  memory. Time was flat for 32–256 MiB chunks; on a 32-thread CPU chunking costs
  about 20%.
- **Finished frames.** One active linear frame batched with seven failed ones
  runs as fast as alone (0.72 s against 4.40 s before batch compaction).
  Releasing the final autograd graph before SyN finalization cut a 64³ × 4 CUDA
  pyramid peak from 702 to 501 MiB.
