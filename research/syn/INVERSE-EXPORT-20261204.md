# Memory-bounded SyN dense-field export

## Problem

The ALD029 SyN fit finished optimization, then ran out of CUDA memory in
`syn._build_inverse_world_field`. Its moving grid is 576 × 305 × 444 at 25 µm,
so each full-grid float64 three-vector temporary is 1.74 GiB. The old export
built the moving-grid indices, local offsets, fixed-world queries, voxel queries,
normalized sampling positions, sampled residual and three output terms as
full-grid tensors on the device. Then it copied the whole result to the host.

## Change

Optimization, float64 output, the native moving grid and inverse semantics are
unchanged. The complete inverse is still `F ∘ M⁻¹ ∘ A⁻¹`, from moving world to
fixed world. It includes the inverse affine seed and is sampled at native moving
voxel centres. The export now visits moving voxels in flat C-order chunks:

1. Unravel the chunk's flat indices to `k/j/i` (or `j/i` for a plane).
2. Evaluate the same arithmetic as before for those points: lattice, inverse
   seed, fixed voxel query, `sample_field_at` and the three output terms.
3. Copy the finished chunk into a preallocated host float64 array, then reuse
   the device temporaries for the next chunk. Chunks never accumulate on the GPU.

`run_syn` preallocates one recording-wide host array for the inverse. Each batch
writes into it, so the old host `np.concatenate` copy is gone too.

Chunk policy (internal, no public argument, shared by both exports):
`_EXPORT_CHUNK_BYTES = 256 MiB` target working set and
`_EXPORT_BYTES_PER_POINT = 240`. One chunk holds
`target // (240 × batch)` voxels, at least one. Exports below the target take
one chunk: this is the small-export fast path, with no extra device work. The
same policy applies on CPU, where it also bounds RAM temporaries.

The resident fixed-grid residual is an input and is not chunked.

### Forward export (follow-up)

The forward export (`_build_world_field`, fixed world to moving world on the
native fixed grid) had the same full-grid pattern. ALD029 got past it, but a
fixed grid as large as its moving grid would not. It now uses the same chunk
policy: chunks of the resident fixed indices and residual, the same affine and
residual terms, and a copy into a preallocated host array. `run_syn` also
preallocates the recording-wide forward array. Its per-point cost is lower than
the inverse's because there is no query or `grid_sample`, so the shared
240 B/point constant is conservative for it.

## FireANTs source check

Starting point: [SEMANTICS-20261112](SEMANTICS-20261112.md), which audited FireANTs
`f8a9cc2`. Revision inspected now: **`f8a9cc259ab9113fc43bd99797000fa8fc34eb59`**
(2026-09-13, "Update LICENSE to Apache (#110)"). A fresh clone on 2026-12-04
showed that this is still upstream HEAD, with no commits since the earlier
audit. A local checkout is at the same clean
revision. That commit's LICENSE is Apache-2.0, replacing the earlier "FireANTs
License 1.0"; `research/syn/README.md` now says so.

These are unlike outputs and should not be compared directly:

| | FireANTs SyN `f8a9cc2` | voxreg inverse export |
| --- | --- | --- |
| What | Forward pull only: `fwd ∘ inverse(rev)` plus affine | Complete inverse `F ∘ M⁻¹ ∘ A⁻¹` |
| Inverse output | `get_inverse_warp_parameters` raises `NotImplementedError`, so `save_as_ants_transforms(save_inverse=True)` fails for SyN | Returned as `inverse` |
| Grid | Fixed image grid, or a requested `shape` | Native moving grid |
| Finalization | `get_warp_parameters`: Adam-optimized inverse of the reverse halfway warp (`compositive_warp_inverse`, inverse-consistency loss), optional smoothing, `compose_warp` | Fixed-point inverse during `_fit` finalization; export only samples and adds the affine terms |
| Coordinates | Normalized torch `[-1, 1]` coordinates; ANTs export converts them to physical displacements | Physical z/y/x mm displacements |
| Dtype | Registration dtype (float32 by default) | float64 |
| Memory | Single-GPU `save_as_ants_transforms` builds the full batched field on device, then copies each frame with `.cpu()`. No spatial chunking. | Spatial chunks into a host array |

The closest FireANTs analogue to bounded export is
`save_as_ants_transforms_distributed`. It shards the grid across GPUs and
gathers the shards on the host ("too big to fit in GPU"). That is multi-device
sharding of the forward field, not chunked single-device evaluation. No FireANTs
code was copied.

Relevant files: `fireants/registration/syn.py` (`get_warp_parameters`,
`get_inverse_warp_parameters`), `fireants/registration/deformablemixin.py`
(`save_as_ants_transforms`, `save_as_ants_transforms_distributed`),
`fireants/utils/warputils.py` (`compositive_warp_inverse`) and
`fireants/utils/util.py` (`compose_warp`).

## Numerical verification (CUDA)

`inverse-export-20261204/check_equivalence.py` compares the new export with the
unchunked function at voxreg `567a938`, loaded with `git show`. Inputs have oblique
fixed and moving directions, anisotropic and different spacings, different grid
shapes, nonidentity affine seeds (rotation, shear, scale and translation per
frame) and a nonzero smooth residual. Each case reports the affine-only and
residual parts separately so that neither term is zero. Results are in
`equivalence.json`.

| Case | Output | Chunks | Max abs difference (mm) | Bitwise |
| --- | --- | ---: | ---: | --- |
| 3D, batch 1 | 1×3×22×17×25 | 1 | 0 | yes |
| 3D, batch 3 | 3×3×22×17×25 | 1 | 0 | yes |
| 3D, batch 3, forced | 3×3×22×17×25 | 253 | 0 | yes |
| 3D, batch 2, forced | 2×3×9×13×11 | 184 | 0 | yes |
| 3D, batch 2, one voxel per chunk | 2×3×5×6×4 | 120 | 5.6e-17 | no |
| 2D, batch 1 | 1×3×33×47 | 1 | 0 | yes |
| 2D, batch 4, forced | 4×3×33×47 | 16 | 0 | yes |

Forward export, same inputs (output on the fixed grid):

| Case | Output | Chunks | Max abs difference (mm) | Bitwise |
| --- | --- | ---: | ---: | --- |
| 3D, batch 1 | 1×3×20×24×18 | 1 | 0 | yes |
| 3D, batch 3 | 3×3×20×24×18 | 1 | 0 | yes |
| 3D, batch 3, forced | 3×3×20×24×18 | 234 | 1.1e-16 | no |
| 3D, batch 2, forced | 2×3×12×10×14 | 240 | 0 | yes |
| 3D, batch 2, one voxel per chunk | 2×3×8×9×7 | 504 | 2.8e-17 | no |
| 2D, batch 1 | 1×3×40×36 | 1 | 0 | yes |
| 2D, batch 4, forced | 4×3×40×36 | 15 | 0 | yes |

For the forward field the residual contribution reaches 0.10 to 0.15 mm and the
affine contribution 0.16 to 0.82 mm.

The residual contribution reaches 0.05 to 0.11 mm and the affine contribution
reaches 0.19 to 0.92 mm. The single nonbitwise case differs by 5.6e-17 mm, which
is consistent with a different cuBLAS kernel for a one-row matrix product.

`tests/test_syn.py::test_syn_chunked_field_exports_match_single_chunk` checks
both exports through `register` on CPU and CUDA, for planes and volumes. It uses a
two-frame batch with different nonidentity seeds and forces one-voxel chunks.
Two mutation checks were run: a wrong chunk destination fails it, and swapped
unravelled axes fail the existing analytic inverse-recovery test.

## Benchmark

Hardware and software: RTX 5070 (12 GiB), torch 2.14.1+cu130. The benchmark
measures the export function only, not fitting. Each case has 2 warmups and
5 timed repeats (3 for the large grids), with `torch.cuda.synchronize()` around
each timing. "Peak" is `max_memory_allocated` minus the allocation before the
call, so it excludes the resident residual. "Chunked" writes into a
preallocated host array, as `run_syn` does. The reference includes its `.cpu()`
copy. Results are in `bench-main.json` and `bench.py`.

| Case | Output | Reference median / peak | Chunked median / peak |
| --- | ---: | ---: | ---: |
| 2D 64², batch 1 | <1 MiB | 1.8 ms / 1 MiB | 1.8 ms / 1 MiB |
| 2D 128², batch 64 | 24 MiB | 7.0 ms / 113 MiB | 7.1 ms / 129 MiB |
| 3D 32³, batch 1 | 0.75 MiB | 2.1 ms / 5 MiB | 2.0 ms / 6 MiB |
| 3D 32³, batch 8 | 6 MiB | 3.1 ms / 32 MiB | 3.1 ms / 38 MiB |
| 3D 96³, batch 1 | 20 MiB | 12.0 ms / 143 MiB | 12.0 ms / 169 MiB |
| 3D 96³, batch 4 | 81 MiB | 31.0 ms / 454 MiB | 29.5 ms / 200 MiB |
| ALD029 moving 576×305×444, fixed 288×152×222 | 1.74 GiB | OOM | 1.031 s / 245 MiB |
| ALD029 moving and fixed 576×305×444 | 1.74 GiB | OOM | 1.029 s / 244 MiB |

Small exports do not regress: medians are within run-to-run spread. Single-chunk
peaks are up to about 20% higher than before because of the integer unravel
temporaries. The reference failed to allocate a 1.74 GiB temporary while the process
already held about 9.6 GiB of CUDA memory. In the full-fixed-grid case,
the 1.74 GiB residual stays resident, and the export adds only about 245 MiB.
Peaks stay within the 256 MiB target. Allocating a new host array instead of
writing into a preallocated one adds about 50 ms on the large grid.

Forward export (`bench.py --forward`, `bench-forward.json`), output on the
fixed grid:

| Case | Output | Reference median / peak | Chunked median / peak |
| --- | ---: | ---: | ---: |
| 2D 64², batch 1 | <1 MiB | 1.3 ms / <1 MiB | 1.5 ms / <1 MiB |
| 2D 128², batch 64 | 24 MiB | 3.3 ms / 96 MiB | 3.4 ms / 72 MiB |
| 3D 32³, batch 1 | 0.75 MiB | 1.3 ms / 4 MiB | 1.3 ms / 3 MiB |
| 3D 32³, batch 8 | 6 MiB | 2.0 ms / 25 MiB | 4.2 ms / 19 MiB |
| 3D 96³, batch 1 | 20 MiB | 10.6 ms / 101 MiB | 11.3 ms / 81 MiB |
| 3D 96³, batch 4 | 81 MiB | 20.6 ms / 348 MiB | 22.8 ms / 110 MiB |
| Fixed 576×305×444 | 1.74 GiB | OOM | 0.70 s / 130 MiB |

The 5-repeat small-case medians were noisy, with 32³ batch 8 seemingly twice as
slow. `recheck_forward_small.py` repeats the three slowest-looking cases with 5
warmups and 50 repeats, twice (`recheck-forward-small.txt`). Reference and
chunked medians then agree: 1.6/1.6 ms for 32³ batch 8, 16.1–16.4/15.3–16.1 ms
for 96³ batch 4, and 6.7/6.7 ms for 96³ batch 1. Peak memory is lower than
before in every case because the old full-grid temporaries are gone.

Chunk-target sweep (`bench-sweep.json`, ALD029 moving grid, batch 1). It was
measured while the constant was still 200 B per point, so each target admits
`target / 200` voxels per chunk.

| Target (MiB) | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Median (s) | 1.054 | 1.021 | 1.012 | 1.031 | 1.144 | 1.167 | 1.151 |
| Peak (MiB) | 37 | 72 | 144 | 288 | 579 | 1152 | 2306 |

Time is flat from 32 to 256 MiB, so chunk size is not the bottleneck. Larger
chunks are slower and only use more memory. A 128 MiB target split the 2D
batch-64 and 96³ exports into two chunks, at a cost of about 1 ms (+6 to 15%).
256 MiB keeps them in one chunk. The measured peak was about 225 B per point,
so the constant was set to 240 to keep peaks below the target. No public knob is
warranted: the sweep shows no speed to gain from larger chunks.

ALD029 registration was not rerun. The fUSI repository and its voxreg pin were
not touched.
