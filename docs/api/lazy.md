---
icon: lucide/hard-drive
---

# Lazy Execution

Dask-backed recordings, masks or seeds make `register` lazy. Spatial image pairs
stay eager. `resample` also accepts lazy images and transforms.

```python
result = voxreg.register(recording.chunk(time=16), fixed, return_transforms=True)
write = vd.save(result, "registration.zarr", compute=False)
write.compute(scheduler=voxreg.bounded_threads, num_workers=4)
```

- **Tasks.** Each task loads one complete temporal source chunk, runs the whole
  pipeline and picks its own fitting batch inside the worker. The chunk and its
  outputs must fit worker RAM; only the fitting batch must fit VRAM. Very small
  chunks make graphs slow to build: group storage chunks, for example
  `vd.load_array(path, chunks={"time": 300})`.
- **Compute outputs together.** Images, maps and diagnostics share one fit. Save
  the whole tree in one write; separate `.compute()` calls or writes repeat the
  registration.
- **Scheduling.** Synchronous, threaded, multiprocessing and distributed
  schedulers work. Fitting runs one task per host CPU or GPU at a time, coordinated
  by file leases under `~/.cache/voxreg/execution` (`VOXREG_EXECUTION_LOCK_DIR`
  overrides it) or distributed semaphores. `voxreg.bounded_threads` limits how
  far reads run ahead of fitting on one machine.
- **Checks and callbacks.** Geometry, options and time labels are checked when
  the graph is built; data checks run in tasks and can fail at compute time.
  Callbacks run in workers with global frame indices. `execution_device`,
  `execution_task_size`, `execution_batch_size` and `execution_batch_start`
  diagnostics record what ran.

Complex IQ data and distributed fitting of one volume are unsupported.

::: voxreg.bounded_threads
