# Configuration and troubleshooting

The defaults are float64, `accel=cueq`, `compile=default`, `graph=on`,
`nl=alchemiops`, `skin=0.2`, `edge_margin=0.05` and `share_radial=auto`.
Options go on the `potential mace ...` line. `GPUMD_MACE_<OPTION>` environment
variables override the input, for example `GPUMD_MACE_GRAPH=off bash run.sh`.

## Additional options

| Option | Default | Purpose |
| --- | --- | --- |
| `accel` | `cueq` | `none` uses e3nn; `oeq` needs its separate dependencies. On GPUs older than sm_75 (V100), `cueq` switches to `none` and `compile` to `off` automatically, and `nl=alchemiops` to `nl=torch` if it does not run there. |
| `head` | Model default | Choose the head of a multi-head model. |
| `edge_margin` | `0.05` | Extra edge capacity; increase to reduce graph recaptures. |
| `verlet_check` | `1` | Check padding and radial sharing at startup; keep enabled. |
| `check_every` | `100` | Check finite outputs and unchanged identities every N calls. |
| `warmup` | `3` | Warm-up evaluations before graph capture. |
| `tf32` | `0` | Allow TF32 matmuls in float32 mode. |
| `sync` | `0` | Set `1` for device synchronization around each call when debugging. |
| `report_every` | `0` | Print timing/list statistics every N calls; `0` disables. |
| `save_steps` | Empty | Comma-separated call indices to save `mace_call_<i>.npz` audits. |

`skin=0` rebuilds every call. Padding is disabled automatically if the startup
check finds that extra edges affect the result. Radial sharing applies only to
supported cuEquivariance interaction blocks; a failed comparison disables it.
Legacy `potential mace.txt` and `potential mace.txt trained.model` forms remain
supported; model paths inside a settings file are relative to that file.

## Build and environment overrides

- `PYTHON=python3.12 bash setup.sh`: choose the base Python interpreter. Without `PYTHON`,
  `python3.12` from `PATH` is used if it has headers and a shared libpython; otherwise a
  pinned standalone CPython 3.12 is downloaded into `python/` (checksum-verified).
  `PYTHON=standalone` always uses the standalone build; `GPUMD_MACE_PYTHON_DIR` moves it.
- `GPUMD_MACE_ENV=/path/to/env bash setup.sh`: choose the installed environment;
  pass the same variable when using `run.sh` or rebuilding separately.
- `GPUMD_SOURCE=/path/to/GPUMD bash build.sh`: use an existing checkout at the
  revision in `gpumd_plugin/gpumd_commit.txt`. Only an absent destination is cloned.
- `CUDA_ARCH=all MAKE_JOBS=8 bash build.sh`: select the GPU targets and build parallelism
  (1–16 jobs, default four). `all` (default): sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 plus sm_90 PTX
  for newer GPUs, leaving out any this nvcc cannot compile. `auto`: the GPU(s) visible to
  `nvidia-smi` (`all` if none). Or `sm_80`, or a list such as `"sm_80 sm_90"`.
- `CUDA_MODULE=cuda/12.6.3 bash build.sh`: the module to load when `nvcc` is not in `PATH`.
  Default: the newest `cuda/12.x` (or `cudatoolkit/12.x`) module the site offers; with Lmod,
  modules hidden behind a compiler are found with `module spider` and their prerequisite
  (e.g. `gcc/14.3.0`) is loaded first. Nothing is loaded when `nvcc` is already in `PATH`.
- `PYTHON=/path/to/env/bin/python bash build.sh`: use an already prepared runtime;
  run with `GPUMD_MACE_PYTHON` set to that same interpreter.

The provided installer targets Linux x86_64 and aarch64 / Python 3.12 with torch 2.8.0
(+cu126 on x86_64, +cu129 on aarch64, where no cu126 wheel exists), MACE 0.3.16,
cuEquivariance 0.8.1 and nvalchemi-toolkit-ops 0.4.1. At run time `run.sh` takes the CUDA
libraries from the torch install (`nvidia/*/lib` on x86_64, `torch/lib` on aarch64), so no
CUDA module is needed then; `nvcc` is needed only by `build.sh`. Build flags are tracked so a changed
configuration triggers a clean rebuild.

## Troubleshooting

- **`Read-only file system: '/..._TYKKY_.../site-packages/...'` (or another container path):**
  pip was run with a container-wrapped Python (Tykky, Apptainer, e.g. a cluster's `python-data`
  module) instead of through `install.sh`. Do not install the requirements by hand: run
  `bash install.sh`. It skips wrapper Pythons and installs everything into `env/`.
- **`Disk quota exceeded` during `install.sh`:** usually the home directory (pip cache, `TMPDIR`).
  `install.sh` does not use pip's cache unless `PIP_CACHE_DIR` is set; clear an old one with
  `rm -rf ~/.cache/pip` (or wherever `pip cache dir` points), or set `TMPDIR` to a scratch folder.
- **`CUDA driver version is insufficient for CUDA runtime version` at start-up:** usually no GPU is
  visible (a login node). Run inside a GPU job. On a GPU node it means the driver is older than the
  `nvcc` used for building: rebuild with an older CUDA 12 (`CUDA_MODULE=cuda/12.x bash build.sh`).
- **alchemiops cannot import:** rerun `bash install.sh` in the intended runtime.
  Installation failures are fatal. `nl=torch` is an explicit diagnostic option;
  its all-pairs search becomes expensive for large systems and frequent rebuilds.
- **CUDA-graph capture failed:** execution falls back to eager evaluation.
  Check the printed error; try `graph=off compile=off` to isolate the problem.
- **Frequent graph recaptures:** increase `edge_margin`, especially if the initial
  lattice gains neighbors when heated. This increases memory and per-step work.
- **Unexpected results:** use `dtype=float64 graph=off compile=off sync=1` and
  compare with ASE using `tools/benchmark_backend.py`.
- **Warp reports unsupported PTX/toolchain:** the driver cannot load the PTX
  generated by the installed Warp version. A tested workaround is cubin output:
  place the following in a `sitecustomize.py` in a directory on `PYTHONPATH`
  before starting `run.sh`:

  ```python
  import warp
  warp.config.cuda_output = 'cubin'
  ```

  This was checked with warp-lang 1.18.0 on a GH200. Driver/toolkit compatibility
  still needs to match the runtime. `run.sh` places the torch wheel's CUDA
  libraries first on `LD_LIBRARY_PATH` and caches compiled kernels in
  `.torchinductor_cache/` (`TORCHINDUCTOR_CACHE_DIR` overrides the location).
