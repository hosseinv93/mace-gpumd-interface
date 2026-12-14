# Changelog

## 1.1.0 (unreleased): portable installation

Base: v1.0.0 (GPUMD pinned at `70b3a7a`). The goal is that a new user can run
`bash setup.sh` on any Linux x86_64 or aarch64 GPU machine with a CUDA 12 `nvcc`, without wrappers,
special Pythons or run-time modules. The physics code is unchanged; only installation and
library loading changed.

| File | Change | Why |
|---|---|---|
| `requirements.txt` | torch selected by platform marker: `2.8.0+cu126` on x86_64, `2.8.0+cu129` on aarch64 | there is no aarch64 wheel of torch 2.8.0 for CUDA 12.6 |
| `requirements-gpu-nl.txt` → merged into `requirements.txt` | `nvalchemi-toolkit-ops` and `warp-lang` pins now live in `requirements.txt`; the separate file is removed | it was always installed via `-r`, so one file is simpler |
| `install.sh` | does not use pip's download cache unless `PIP_CACHE_DIR` is set | the cache (~6 GB for this stack) lives in the home directory, whose quota is small on clusters (`Disk quota exceeded`) |
| `install.sh` | skips a `python3.12` on `PATH` that is a wrapper script (Tykky/Apptainer containers, pyenv shims) and checks that `env/bin/python` really uses `env/` | a container Python cannot be embedded in GPUMD, and running pip with it fails with `Read-only file system` |
| `install.sh` | accepts aarch64; uses `python3.12` from `PATH` only if it has headers and a shared libpython, otherwise downloads a pinned, SHA256-verified standalone CPython 3.12.16 into `python/` (`PYTHON=standalone` forces it, `PYTHON=/path` disables it) | conda and module Pythons are often static and cannot be embedded in GPUMD |
| `build.sh` | finds libpython of relocated Pythons (maps the build-time prefix `/install` onto the real one) | standalone Pythons report a non-existent `LIBDIR`, so linking failed |
| `build.sh` | `CUDA_ARCH=all` (default) builds one binary for sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 plus sm_90 PTX; `auto` targets the visible GPU(s); explicit lists like `"sm_80 sm_90"`; every target is checked against `nvcc --list-gpu-code`; checks that `nvcc` is CUDA 12 | one build runs on every GPU partition (V100 to H100, newer through PTX), also when built on a login node |
| `build.sh` | if `nvcc` is not in `PATH`, loads the newest `cuda/12.x` / `cudatoolkit/12.x` module (Lmod or Tcl); with Lmod hierarchies also its prerequisite compiler from `module spider`; `CUDA_MODULE` chooses one | users do not have to know or load their site's CUDA module |
| `gpumd_mace/backend.py` | on GPUs older than compute capability 7.5 (V100) switches `accel=cueq` to `none` and `compile` to `off`, and `nl=alchemiops` to `torch` if a test search on the GPU fails; prints what it switched | cuEquivariance has no kernels for these GPUs; Warp (alchemiops) may not compile for them |
| `examples/*/run.sh` | also puts `torch/lib` on the library path and checks cuBLAS/cuSOLVER/cuFFT are found | aarch64 torch wheels bundle these in `torch/lib`; no CUDA module needed at run time |
| `gpumd_mace/backend.py` (was `gpumd_mace_fast.py`) | preloads `libnvrtc.so.12` (and cuBLAS if not loaded) from the torch install at import | otherwise cuEquivariance's `libcue_ops.so` fails to load without `LD_LIBRARY_PATH` and falls back to a reference implementation (2 CUDA tests failed; affects pytest, `tools/` and Python scripts, not `run.sh`) |
| packaging | standard *src layout*: the Python modules became the package `src/gpumd_mace/` (`gpumd_mace_fast.py` → `backend.py`, `gpumd_mace_nl.py` → `neighbors.py`) with a `pyproject.toml`; `install.sh` installs it editable into `env/`, so no `PYTHONPATH` is needed; GPUMD's `mace.cu` imports `gpumd_mace.backend`. The GPUMD add-on (`mace.cu`, `mace.cuh`, `patch_gpumd.py`, `gpumd_commit.txt`) is in `gpumd_plugin/`; this file is `CHANGELOG.md`. Tests and tools import the installed package | one importable package instead of two loose modules; C++/CUDA and Python sources kept apart; scripts users run stay at the top. **Your own scripts:** `import gpumd_mace_fast` becomes `from gpumd_mace.backend import ...` |
| `README.md`, `docs/configuration.md`, `NOTICE`, `examples/*/sub.sh`, `.gitignore` | documentation of the above, and a "Repository layout" section in the README | |

## Tested (2026-12-11)

- **aarch64, NVIDIA GH200, CUDA 12.9 `nvcc`** (repeated after each layout change, from a clean GPUMD checkout, with identical results), fresh `install.sh` (conda `python3.12` on `PATH`,
  correctly rejected, standalone Python downloaded), fresh `build.sh` (GPU detected, `sm_90`).
  With no modules loaded:
  - build with **no modules loaded**: `build.sh` loaded `cuda/12.9.1` and its prerequisite `gcc/14.3.0` itself;
  - default `CUDA_ARCH=all` build: one 65 MB binary with machine code for sm_70 sm_75 sm_80 sm_86 sm_89 sm_90
    and sm_90 PTX (checked with `cuobjdump`), compiled in about a minute with 16 cores;
  - test suite: 107 passed, none skipped (the original 83 plus new tests for module loading, wrapper Pythons, `CUDA_ARCH`
    and the V100 settings; the V100 tests run the real backend on GH200 with the GPU reported as compute capability 7.0,
    since no V100 was available);
  - `examples/nacl/run.sh` finished normally;
  - a second, independent MACE model in GPUMD vs ASE `MACECalculator`: forces agree to 1e-7 eV/Å.
    This is the known cuEquivariance-vs-e3nn library difference; with the same library on both
    sides they agree to about 1e-14.
- **x86_64**: compiled on a CPU node in NVIDIA's CUDA 12.6.3 container; this version has not been run on an x86_64 GPU.
