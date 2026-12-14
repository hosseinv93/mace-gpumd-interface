# mace-gpumd-interface

[![release](https://img.shields.io/github/v/release/hosseinv93/mace-gpumd-interface?color=orange)](https://github.com/hosseinv93/mace-gpumd-interface/releases/latest)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2612.07846-007ec6)](https://arxiv.org/abs/2612.07846)
[![License](https://img.shields.io/badge/License-LGPL--3.0--or--later-007ec6)](LICENSE)

Run a trained MACE potential with GPUMD on one NVIDIA GPU. CUDA graphs,
compiled inference and shared radial weights reduce the cost per step.
The default is **float64 with cuEquivariance and the alchemiops GPU neighbor list**.
For ASE scripts, the same backend is packaged as
[mace-ase-gpu](https://github.com/hosseinv93/mace-ase-gpu).

<p align="center">
  <img src="docs/md_speed.png" width="560" alt="Time per MD step against the number of atoms for NaCl: this package, TorchSim, LAMMPS and standard ASE">
</p>

*MACE molecular dynamics of NaCl (64–64,000 atoms) on one NVIDIA GH200 GPU, float64
with cuEquivariance in every code. This package is 14–32× faster than the standard
ASE `MACECalculator`. Its lead over TorchSim and LAMMPS is largest for small systems
(30× and 23× at 64 atoms) and falls to 1.7× and 1.8× for the largest ones; LAMMPS ran
out of memory at 64,000 atoms. For stage-I LiC6 and water, the speed-up over standard
ASE is 9–30× and 5–19×. Data from the [paper](#citation).*

## Install and build

Requirements:

- **Linux x86_64 or aarch64**, for example H100/A100 nodes or Grace-Hopper GH200 nodes.
- Git, Make and a C++17 host compiler that your `nvcc` supports.
- A **CUDA 12 toolkit with `nvcc`**, needed only for compiling. Tested with 12.6 on x86_64 and
  12.9 on aarch64. On clusters with environment modules you do not need to load it: if `nvcc` is
  not in `PATH`, `build.sh` loads the newest `cuda/12.x` module itself (with the compiler module it
  requires), or the one you name with `CUDA_MODULE=cuda/12.6.3`.
- Internet access to PyPI, download.pytorch.org, GitHub and the GPUMD repository.
- **About 8 GB of disk** in the install folder for the Python environment. Nothing large goes to
  your home directory: pip's download cache is not used (set `PIP_CACHE_DIR` to enable it), and
  downloads are unpacked in `TMPDIR` (default `/tmp`).

You do **not** need to provide Python. If `python3.12` on your `PATH` has the development headers
and a shared `libpython`, it is used. Otherwise, for example with conda or a module-system Python,
`install.sh` downloads a pinned, checksum-verified standalone CPython 3.12 into `python/`.

```bash
git clone https://github.com/hosseinv93/mace-gpumd-interface.git
cd mace-gpumd-interface
bash setup.sh           # finds or loads a CUDA 12 nvcc for the build by itself
```

`setup.sh` does three things:

- creates `env/` and installs all dependencies, **including alchemiops**;
- clones the pinned GPUMD revision into `GPUMD/`;
- builds `gpumd-mace`.

An existing GPUMD checkout is checked and patched; its revision is never reset. The same
`requirements.txt` serves both architectures: torch 2.8.0 is installed as `+cu126` on x86_64 and
as `+cu129` on aarch64, which has no cu126 build.

On a cluster, the login node may lack the GPU's CPU architecture, or allow only one core.
In that case run `bash install.sh` on a login node with internet access. Then run
`MAKE_JOBS=16 bash build.sh`, preferably in a batch job (more cores: the default build compiles six GPU
generations).

By default **one binary runs on every NVIDIA GPU from V100 to H100** (`CUDA_ARCH=all`: sm_70, sm_75,
sm_80, sm_86, sm_89, sm_90), plus PTX that lets newer GPUs such as Blackwell run it as well. You can
therefore build anywhere, also on a login node, and run on any GPU partition. Building for six
generations takes about six times longer than for one; for a quicker build that only targets the
GPU you build on, or a chosen set:

```bash
CUDA_ARCH=auto bash build.sh            # the GPU(s) visible here (run inside a GPU job)
CUDA_ARCH="sm_80 sm_90" bash build.sh   # A100 and H100 only
```

**V100 (sm_70) is handled automatically:** cuEquivariance needs sm_75 or newer, so on older GPUs
the backend switches to `accel=none` (MACE through e3nn: slower; forces differ from cuEquivariance
by about 1e-7 eV/Å in float64) and to `compile=off` (no `torch.compile`). It also tries the default neighbor list on the GPU and uses
`nl=torch` (same neighbors) only if that fails. The start-up output says what was switched.

To choose Python or an existing GPUMD checkout, set `PYTHON=/path/to/python3.12`
(or `PYTHON=standalone`) or `GPUMD_SOURCE=/path/to/GPUMD`. The checkout must match `gpumd_plugin/gpumd_commit.txt`.
For separate steps, use `bash install.sh` followed by `bash build.sh`.
After C++ changes, rebuild with `bash build.sh`; Python-only updates need no rebuild.
No CUDA or Python module is needed to *run* `gpumd-mace`. `run.sh` uses the CUDA libraries that
came with torch, and the binary finds `libpython` by itself.

## Run the example

From the repository directory:

```bash
CUDA_VISIBLE_DEVICES=0 bash examples/nacl/run.sh
```

The example runs 500 NVE steps on a 64-atom NaCl crystal. Successful completion
prints `Finished running GPUMD.` and writes `examples/nacl/thermo.out`.
The first launch can take a few minutes for compilation; later runs reuse the cache.
Exactly one GPU must be visible. With Slurm, use `examples/nacl/sub.sh` and
supply your account/partition and environment modules. The included public
SuperSalt model has [separate attribution and scope](examples/nacl/SOURCE.md).

Also included: [water](examples/water/README.md) (81 atoms) and
[LiC6](examples/lic/README.md) (56 atoms). Supply their model weights as described
in those examples. All three structures are short timing inputs.

## Repository layout

```
setup.sh, install.sh, build.sh   scripts you run: install the Python environment, build gpumd-mace
pyproject.toml                   package metadata for the Python package gpumd_mace
requirements.txt                 pinned, tested versions of all Python dependencies
src/gpumd_mace/                  Python package (installed into env/ by install.sh)
  backend.py                     MACEBackend: MACE on the GPU (PyTorch, cuEquivariance, CUDA graphs)
  neighbors.py                   neighbor-list builders
gpumd_plugin/                    GPUMD add-on, compiled into gpumd-mace by build.sh
  mace.cu, mace.cuh              the `mace` potential: passes GPUMD's GPU arrays to gpumd_mace.backend
  patch_gpumd.py                 registers `mace` in a GPUMD checkout
  gpumd_commit.txt               the GPUMD commit this interface is built against
examples/                        nacl, lic, water: run.in, model, run.sh, Slurm sub.sh
tests/                           pytest suite (CUDA tests skip without a GPU)
tools/                           benchmark_backend.py
docs/                            configuration, performance
CHANGELOG.md                     changes in this version and what was tested
CITATION.cff                     how to cite: the paper that introduces this package
```

Created by install and build (not tracked): `env/`, `python/`, `GPUMD/`, `gpumd-mace`.
`install.sh` installs `gpumd_mace` in editable mode, so changes to `src/gpumd_mace/` take effect
without reinstalling, and the backend can be used from your own Python scripts in `env/`:
`from gpumd_mace.backend import MACEBackend`.

## Use your own model and structure

Copy `examples/nacl/` to a simulation directory, replace `trained.model` and
`model.xyz`, and edit `run.in`. The potential needs just one line:

```text
potential mace 2 Na Cl trained.model
```

The number and symbols describe GPUMD's atom types, in type-index order.
The backend maps them to the model's species order. Model paths are relative
to the simulation directory. No `mace.txt` is needed.

Use normal GPUMD commands for the timestep, ensemble, temperature and output.
If the simulation directory is outside this repository, run:

```bash
GPUMD_MACE_BASE=/absolute/path/to/mace-gpumd-interface CUDA_VISIBLE_DEVICES=0 bash run.sh
```

## Useful options

Append `key=value` options to the potential line, or set environment variables
such as `GPUMD_MACE_DTYPE=float32` when starting `run.sh`.

| Option | Default | When to change it |
| --- | --- | --- |
| `dtype` | `float64` | `float32` is faster; check accuracy for your model and observable. |
| `nl` | `alchemiops` | GPU cell list, installed automatically. `torch` and `matscipy` are explicit testing alternatives. |
| `graph` | `on` | Use `off` to compare with eager execution. |
| `compile` | `default` | Use `off` to avoid compilation during debugging. |
| `skin` | `0.2` Å | Neighbor-list skin; rebuilds when displacement exceeds half the skin. |
| `share_radial` | `auto` | Shares radial weights for opposite edges at 50,000+ edges. `off` restores per-edge evaluation. |

**Missing or broken alchemiops stops the run** with installation instructions;
there is no automatic fallback to the all-pairs list. Legacy `nl=auto` also
selects alchemiops. The startup summary reports `"neighbor_list": "alchemiops"`.

See [configuration and troubleshooting](docs/configuration.md) for the remaining
options, custom environments and diagnostic output.

## Performance and validation

The figure at the top shows the NaCl measurements reported in the paper, made with the
native GPUMD executable; the paper also covers LiC6 and water. The table below adds later
runs of the current backend at one size per system.
**Original ASE MACE** means `MACECalculator` with cuEquivariance and ASE's
`VelocityVerlet`, not the accelerated ASE interface
([mace-ase-gpu](https://github.com/hosseinv93/mace-ase-gpu)). On a **GH200**, in float64:

| System | Atoms | Original ASE [ms/step] | Latest backend [ms/step] | Indicative speed-up |
| --- | ---: | ---: | ---: | ---: |
| NaCl | 4,096 | 198.15 | 10.56 | 18.77× |
| Water | 5,184 | 156.43 | 27.21 | 5.75× |
| LiC6 | 3,136 | 175.99 | 15.71 | 11.20× |

These are **separate runs** with matching model hashes and system sizes.
ASE timings are archived medians of three blocks; the latest backend uses a
torch velocity-Verlet loop, 20 warm-up plus 150 timed steps, compiled CUDA
graphs and alchemiops. The latest column does **not** time the native GPUMD
binary. Setup is excluded. [Protocols, archived native-GPUMD comparisons and
source data](docs/performance.md) make the distinction explicit.

Shared/unshared float64 forces agree to roughly 1e-14 eV/Å initially in the
NaCl, water and LiC6 checks. Short checks do not establish long-time stability
or converged transport.

To run the tests:

```bash
env/bin/python -m pip install pytest==8.4.2
env/bin/python -m pytest tests -q
```

The tests compare energies, forces, virials and neighbor lists with ASE and
exercise the GPUMD patcher and CUDA graph state. CUDA tests skip without a GPU.
For your own inputs, use [tools/benchmark_backend.py](tools/benchmark_backend.py)
(`--help` lists the comparison settings).

## Scope and limits

One GPU, fixed atom count and chemical identities. Box changes are supported
but rebuild the neighbor list each step. GPUMD's native NEMD reservoirs are
supported; microscopic heat-current features are not. Load trusted model files.

## License

Interface sources: LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING)
and [NOTICE](NOTICE); GPUMD and dependencies retain their own licenses.

## Citation

If you use this package, please cite the paper that introduces it:

> H. Vahid, I. Abdolhosseini Sarsari, A. Sharma, M. Karttunen, T. Ala-Nissila, and A. Hashemi, "Lithium-induced layer sliding and vibrational contributions to the intercalation voltage of graphite",
> [arXiv:2612.07846](https://arxiv.org/abs/2612.07846) (2026).

```bibtex
@misc{Vahid2026LiGraphite,
  author        = {Vahid, Hossein and Abdolhosseini Sarsari, Ismaeil and Sharma, Abhinav and Karttunen, Mikko and Ala-Nissila, Tapio and Hashemi, Arsalan},
  title         = {Lithium-induced layer sliding and vibrational contributions to the intercalation voltage of graphite},
  year          = {2026},
  eprint        = {2612.07846},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.07846}
}
```

Please also cite [MACE](https://doi.org/10.52202/068431-0830) and
[GPUMD](https://doi.org/10.1002/mgea.70028), on which this package builds, and the
source of the model you run.
