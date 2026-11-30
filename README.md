# mace-gpumd-interface

Run a trained MACE potential with GPUMD on one NVIDIA GPU. CUDA graphs,
compiled inference and shared radial weights reduce the cost per step.
The default is **float64 with cuEquivariance and the alchemiops GPU neighbor list**.
For ASE scripts, the same backend is packaged as
[mace-ase-gpu](https://github.com/hosseinv93/mace-ase-gpu).

![Time per MD step and speed-up over standard ASE for LiC6, NaCl and water](docs/md_speed.png)

*MACE molecular dynamics on one NVIDIA GH200 GPU, float64 with cuEquivariance in
every code. Top: time per step for stage-I LiC6 (56–38,304 atoms), NaCl
(64–64,000 atoms) and water (81–41,472 atoms). Bottom: speed-up over the standard
ASE `MACECalculator`. **GPUMD** is this package; **ASE (modified)** is
[mace-ase-gpu](https://github.com/hosseinv93/mace-ase-gpu), which uses the same
backend and nearly coincides. This package is 9–30× faster than standard ASE for
LiC6, 14–32× for NaCl and 5–19× for water. Figure from the [paper](#citation).*

## Install and build

Requirements: **Linux x86_64**, Git, Make, a C++17 compiler, **CUDA 12.6**
including `nvcc`, and **Python 3.12** with development headers, venv support
and shared `libpython`. Load these modules first if your system uses modules.
Installation downloads the pinned Python packages and GPUMD source.

```bash
git clone https://github.com/hosseinv93/mace-gpumd-interface.git
cd mace-gpumd-interface
bash setup.sh
```

`setup.sh` creates `env/`, installs all dependencies **including alchemiops**,
clones the pinned GPUMD revision into `GPUMD/`, and builds `gpumd-mace`.
An existing GPUMD checkout is checked and patched; its revision is never reset.

The default build target is **H100/GH200** (`sm_90`). For another GPU, set its
CUDA architecture; for example, on an A100:

```bash
CUDA_ARCH=sm_80 bash setup.sh
```

To choose Python or an existing GPUMD checkout, set `PYTHON=python3.12` or
`GPUMD_SOURCE=/path/to/GPUMD`. The checkout must match `gpumd_commit.txt`.
For separate steps, use `bash install.sh` followed by `bash build.sh`.
After C++ changes, rebuild with `bash build.sh`; Python-only updates need no rebuild.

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

The figure at the top shows the measurements reported in the paper, made with the
native GPUMD executable over the full range of sizes. The table below adds later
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

> H. Vahid, I. Abdolhosseini Sarsari, M. Karttunen, T. Ala-Nissila, and A. Hashemi, "Lithium-induced layer sliding and vibrational contributions to the intercalation voltage of graphite",
> [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX) (2026).

<!-- TODO: replace every XXXX.XXXXX with the arXiv number once the preprint is posted. -->

```bibtex
@misc{Vahid2026LiGraphite,
  author        = {Vahid, Hossein and Abdolhosseini Sarsari, Ismaeil and Karttunen, Mikko and Ala-Nissila, Tapio and Hashemi, Arsalan},
  title         = {Lithium-induced layer sliding and vibrational contributions to the intercalation voltage of graphite},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/XXXX.XXXXX}
}
```

Please also cite [MACE](https://doi.org/10.52202/068431-0830) and
[GPUMD](https://doi.org/10.1002/mgea.70028), on which this package builds, and the
source of the model you run.
