# Performance relative to original ASE MACE

The baseline is the standard `mace.calculators.MACECalculator` with
`enable_cueq=True` and `ase.md.VelocityVerlet`. It is not the accelerated ASE interface
(mace-ase-gpu).
This baseline is available for all three systems; an e3nn-only ASE result
exists for NaCl but not for water or LiC6 in the supplied benchmark archive.
No uniform float32 ASE comparison is claimed.

## Latest backend against archived ASE: indicative comparison

One GH200 per run, float64, identical model hashes, input system sizes and
respective timesteps. These are separate runs on different dates and GPU nodes;
they are not paired measurements on the same allocated GPU.

| System / model | Atoms | Cutoff [Å] | Timestep [fs] | Original ASE [ms/step] | Latest backend [ms/step] | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NaCl / SuperSalt | 4,096 | 8 | 1 | 198.15 | 10.56 | 18.77× |
| Water / MACE-OFF23 medium | 5,184 | 5 | 0.5 | 156.43 | 27.21 | 5.75× |
| LiC6 / LiC_v6_stage2 | 3,136 | 6 | 1 | 175.99 | 15.71 | 11.20× |

ASE: 30 October 2026, 20 warm-up steps, median of three timed blocks of 24
(NaCl), 20 (water) or 32 (LiC6) steps, GPU synchronization at block boundaries.
It uses the CPU neighbor list and standard calculator stress computation each
call, plus ASE's CPU integrator. These costs are part of that normal workflow.

Latest backend: 12 November 2026, 20 warm-up and one 150-step timing window.
A torch velocity-Verlet loop calls the GPUMD-layout backend, wraps positions,
and includes list rebuilds. Settings: cuEquivariance, compiled CUDA graphs,
alchemiops, skin 0.2 Å, shared radial weights. This is not a measurement of the
native GPUMD executable. Both paths exclude model loading/compilation/warm-up.

The common software versions are torch 2.10.0+cu130, MACE 0.3.16 and
cuEquivariance 0.8.1; archived ASE is 3.29.0. Latest GPU neighbor-list package:
nvalchemi-toolkit-ops 0.5.0. The default installer uses the separate validated
x86_64 stack documented in [configuration](configuration.md).

## Archived native GPUMD comparison

These 30 October 2026 results use the native GPUMD executable with alchemiops
and the same warm-up/block protocol as the ASE baseline. They predate the
latest radial-sharing optimization and are kept distinct from the table above.

| System | Original ASE [ms/step] | Native GPUMD-MACE [ms/step] | Ratio |
| --- | ---: | ---: | ---: |
| NaCl | 198.15 | 12.61 | 15.72× |
| Water | 156.43 | 30.43 | 5.14× |
| LiC6 | 175.99 | 17.76 | 9.91× |

## Accuracy and reproducibility

Float64 shared/per-edge radial force differences were below 1e-14 eV/Å at
initial configurations and below 4e-12 eV/Å after 140 MD steps for NaCl, water
and LiC6. For the water test, forming vectors in float64 reduced the first-call
float32 force difference from about 2.0e-4 to 7.3e-6 eV/Å.

These are short timing and numerical checks. The NaCl model was trained on
molten salts, water starts from an unrelaxed molecular lattice, and LiC6 starts
from ideal geometry. They are not converged thermodynamic/transport studies.

[ase-comparison.json](ase-comparison.json) contains the exact timings, model
hashes, block lengths, source-record hashes and source paths relative to the
supplied `cpmparing_models` archive. Latest-backend records identify their
separate profiling log. Ratios are computed before rounding. Neither table
mixes float32 timings with a float64 denominator.

Short native GPUMD and ASE integration checks also completed for LiC6 at
38,304 atoms on a GH200; see [memory validation](inference-memory-20261030.md).
