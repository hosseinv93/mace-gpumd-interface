# Water example

Supply your MACE-OFF23 medium model, then run from the repository root:

```bash
cp /path/to/MACE-OFF23_medium.model examples/water/trained.model
CUDA_VISIBLE_DEVICES=0 bash examples/water/run.sh
```

The [upstream model](https://github.com/ACEsuit/mace-off/tree/main/mace_off23)
has its own academic non-commercial license; weights are not bundled here.

The 81 atoms form randomly oriented water molecules on a cubic lattice at
0.997 g/cm³. This is a timing input, not an equilibrated liquid. The example
runs 500 NVE steps at 0.5 fs, with velocities initialized at 300 K.
