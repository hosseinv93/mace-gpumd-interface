#!/bin/bash
# Run GPUMD with the MACE potential in this directory (needs run.in, model.xyz, trained.model).
# Sets the runtime environment of the Python backend; override any variable before calling.
#
#   usage: bash run.sh                                   (runs in the directory holding this script)
#          GPUMD_MACE_BASE=/abs/path/to/mace-gpumd-interface bash run.sh   (when this script was copied elsewhere)
#          GPUMD_MACE_GRAPH=off bash run.sh              (eager fallback: same numbers, no CUDA graph)
#          GPUMD_MACE_DTYPE=float32 bash run.sh          (fastest; forces differ ~1e-5 eV/A from float64)
#
# Backend options live on the potential line in run.in; GPUMD_MACE_<OPTION> variables override them.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${GPUMD_MACE_BASE:-$(cd "$HERE/../.." && pwd)}      # interface repository (holds src/gpumd_mace/)
BIN=${GPUMD_MACE_BIN:-$BASE/gpumd-mace}
export GPUMD_MACE_PYTHON=${GPUMD_MACE_PYTHON:-${GPUMD_MACE_ENV:-$BASE/env}/bin/python}   # interpreter build.sh linked against

die() { echo "run.sh: $*" >&2; exit 1; }
[[ -f $BASE/src/gpumd_mace/backend.py ]] || die "no src/gpumd_mace/backend.py in $BASE; set GPUMD_MACE_BASE to the interface repository"
[[ -x $BIN ]] || die "$BIN not found; run build.sh first or set GPUMD_MACE_BIN"
[[ -x $GPUMD_MACE_PYTHON ]] || die "GPUMD_MACE_PYTHON=$GPUMD_MACE_PYTHON is not executable"
[[ -f $HERE/run.in ]] || die "no run.in here"

# Backend import path and Python hygiene.
export PYTHONPATH="$BASE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONHOME
# Compiled kernels are cached here across runs.
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$BASE/.torchinductor_cache}

# CPU threads: a few for torch, one for OpenBLAS.
CPUS=${SLURM_CPUS_PER_TASK:-6}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(( CPUS < 6 ? CPUS : 6 ))}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$OMP_NUM_THREADS} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

# GPUMD links CUDA libraries at start-up. Put the CUDA 12 libraries that come with the torch install first, so
# an older system or module cuSOLVER/cuBLAS cannot shadow them and no CUDA module is needed at run time.
# x86_64 wheels keep them in site-packages/nvidia/*/lib; aarch64 wheels bundle them in torch/lib.
# Torch is located without importing it.
NVIDIA_LIBS=$("$GPUMD_MACE_PYTHON" - <<'EOF'
import importlib.util, pathlib, sys
spec = importlib.util.find_spec("torch")
if spec is None or not spec.origin:
    sys.exit("run.sh: torch is not installed in GPUMD_MACE_PYTHON's environment")
torch_dir = pathlib.Path(spec.origin).resolve().parent
libs = [d for d in sorted((torch_dir.parent / "nvidia").glob("*/lib")) if d.is_dir()] + [torch_dir / "lib"]
for need in ("libcublas.so.12", "libcusolver.so.11", "libcufft.so.11"):
    if not any((d / need).exists() for d in libs):
        sys.exit(f"run.sh: {need} not found next to torch in {torch_dir.parent}; reinstall with install.sh")
print(":".join(str(d) for d in libs))
EOF
)
export LD_LIBRARY_PATH="$NVIDIA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Exactly one CUDA GPU must be visible: a scheduler sets CUDA_VISIBLE_DEVICES, or you do
# (CUDA_VISIBLE_DEVICES=0 bash run.sh). The binary enforces the rule.
cd "$HERE"
echo "run.sh: $BIN in $HERE (python $GPUMD_MACE_PYTHON; potential settings in run.in)"
exec "$BIN"
