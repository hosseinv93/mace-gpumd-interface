#!/bin/bash
# Install the Python environment and build GPUMD-MACE in one command.
# Optional: PYTHON=python3.12 GPUMD_MACE_ENV=/path/to/env CUDA_ARCH=sm_90 bash setup.sh
set -euo pipefail
BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ $# == 0 ]] || { echo "usage: bash setup.sh (configure with environment variables)" >&2; exit 1; }
bash "$BASE/install.sh"
PYTHON="${GPUMD_MACE_ENV:-$BASE/env}/bin/python" bash "$BASE/build.sh"
echo "setup.sh: ready. Run CUDA_VISIBLE_DEVICES=0 bash examples/nacl/run.sh from $BASE"
if [[ -n ${GPUMD_MACE_ENV:-} ]]; then
  echo "setup.sh: keep GPUMD_MACE_ENV=$GPUMD_MACE_ENV set when running or rebuilding"
fi
