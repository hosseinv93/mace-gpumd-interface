#!/bin/bash
# Create a fresh Python 3.12 virtual environment in ./env with the tested MACE runtime stack.
#
#   usage: PYTHON=python3.12 bash install.sh
#
# Variables (optional):
#   PYTHON          base interpreter: Python 3.12 with development headers and a shared libpython
#                   (default: python3.12 from PATH)
#   GPUMD_MACE_ENV  environment directory (default: <this dir>/env)
# The alchemiops GPU neighbour-list dependency is always installed and checked.
#
# Linux x86_64 only. Needs network access to PyPI and download.pytorch.org.
set -euo pipefail
BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python3.12}
ENV=${GPUMD_MACE_ENV:-$BASE/env}
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

die() { echo "install.sh: $*" >&2; exit 1; }
[[ $# == 0 ]] || die "usage: bash install.sh (configure with environment variables)"
command -v "$PYTHON" >/dev/null || die "PYTHON=$PYTHON not found; install Python 3.12 (python3.12 python3.12-dev python3.12-venv) or set PYTHON"
"$PYTHON" - <<'EOF' || exit 1
import os, platform, sys, sysconfig
if sys.version_info[:2] != (3, 12):
    sys.exit(f"install.sh: need Python 3.12 (tested stack), found {sys.version.split()[0]}")
if platform.system() != "Linux" or platform.machine() != "x86_64":
    sys.exit(f"install.sh: tested only on Linux x86_64, found {platform.system()} {platform.machine()}")
inc = sysconfig.get_paths()["include"]
if not os.path.exists(os.path.join(inc, "Python.h")):
    sys.exit(f"install.sh: Python.h not found in {inc}; install the development headers (python3.12-dev)")
if not sysconfig.get_config_var("Py_ENABLE_SHARED"):
    sys.exit("install.sh: this Python has no shared libpython; build.sh needs one")
print(f"install.sh: using {sys.executable} ({sys.version.split()[0]})")
EOF

if [[ ! -x $ENV/bin/python ]]; then
  "$PYTHON" -m venv "$ENV"
fi
ENV_VERSION=$("$ENV/bin/python" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
[[ $ENV_VERSION == 3.12 ]] || die "$ENV/bin/python is Python $ENV_VERSION, not 3.12; remove $ENV (or set GPUMD_MACE_ENV) and rerun"
PIP=("$ENV/bin/python" -m pip)
"${PIP[@]}" install --upgrade pip
"${PIP[@]}" install -r "$BASE/requirements.txt"
"${PIP[@]}" check

# Import check with the torch wheel's CUDA 12 libraries first on LD_LIBRARY_PATH, as run.sh does.
NVIDIA_LIBS=$("$ENV/bin/python" -c 'import importlib.util,pathlib;s=pathlib.Path(importlib.util.find_spec("torch").origin).resolve().parent.parent;print(":".join(sorted(str(d) for d in (s/"nvidia").glob("*/lib"))))')
LD_LIBRARY_PATH="$NVIDIA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PYTHONPATH="$BASE" \
  "$ENV/bin/python" -c 'import torch, mace, gpumd_mace_fast; from nvalchemiops.torch.neighbors import batch_cell_list; print("install.sh: torch", torch.__version__, "cuda", torch.version.cuda, "| mace", mace.__version__, "| backend and alchemiops imports OK")'
"${PIP[@]}" freeze > "$BASE/environment.local.txt"
echo "install.sh: environment ready at $ENV (package list in environment.local.txt)"
