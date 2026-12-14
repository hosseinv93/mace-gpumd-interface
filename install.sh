#!/bin/bash
# Create a fresh Python 3.12 virtual environment in ./env with the tested MACE runtime stack.
#
#   usage: bash install.sh
#
# Variables (optional):
#   PYTHON          base interpreter: Python 3.12 with development headers and a shared libpython.
#                   unset      -> use python3.12 from PATH if it qualifies, otherwise download a
#                                 standalone CPython 3.12 (python-build-standalone) into ./python
#                   standalone -> always use the standalone CPython 3.12
#                   a path     -> use exactly this interpreter (no download)
#   GPUMD_MACE_ENV  environment directory (default: <this dir>/env)
#   GPUMD_MACE_PYTHON_DIR  where the standalone CPython goes (default: <this dir>/python)
# The alchemiops GPU neighbour-list dependency is always installed and checked.
#
# Linux x86_64 or aarch64. Needs network access to PyPI and download.pytorch.org (and GitHub if the
# standalone Python is downloaded).
set -euo pipefail
BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-auto}
ENV=${GPUMD_MACE_ENV:-$BASE/env}
STANDALONE_DIR=${GPUMD_MACE_PYTHON_DIR:-$BASE/python}
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Pinned standalone CPython (https://github.com/astral-sh/python-build-standalone), checksums from
# the release's SHA256SUMS. These builds ship a shared libpython and the development headers.
PBS_RELEASE=20261210
PBS_VERSION=3.12.16
declare -A PBS_SHA256=(
  [x86_64]=d9f2542139c783f5a26c42fec82b6a3cb0b1a3bef3b3863e3db9e7d67b650122
  [aarch64]=4d9a73041a0e06f8f55673fd6875920b1f7487df8e928ec1f90436c34b3d3da4
)

die() { echo "install.sh: $*" >&2; exit 1; }
[[ $# == 0 ]] || die "usage: bash install.sh (configure with environment variables)"

# Is "$1" a Python 3.12 that can be embedded in GPUMD (supported platform, Python.h, shared libpython)?
# A real interpreter is a compiled program. Wrapper scripts (Tykky, Apptainer, pyenv shims) run Python
# inside a container or another environment, so a venv made from them is not usable from outside.
is_executable_file() {
  local exe; exe=$(readlink -f "$(command -v "$1")")
  [[ $(LC_ALL=C head -c 4 "$exe" 2>/dev/null) == $'\177ELF' ]] && return 0
  echo "install.sh: $1 ($exe) is a wrapper script (e.g. Tykky/conda container or pyenv), not a Python executable" >&2
  return 1
}
check_python() {
  "$1" - <<'EOF'
import os, platform, sys, sysconfig
if sys.version_info[:2] != (3, 12):
    sys.exit(f"install.sh: need Python 3.12 (tested stack), found {sys.version.split()[0]} at {sys.executable}")
if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
    sys.exit(f"install.sh: supported on Linux x86_64 and aarch64, found {platform.system()} {platform.machine()}")
inc = sysconfig.get_paths()["include"]
if not os.path.exists(os.path.join(inc, "Python.h")):
    sys.exit(f"install.sh: Python.h not found in {inc} ({sys.executable} has no development headers)")
if not sysconfig.get_config_var("Py_ENABLE_SHARED"):
    sys.exit(f"install.sh: {sys.executable} has no shared libpython (e.g. conda Pythons); GPUMD needs one to embed Python")
print(f"install.sh: using {sys.executable} ({sys.version.split()[0]}, {platform.machine()})")
EOF
}

# Download, verify and unpack the pinned standalone CPython 3.12 (reused if already present).
standalone_python() {
  local py=$STANDALONE_DIR/bin/python3.12
  if [[ ! -x $py ]]; then
    local arch; arch=$(uname -m)
    [[ -n ${PBS_SHA256[$arch]:-} ]] || die "no standalone Python pinned for $(uname -s) $arch; set PYTHON to a Python 3.12 with shared libpython"
    local name="cpython-${PBS_VERSION}+${PBS_RELEASE}-${arch}-unknown-linux-gnu-install_only.tar.gz"
    local url="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_RELEASE}/${name//+/%2B}"
    local tmp; tmp=$(mktemp -d "$BASE/.python-download.XXXXXX")
    echo "install.sh: downloading standalone CPython $PBS_VERSION ($arch) into $STANDALONE_DIR" >&2
    if command -v curl >/dev/null; then curl -fsSL -o "$tmp/$name" "$url"
    elif command -v wget >/dev/null; then wget -q -O "$tmp/$name" "$url"
    else rm -rf "$tmp"; die "need curl or wget to download Python (or set PYTHON)"; fi
    echo "${PBS_SHA256[$arch]}  $tmp/$name" | sha256sum -c --quiet - >&2 \
      || { rm -rf "$tmp"; die "checksum mismatch for $name"; }
    mkdir -p "$STANDALONE_DIR"
    tar -xzf "$tmp/$name" -C "$STANDALONE_DIR" --strip-components=1
    rm -rf "$tmp"
  fi
  echo "$py"
}

case $PYTHON in
  auto)
    WHY=""
    if command -v python3.12 >/dev/null && WHY=$(is_executable_file python3.12 2>&1 && check_python python3.12 2>&1); then
      echo "$WHY"
      PYTHON=python3.12
    else
      if [[ -n $WHY ]]; then
        echo "install.sh: $(command -v python3.12) is not suitable:" >&2
        echo "$WHY" >&2
      fi
      PYTHON=$(standalone_python)
      check_python "$PYTHON" || exit 1
    fi
    ;;
  standalone)
    PYTHON=$(standalone_python)
    check_python "$PYTHON" || exit 1
    ;;
  *)
    command -v "$PYTHON" >/dev/null || die "PYTHON=$PYTHON not found; unset PYTHON to download a standalone Python 3.12 automatically"
    check_python "$PYTHON" || die "PYTHON=$PYTHON is not suitable; unset PYTHON (or set PYTHON=standalone) to use a standalone Python 3.12"
    ;;
esac

if [[ ! -x $ENV/bin/python ]]; then
  "$PYTHON" -m venv "$ENV"
fi
ENV_VERSION=$("$ENV/bin/python" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
[[ $ENV_VERSION == 3.12 ]] || die "$ENV/bin/python is Python $ENV_VERSION, not 3.12; remove $ENV (or set GPUMD_MACE_ENV) and rerun"
# pip must install into $ENV itself, not into the Python it was made from (wrapped or container Pythons).
"$ENV/bin/python" -c 'import os, sys; sys.exit(os.path.realpath(sys.prefix) != os.path.realpath(sys.argv[1]))' "$ENV" \
  || die "$ENV/bin/python does not use the environment $ENV (prefix $("$ENV/bin/python" -c 'import sys; print(sys.prefix)')), e.g. because it was made from a container-wrapped Python such as Tykky; remove $ENV and rerun"
PIP=("$ENV/bin/python" -m pip)
# pip caches downloads (several GB here) in the home directory, which is small on most clusters
# ("Disk quota exceeded"). Everything is installed once into $ENV, so skip the cache unless the
# user chose a cache location.
if [[ -z ${PIP_CACHE_DIR:-} && -z ${PIP_NO_CACHE_DIR:-} ]]; then
  export PIP_NO_CACHE_DIR=1
fi
"${PIP[@]}" install --upgrade pip
"${PIP[@]}" install -r "$BASE/requirements.txt"
# The interface itself (src/gpumd_mace), as an editable install: edits to src/ apply without reinstalling.
"${PIP[@]}" install --no-deps --no-build-isolation -e "$BASE"
"${PIP[@]}" check

# Import check with the CUDA 12 libraries of the torch install first on LD_LIBRARY_PATH, as run.sh does:
# site-packages/nvidia/*/lib (x86_64 wheels) and torch/lib (aarch64 wheels bundle them there).
CUDA_LIBS=$("$ENV/bin/python" -c 'import importlib.util,pathlib;t=pathlib.Path(importlib.util.find_spec("torch").origin).resolve().parent;print(":".join([str(d) for d in sorted((t.parent/"nvidia").glob("*/lib"))]+[str(t/"lib")]))')
LD_LIBRARY_PATH="$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$ENV/bin/python" -c 'import torch, mace, gpumd_mace.backend; from nvalchemiops.torch.neighbors import batch_cell_list; print("install.sh: torch", torch.__version__, "cuda", torch.version.cuda, "| mace", mace.__version__, "| backend and alchemiops imports OK")'
"${PIP[@]}" freeze > "$BASE/environment.local.txt"
echo "install.sh: environment ready at $ENV (package list in environment.local.txt)"
