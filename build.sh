#!/bin/bash
# Obtain the pinned GPUMD source, patch it for MACE and build ./gpumd-mace.
#
#   usage: GPUMD_SOURCE=/path/to/GPUMD CUDA_ARCH=sm_90 bash build.sh
#
# Variables (all optional):
#   GPUMD_SOURCE   checkout (cloned if path is absent)       default: <this dir>/GPUMD
#   PYTHON         runtime interpreter                       default: GPUMD_MACE_ENV/bin/python or ./env/bin/python
#   PYTHON_CONFIG  python3-config of the SAME interpreter    default: derived from PYTHON via sysconfig
#   CUDA_ARCH      nvcc architecture                         default: sm_90 (H100/GH200)
#   MAKE_JOBS      parallel compile jobs, 1..16              default: 4
#
# Load your site's CUDA/compiler modules (if any) before running this script.
set -euo pipefail
BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GPUMD_SOURCE=${GPUMD_SOURCE:-$BASE/GPUMD}
PYTHON=${PYTHON:-${GPUMD_MACE_ENV:-$BASE/env}/bin/python}
CUDA_ARCH=${CUDA_ARCH:-sm_90}
MAKE_JOBS=${MAKE_JOBS:-4}
COMMIT=$(tr -d '[:space:]' < "$BASE/gpumd_commit.txt")
export PYTHONNOUSERSITE=1
unset PYTHONHOME

die() { echo "build.sh: $*" >&2; exit 1; }
[[ $# == 0 ]] || die "usage: bash build.sh (configure with environment variables)"
[[ $MAKE_JOBS =~ ^[0-9]+$ && $MAKE_JOBS -ge 1 && $MAKE_JOBS -le 16 ]] || die "MAKE_JOBS must be an integer between 1 and 16"
[[ $CUDA_ARCH =~ ^sm_[0-9]+a?$ ]] || die "CUDA_ARCH must look like sm_90, got '$CUDA_ARCH'"
command -v nvcc >/dev/null || die "nvcc not found in PATH (load the CUDA 12 toolkit first)"
command -v make >/dev/null || die "make not found in PATH"
command -v git >/dev/null || die "git not found in PATH"
[[ -x $PYTHON ]] || die "PYTHON=$PYTHON is not executable (run install.sh first or set PYTHON)"

# Clone only into a new path. Existing checkouts are verified, never reset.
if [[ ! -e $GPUMD_SOURCE && ! -L $GPUMD_SOURCE ]]; then
  echo "build.sh: cloning GPUMD into $GPUMD_SOURCE"
  git clone https://github.com/brucefan1983/GPUMD.git "$GPUMD_SOURCE"
  git -C "$GPUMD_SOURCE" checkout --detach "$COMMIT"
fi
if [[ ! -d $GPUMD_SOURCE/src ]]; then
  die "GPUMD_SOURCE=$GPUMD_SOURCE exists but has no src directory; set GPUMD_SOURCE to a valid checkout or a new path"
fi
HEAD=$(git -C "$GPUMD_SOURCE" rev-parse HEAD 2>/dev/null) || die "$GPUMD_SOURCE is not a git checkout; cannot verify the pinned revision"
if [[ $HEAD != "$COMMIT" ]]; then
  die "GPUMD_SOURCE is at $HEAD, expected the pinned commit $COMMIT.
  Check it out yourself (this script does not touch your checkout):
  git -C \"$GPUMD_SOURCE\" fetch origin $COMMIT && git -C \"$GPUMD_SOURCE\" checkout --detach $COMMIT"
fi

# --- compiler flags ------------------------------------------------------------------------------
CFLAGS="-std=c++17 -O3 -arch=$CUDA_ARCH -DUSE_MACE"
if [[ -n ${PYTHON_CONFIG:-} ]]; then
  PY_INC=$("$PYTHON_CONFIG" --includes)
  PY_LIBS=$("$PYTHON_CONFIG" --ldflags --embed)
  WANT=$("$PYTHON" -c 'import sysconfig;print(sysconfig.get_paths()["include"])')
  [[ $PY_INC == *"$WANT"* ]] || die "PYTHON_CONFIG=$PYTHON_CONFIG does not match PYTHON=$PYTHON (include dir $WANT)"
else
  # Same flags python3-config --includes / --ldflags --embed would print, read from the interpreter
  # itself (works for a venv, whose bin/ has no python3-config).
  PY_INC=$("$PYTHON" - <<'EOF'
import os, sys, sysconfig
v = sysconfig.get_config_var
if sys.version_info[:2] != (3, 12):
    sys.exit(f"build.sh: PYTHON must be Python 3.12 (tested stack), found {sys.version.split()[0]}")
inc = sysconfig.get_paths()["include"]
if not os.path.exists(os.path.join(inc, "Python.h")):
    sys.exit(f"build.sh: Python.h not found in {inc}; install the Python 3.12 development headers (e.g. python3.12-dev)")
if not v("Py_ENABLE_SHARED"):
    sys.exit("build.sh: this Python has no shared libpython (Py_ENABLE_SHARED=0); use a Python built with --enable-shared")
print(f"-I{inc} -I{sysconfig.get_paths()['platinclude']}")
EOF
)
  PY_LIBS=$("$PYTHON" - <<'EOF'
import os, sys, sysconfig
v = sysconfig.get_config_var
libdir, libpl, ldver = v("LIBDIR"), v("LIBPL"), v("LDVERSION")
flags = []
if libdir: flags.append(f"-L{libdir}")
if libpl and libpl != libdir: flags.append(f"-L{libpl}")
flags.append(f"-lpython{ldver}")
flags += (v("LIBS") or "").split() + (v("SYSLIBS") or "").split()
if libdir and os.path.exists(os.path.join(libdir, v("LDLIBRARY") or "")):
    flags.append(f"-Xlinker -rpath={libdir}")   # find libpython at run time without LD_LIBRARY_PATH
print(" ".join(flags))
EOF
)
fi
INC="-I./ $PY_INC"
LIBS="-lcublas -lcusolver -lcufft $PY_LIBS"
OUT="$BASE/gpumd-mace"

# --- patch (idempotent) --------------------------------------------------------------------------
"$PYTHON" "$BASE/patch_gpumd.py" --gpumd "$GPUMD_SOURCE"

# --- stale objects: a changed configuration stamp triggers one clean rebuild -------------------
SRC="$GPUMD_SOURCE/src"
STAMP="$SRC/.gpumd-mace-build-config"
CONFIG=$(printf 'backend=%s\ncommit=%s\nnvcc=%s\npython=%s\nCFLAGS=%s\nINC=%s\nLIBS=%s\nbridge=%s\n' \
  "gpumd_mace_fast" "$COMMIT" "$(nvcc --version | tail -1)" "$(readlink -f "$PYTHON")" "$CFLAGS" "$INC" "$LIBS" \
  "$(cat "$BASE/mace.cu" "$BASE/mace.cuh" | cksum)")
if [[ ! -f $STAMP ]] || [[ $(cat "$STAMP") != "$CONFIG" ]]; then
  echo "build.sh: build configuration changed or unknown; removing existing objects in $SRC"
  find "$SRC" -name '*.o' -delete -o -name '*.obj' -delete
  rm -f "$SRC/gpumd"
  printf '%s\n' "$CONFIG" > "$STAMP"
fi

# --- compile -------------------------------------------------------------------------------------
cd "$SRC"
nice -n 10 make -j"$MAKE_JOBS" gpumd CUDA_ARCH="-arch=$CUDA_ARCH" CFLAGS="$CFLAGS" INC="$INC" LIBS="$LIBS"
cp gpumd "$OUT"
echo "build.sh: built $OUT ($CUDA_ARCH, GPUMD $COMMIT)"
