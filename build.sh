#!/bin/bash
# Obtain the pinned GPUMD source, patch it for MACE and build ./gpumd-mace.
#
#   usage: GPUMD_SOURCE=/path/to/GPUMD CUDA_ARCH=all bash build.sh
#
# Variables (all optional):
#   GPUMD_SOURCE   checkout (cloned if path is absent)       default: <this dir>/GPUMD
#   PYTHON         runtime interpreter                       default: GPUMD_MACE_ENV/bin/python or ./env/bin/python
#   PYTHON_CONFIG  python3-config of the SAME interpreter    default: derived from PYTHON via sysconfig
#                  (also handles relocated/standalone Pythons; normally not needed)
#   CUDA_ARCH      GPU generations to build for              default: all
#                  all   one binary for V100 to H100: sm_70 sm_75 sm_80 sm_86 sm_89 sm_90, plus PTX so
#                        newer GPUs (e.g. Blackwell) run it too; architectures nvcc lacks are left out
#                  auto  only the GPU(s) visible here (faster build; 'all' if none is visible)
#                  sm_80, or a list such as "sm_80 sm_90" (spaces or commas)
#   MAKE_JOBS      parallel compile jobs, 1..16              default: 4
#   CUDA_MODULE    module to load if nvcc is not in PATH     default: the newest cuda/12.x or
#                                                            cudatoolkit/12.x module the site offers
#
# If nvcc is not in PATH and the machine uses environment modules (Lmod or Tcl), a CUDA 12 module is
# loaded automatically for the build. Load your site's CUDA/compiler modules yourself to choose them.
set -euo pipefail
BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GPUMD_SOURCE=${GPUMD_SOURCE:-$BASE/GPUMD}
PYTHON=${PYTHON:-${GPUMD_MACE_ENV:-$BASE/env}/bin/python}
CUDA_ARCH=${CUDA_ARCH:-all}
MAKE_JOBS=${MAKE_JOBS:-4}
COMMIT=$(tr -d '[:space:]' < "$BASE/gpumd_plugin/gpumd_commit.txt")
export PYTHONNOUSERSITE=1
unset PYTHONHOME

die() { echo "build.sh: $*" >&2; exit 1; }
[[ $# == 0 ]] || die "usage: bash build.sh (configure with environment variables)"
[[ $MAKE_JOBS =~ ^[0-9]+$ && $MAKE_JOBS -ge 1 && $MAKE_JOBS -le 16 ]] || die "MAKE_JOBS must be an integer between 1 and 16"
# No nvcc in PATH: on machines with environment modules, load a CUDA 12 module for this build only.
if ! command -v nvcc >/dev/null; then
  if ! declare -F module >/dev/null && [[ -f ${MODULESHOME:-/nonexistent}/init/bash ]]; then
    set +eu; source "$MODULESHOME/init/bash" >/dev/null 2>&1; set -eu
  fi
  if declare -F module >/dev/null; then
    set +eu
    newest_cuda12() { grep -i -E '^(cuda|cudatoolkit)/12(\.|$)' | sort -V | tail -1; }
    if [[ -z ${CUDA_MODULE:-} ]]; then
      CUDA_MODULE=$(module -t avail 2>&1 | sed 's/(default)//; s/<[^>]*>//g; s/[[:space:]]//g' | newest_cuda12)
      # Lmod hierarchies hide CUDA until a compiler is loaded: search the whole tree.
      [[ -n $CUDA_MODULE ]] || CUDA_MODULE=$(module -t spider 2>&1 | sed 's/[[:space:]]//g' | newest_cuda12)
    fi
    if [[ -n $CUDA_MODULE ]]; then
      echo "build.sh: nvcc not in PATH; loading module $CUDA_MODULE"
      module load "$CUDA_MODULE" >/dev/null 2>&1
      if ! command -v nvcc >/dev/null; then
        # Load the prerequisites (usually a compiler) that Lmod's 'module spider' names for it.
        PREREQ=$(module spider "$CUDA_MODULE" 2>&1 | awk '/You will need to load all module/ {f=1; next} f && NF {$1 = $1; print; exit}')
        [[ -n $PREREQ ]] && echo "build.sh: loading its prerequisites first: $PREREQ"
        module load $PREREQ "$CUDA_MODULE"
      fi
    fi
    set -eu
  fi
fi
command -v nvcc >/dev/null || die "nvcc not found in PATH, and no CUDA 12 module could be loaded; load or install a CUDA 12 toolkit (e.g. 'module load cuda/12.x', or set CUDA_MODULE=<name>)"
NVCC_MAJOR=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
[[ -z $NVCC_MAJOR || $NVCC_MAJOR == 12 ]] || die "nvcc is CUDA $NVCC_MAJOR; the torch wheels use CUDA 12, so load a CUDA 12 toolkit"
# GPU targets: 'all' (default), 'auto' (the visible GPUs) or an explicit list.
ALL_ARCHS="sm_70 sm_75 sm_80 sm_86 sm_89 sm_90"
NVCC_CODES=$(nvcc --list-gpu-code 2>/dev/null || true)
nvcc_supports() { [[ $NVCC_CODES != *sm_* ]] || grep -qx "${1%a}" <<<"$NVCC_CODES"; }
if [[ $CUDA_ARCH == auto ]]; then
  CAPS=""
  if command -v nvidia-smi >/dev/null; then
    CAPS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | grep -E '^[0-9]+$' | sort -u || true)
  fi
  if [[ -z $CAPS ]]; then
    echo "build.sh: CUDA_ARCH=auto but no GPU is visible (e.g. a login node, or nvidia-smi too old); building for all GPU generations"
    CUDA_ARCH=all
  else
    CUDA_ARCH=$(sed 's/^/sm_/' <<<"$CAPS" | tr '\n' ' ')
    echo "build.sh: detected the visible GPU(s): $CUDA_ARCH"
  fi
fi
ARCHS=""
if [[ $CUDA_ARCH == all ]]; then
  for a in $ALL_ARCHS; do
    if nvcc_supports "$a"; then ARCHS+="$a "; else echo "build.sh: this nvcc cannot compile for $a; leaving it out"; fi
  done
else
  for a in ${CUDA_ARCH//,/ }; do
    [[ $a =~ ^sm_[0-9]+a?$ ]] || die "CUDA_ARCH must be all, auto, or sm_XX values such as sm_80 or \"sm_80 sm_90\"; got '$a'"
    nvcc_supports "$a" || die "this nvcc cannot compile for $a; it supports: $(echo $NVCC_CODES)"
    ARCHS+="$a "
  done
fi
ARCHS=$(tr ' ' '\n' <<<"$ARCHS" | { grep . || true; } | sort -V -u | tr '\n' ' ')
ARCHS=${ARCHS% }
[[ -n $ARCHS ]] || die "no GPU architecture left to build for (CUDA_ARCH=$CUDA_ARCH)"
# One architecture: -arch=sm_XX (machine code + PTX). Several: one -gencode each, plus PTX of the newest.
if [[ $ARCHS != *' '* ]]; then
  ARCH_FLAGS="-arch=$ARCHS"
else
  ARCH_FLAGS=""
  for a in $ARCHS; do ARCH_FLAGS+="-gencode arch=compute_${a#sm_},code=$a "; done
  NEWEST=${ARCHS##* }
  [[ $NEWEST == *a ]] || ARCH_FLAGS+="-gencode arch=compute_${NEWEST#sm_},code=compute_${NEWEST#sm_}"
  ARCH_FLAGS=${ARCH_FLAGS% }
fi
echo "build.sh: building for $ARCHS"
if [[ " $ARCHS " == *" sm_70 "* ]]; then
  echo "build.sh: note: on V100 (sm_70) MACE runs with accel=none (e3nn) and compile=off automatically; cuEquivariance needs sm_75 or newer"
  ARCH_FLAGS+=" -Wno-deprecated-gpu-targets"   # CUDA 12 warns on every file that sm_70 is deprecated
fi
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
CFLAGS="-std=c++17 -O3 $ARCH_FLAGS -DUSE_MACE"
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
# Relocatable Pythons (e.g. the standalone CPython install.sh downloads) still report their build-time
# prefix (/install), so LIBDIR/LIBPL name folders that do not exist. Map those onto the real prefix.
old_prefix, real_prefix = v("prefix"), sys.base_prefix
def relocate(path):
    if path and old_prefix and not os.path.exists(path) and path.startswith(old_prefix):
        return real_prefix + path[len(old_prefix):]
    return path
libdir, libpl = relocate(libdir), relocate(libpl)
if not (libdir and os.path.exists(os.path.join(libdir, v("LDLIBRARY") or ""))):
    sys.exit(f"build.sh: cannot find {v('LDLIBRARY')} of {sys.executable} (looked in {libdir}); set PYTHON_CONFIG")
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
"$PYTHON" "$BASE/gpumd_plugin/patch_gpumd.py" --gpumd "$GPUMD_SOURCE"

# --- stale objects: a changed configuration stamp triggers one clean rebuild -------------------
SRC="$GPUMD_SOURCE/src"
STAMP="$SRC/.gpumd-mace-build-config"
CONFIG=$(printf 'backend=%s\ncommit=%s\nnvcc=%s\npython=%s\nCFLAGS=%s\nINC=%s\nLIBS=%s\nbridge=%s\n' \
  "gpumd_mace.backend" "$COMMIT" "$(nvcc --version | tail -1)" "$(readlink -f "$PYTHON")" "$CFLAGS" "$INC" "$LIBS" \
  "$(cat "$BASE/gpumd_plugin/mace.cu" "$BASE/gpumd_plugin/mace.cuh" | cksum)")
if [[ ! -f $STAMP ]] || [[ $(cat "$STAMP") != "$CONFIG" ]]; then
  echo "build.sh: build configuration changed or unknown; removing existing objects in $SRC"
  find "$SRC" -name '*.o' -delete -o -name '*.obj' -delete
  rm -f "$SRC/gpumd"
  printf '%s\n' "$CONFIG" > "$STAMP"
fi

# --- compile -------------------------------------------------------------------------------------
cd "$SRC"
nice -n 10 make -j"$MAKE_JOBS" gpumd CUDA_ARCH="$ARCH_FLAGS" CFLAGS="$CFLAGS" INC="$INC" LIBS="$LIBS"
cp gpumd "$OUT"
echo "build.sh: built $OUT ($ARCHS, GPUMD $COMMIT)"
