"""Exercise setup orchestration and checkout safety without downloads or CUDA."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def executable(path, source):
    path.write_text(source)
    path.chmod(0o755)


def environment(tmp_path):
    env = os.environ.copy()
    for name in ('PYTHON', 'PYTHON_CONFIG', 'GPUMD_SOURCE', 'GPUMD_MACE_ENV', 'CUDA_ARCH', 'MAKE_JOBS'):
        env.pop(name, None)
    env['TEST_LOG'] = str(tmp_path / 'calls.txt')
    return env


@pytest.mark.parametrize('custom_env', [False, True])
def test_setup_installs_then_builds_with_runtime_python(tmp_path, custom_env):
    shutil.copy(ROOT / 'setup.sh', tmp_path)
    executable(tmp_path / 'install.sh', '#!/bin/bash\nprintf "install:%s\\n" "$PYTHON" >> "$TEST_LOG"\n')
    executable(tmp_path / 'build.sh', '#!/bin/bash\nprintf "build:%s\\n" "$PYTHON" >> "$TEST_LOG"\n')
    env = environment(tmp_path)
    env['PYTHON'] = '/base/python3.12'
    runtime = tmp_path / ('custom env' if custom_env else 'env')
    if custom_env:
        env['GPUMD_MACE_ENV'] = str(runtime)
    subprocess.run(['bash', str(tmp_path / 'setup.sh')], env=env, check=True, capture_output=True)
    assert Path(env['TEST_LOG']).read_text().splitlines() == [
        'install:/base/python3.12', f'build:{runtime}/bin/python']


def test_setup_stops_if_installation_fails(tmp_path):
    shutil.copy(ROOT / 'setup.sh', tmp_path)
    executable(tmp_path / 'install.sh', '#!/bin/bash\nexit 23\n')
    executable(tmp_path / 'build.sh', '#!/bin/bash\ntouch "$TEST_LOG"\n')
    env = environment(tmp_path)
    result = subprocess.run(['bash', str(tmp_path / 'setup.sh')], env=env, capture_output=True)
    assert result.returncode == 23
    assert not Path(env['TEST_LOG']).exists()


@pytest.mark.parametrize('state', ['absent', 'pinned', 'wrong_revision', 'invalid_directory'])
def test_build_clones_only_new_paths_and_preserves_existing_revisions(tmp_path, state):
    shutil.copy(ROOT / 'build.sh', tmp_path)
    (tmp_path / 'gpumd_plugin').mkdir()
    for name in ('gpumd_commit.txt', 'mace.cu', 'mace.cuh'):
        shutil.copy(ROOT / 'gpumd_plugin' / name, tmp_path / 'gpumd_plugin')
    commit = (tmp_path / 'gpumd_plugin' / 'gpumd_commit.txt').read_text().strip()
    source = tmp_path / 'GPUMD'
    if state != 'absent':
        source.mkdir()
        if state != 'invalid_directory':
            (source / 'src').mkdir()
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    executable(bin_dir / 'nvcc', '#!/bin/bash\necho "mock nvcc"\n')
    executable(bin_dir / 'git', '''#!/bin/bash
printf 'git:%s\n' "$*" >> "$TEST_LOG"
if [[ $1 == clone ]]; then
  mkdir -p "$3/src"
elif [[ $3 == rev-parse ]]; then
  printf '%s\n' "$TEST_HEAD"
fi
''')
    executable(bin_dir / 'make', '#!/bin/bash\necho make >> "$TEST_LOG"\ntouch gpumd\n')
    executable(tmp_path / 'python-config', '#!/bin/bash\nif [[ $1 == --includes ]]; then\n  "$PYTHON" -c \'import sysconfig; print("-I" + sysconfig.get_paths()["include"])\'\nelse\n  echo -lpython\nfi\n')
    (tmp_path / 'gpumd_plugin' / 'patch_gpumd.py').write_text('import os\nwith open(os.environ["TEST_LOG"], "a") as f: f.write("patch\\n")\n')
    env = environment(tmp_path)
    env.update(PATH=str(bin_dir) + os.pathsep + env['PATH'], PYTHON=sys.executable,
               PYTHON_CONFIG=str(tmp_path / 'python-config'), TEST_HEAD=commit if state != 'wrong_revision' else 'wrong')
    result = subprocess.run(['bash', str(tmp_path / 'build.sh')], env=env, text=True, capture_output=True)
    calls = Path(env['TEST_LOG']).read_text() if Path(env['TEST_LOG']).exists() else ''
    if state in ('absent', 'pinned'):
        assert result.returncode == 0, result.stderr
        assert (tmp_path / 'gpumd-mace').exists()
        assert 'patch\nmake\n' in calls
        if state == 'absent':
            assert 'git:clone https://github.com/brucefan1983/GPUMD.git' in calls
            assert f'checkout --detach {commit}' in calls
        else:
            assert 'git:clone ' not in calls and ' checkout ' not in calls
    else:
        assert result.returncode != 0
        assert 'git:clone ' not in calls and ' checkout ' not in calls and 'patch' not in calls.splitlines()
        assert not (tmp_path / 'gpumd-mace').exists()


@pytest.mark.parametrize('fail_at', ['', 'install', 'import'])
def test_installer_requires_gpu_list_and_propagates_failures(tmp_path, fail_at):
    for name in ('install.sh', 'requirements.txt'):
        shutil.copy(ROOT / name, tmp_path)
    # Emulate Python/pip.
    fake = tmp_path / 'python3.12'
    executable(fake, f'#!{sys.executable}\n' + '''
import os, pathlib, sys
args = sys.argv[1:]
log = pathlib.Path(os.environ['TEST_LOG'])
def record(s):
    with log.open('a') as f: f.write(s + '\\n')
if args == ['-']:
    sys.stdin.read()  # platform/header preflight is not a CUDA installation test
elif args[:2] == ['-m', 'venv']:
    target = pathlib.Path(args[2]) / 'bin' / 'python'
    target.parent.mkdir(parents=True)
    target.symlink_to(pathlib.Path(__file__).resolve())
elif args[0] == '-c':
    if 'sys.version_info' in args[1]: print('3.12')
    elif 'batch_cell_list' in args[1]:
        record('import-alchemiops')
        if os.environ['TEST_FAIL'] == 'import': sys.exit(19)
elif args[:2] == ['-m', 'pip']:
    if '-r' in args:
        req = pathlib.Path(args[args.index('-r') + 1])
        assert 'nvalchemi-toolkit-ops==' in req.read_text() and 'warp-lang==' in req.read_text()
        record('install-alchemiops')
        if os.environ['TEST_FAIL'] == 'install': sys.exit(17)
    elif 'freeze' in args: print('mock-packages')
''')
    env = environment(tmp_path)
    env.update(PYTHON=str(fake), TEST_FAIL=fail_at, WITH_GPU_NL='0')
    result = subprocess.run(['bash', str(tmp_path / 'install.sh')], env=env, text=True, capture_output=True)
    calls = Path(env['TEST_LOG']).read_text()
    assert 'install-alchemiops' in calls  # the old opt-out no longer skips it
    if fail_at:
        assert result.returncode == (17 if fail_at == 'install' else 19)
        assert 'environment ready' not in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert 'import-alchemiops' in calls
        assert 'environment ready' in result.stdout


FAKE_MODULE = r'''() {
  case "$1" in
    -t) if [[ $2 == avail ]]; then printf 'gcc/13\n'; else printf 'cuda/11.8\ncuda/12.4.1\ncuda/12.10.0\njulia-cuda/5\ncuda/13.0\n'; fi ;;
    spider) printf '    You will need to load all module(s) on any one of the lines below before the "%s" module is available to load.\n\n      gcc/14 \n \n' "$2" ;;
    load) echo "module load ${*:2}" >> "$TEST_LOG"
          if [[ " $* " == *" gcc/14 "* ]]; then export PATH="$TEST_CUDA_BIN:$PATH"; fi ;;
  esac
}'''


@pytest.mark.parametrize('modules', [True, False])
def test_build_loads_a_cuda12_module_when_nvcc_is_missing(tmp_path, modules):
    if shutil.which('nvcc', path='/usr/bin:/bin'):
        pytest.skip('a system nvcc in /usr/bin would be found first')
    shutil.copy(ROOT / 'build.sh', tmp_path)
    (tmp_path / 'gpumd_plugin').mkdir()
    for name in ('gpumd_commit.txt', 'mace.cu', 'mace.cuh'):
        shutil.copy(ROOT / 'gpumd_plugin' / name, tmp_path / 'gpumd_plugin')
    (tmp_path / 'gpumd_plugin' / 'patch_gpumd.py').write_text('import os\nwith open(os.environ["TEST_LOG"], "a") as f: f.write("patch\\n")\n')
    bin_dir, cuda_bin = tmp_path / 'bin', tmp_path / 'cuda' / 'bin'
    bin_dir.mkdir()
    cuda_bin.mkdir(parents=True)
    executable(cuda_bin / 'nvcc', '#!/bin/bash\necho "Cuda compilation tools, release 12.10, V12.10.0"\n')
    executable(bin_dir / 'git', '''#!/bin/bash
printf 'git:%s\n' "$*" >> "$TEST_LOG"
if [[ $1 == clone ]]; then
  mkdir -p "$3/src"
elif [[ $3 == rev-parse ]]; then
  printf '%s\n' "$TEST_HEAD"
fi
''')
    executable(bin_dir / 'make', '#!/bin/bash\necho make >> "$TEST_LOG"\ntouch gpumd\n')
    executable(tmp_path / 'python-config', '#!/bin/bash\nif [[ $1 == --includes ]]; then\n  "$PYTHON" -c \'import sysconfig; print("-I" + sysconfig.get_paths()["include"])\'\nelse\n  echo -lpython\nfi\n')
    env = environment(tmp_path)
    for name in list(env):  # no site module system, no nvcc in PATH
        if name.startswith('BASH_FUNC_') or name in ('BASH_ENV', 'MODULESHOME', 'CUDA_MODULE'):
            env.pop(name)
    env.update(PATH=str(bin_dir) + ':/usr/bin:/bin', PYTHON=sys.executable, TEST_CUDA_BIN=str(cuda_bin),
               TEST_HEAD=(tmp_path / 'gpumd_plugin' / 'gpumd_commit.txt').read_text().strip(),
               PYTHON_CONFIG=str(tmp_path / 'python-config'))
    if modules:
        env['BASH_FUNC_module%%'] = FAKE_MODULE
    result = subprocess.run(['bash', str(tmp_path / 'build.sh')], env=env, text=True, capture_output=True)
    calls = Path(env['TEST_LOG']).read_text() if Path(env['TEST_LOG']).exists() else ''
    if modules:
        assert result.returncode == 0, result.stderr
        # newest 12.x (not 11.8, 13.0 or julia-cuda); hidden in the hierarchy, so its prerequisite is loaded too
        assert 'module load cuda/12.10.0\nmodule load gcc/14 cuda/12.10.0\n' in calls
        assert 'loading its prerequisites first: gcc/14\n' in result.stdout
        assert 'patch\nmake\n' in calls and (tmp_path / 'gpumd-mace').exists()
    else:
        assert result.returncode != 0
        assert 'no CUDA 12 module could be loaded' in result.stderr
        assert calls == '' and not (tmp_path / 'gpumd-mace').exists()


def test_installer_skips_a_wrapper_script_python_on_path(tmp_path):
    """A python3.12 that is a shell wrapper (Tykky, Apptainer, pyenv) is not used; the standalone one is."""
    shutil.copy(ROOT / 'install.sh', tmp_path)
    shutil.copy(ROOT / 'requirements.txt', tmp_path)
    wrapper_dir = tmp_path / 'wrapper'
    wrapper_dir.mkdir()
    executable(wrapper_dir / 'python3.12', '#!/bin/bash\necho wrapper-used >> "$TEST_LOG"\nexec python3 "$@"\n')
    standalone = tmp_path / 'standalone' / 'bin' / 'python3.12'  # already "downloaded": no network needed
    standalone.parent.mkdir(parents=True)
    executable(standalone, f'#!{sys.executable}\n' + '''
import os, pathlib, sys
args = sys.argv[1:]
if args == ['-']:
    sys.stdin.read()
elif args[:2] == ['-m', 'venv']:
    target = pathlib.Path(args[2]) / 'bin' / 'python'
    target.parent.mkdir(parents=True)
    target.symlink_to(pathlib.Path(__file__).resolve())
elif args[0] == '-c' and 'sys.version_info' in args[1]:
    print('3.12')
elif args[:2] == ['-m', 'pip'] and 'freeze' in args:
    print('mock-packages')
''')
    env = environment(tmp_path)
    env.pop('PYTHON', None)
    env.update(PATH=str(wrapper_dir) + os.pathsep + env['PATH'], GPUMD_MACE_PYTHON_DIR=str(standalone.parent.parent))
    result = subprocess.run(['bash', str(tmp_path / 'install.sh')], env=env, text=True, capture_output=True)
    log = Path(env['TEST_LOG']).read_text() if Path(env['TEST_LOG']).exists() else ''
    assert result.returncode == 0, result.stderr
    assert 'is a wrapper script' in result.stderr
    assert 'wrapper-used' not in log
    assert 'environment ready' in result.stdout


ALL_FLAGS = ('-gencode arch=compute_70,code=sm_70 -gencode arch=compute_75,code=sm_75 '
             '-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 '
             '-gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 '
             '-gencode arch=compute_90,code=compute_90 -Wno-deprecated-gpu-targets')


@pytest.mark.parametrize('cuda_arch, gpus, nvcc_codes, expected', [
    (None, '', 'sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 sm_100', ALL_FLAGS),        # default: all
    ('all', '9.0', 'sm_70 sm_75 sm_80 sm_86 sm_89 sm_90', ALL_FLAGS),           # all, even on a GPU node
    (None, '', 'sm_75 sm_80 sm_86 sm_89 sm_90',                                  # nvcc without sm_70
     ALL_FLAGS.replace('-gencode arch=compute_70,code=sm_70 ', '').replace(' -Wno-deprecated-gpu-targets', '')),
    ('auto', '9.0', 'sm_80 sm_90', '-arch=sm_90'),                               # one visible GPU type
    ('auto', '8.0\n9.0\n8.0', 'sm_80 sm_90', '-gencode arch=compute_80,code=sm_80 '
     '-gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90'),
    ('auto', '', 'sm_70 sm_75 sm_80 sm_86 sm_89 sm_90', ALL_FLAGS),             # auto without a GPU
    ('sm_80', '', 'sm_80 sm_90', '-arch=sm_80'),
    ('sm_90,sm_70', '', 'sm_70 sm_90', '-gencode arch=compute_70,code=sm_70 '
     '-gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 -Wno-deprecated-gpu-targets'),
    ('sm_100', '', 'sm_80 sm_90', 'error: this nvcc cannot compile for sm_100'),
    ('ampere', '', 'sm_80 sm_90', 'error: CUDA_ARCH must be all, auto, or sm_XX'),
])
def test_build_cuda_arch_selection(tmp_path, cuda_arch, gpus, nvcc_codes, expected):
    shutil.copy(ROOT / 'build.sh', tmp_path)
    (tmp_path / 'gpumd_plugin').mkdir()
    for name in ('gpumd_commit.txt', 'mace.cu', 'mace.cuh'):
        shutil.copy(ROOT / 'gpumd_plugin' / name, tmp_path / 'gpumd_plugin')
    (tmp_path / 'gpumd_plugin' / 'patch_gpumd.py').write_text('')
    commit = (tmp_path / 'gpumd_plugin' / 'gpumd_commit.txt').read_text().strip()
    (tmp_path / 'GPUMD' / 'src').mkdir(parents=True)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    codes = '\\n'.join(nvcc_codes.split())
    executable(bin_dir / 'nvcc', f'#!/bin/bash\nif [[ $1 == --list-gpu-code ]]; then printf "{codes}\\n"; '
                                 'else echo "Cuda compilation tools, release 12.9, V12.9.86"; fi\n')
    executable(bin_dir / 'nvidia-smi', f'#!/bin/bash\nprintf "{gpus}"\n')  # '' = no GPU visible
    executable(bin_dir / 'git', f'#!/bin/bash\n[[ $3 == rev-parse ]] && echo {commit}\nexit 0\n')
    executable(bin_dir / 'make', '#!/bin/bash\nfor a in "$@"; do [[ $a == CUDA_ARCH=* ]] && echo "${a#CUDA_ARCH=}" > "$TEST_LOG"; done\ntouch gpumd\n')
    executable(tmp_path / 'python-config', '#!/bin/bash\nif [[ $1 == --includes ]]; then\n  "$PYTHON" -c \'import sysconfig; print("-I" + sysconfig.get_paths()["include"])\'\nelse\n  echo -lpython\nfi\n')
    env = environment(tmp_path)
    env.update(PATH=str(bin_dir) + os.pathsep + env['PATH'], PYTHON=sys.executable,
               PYTHON_CONFIG=str(tmp_path / 'python-config'))
    if cuda_arch is not None:
        env['CUDA_ARCH'] = cuda_arch
    result = subprocess.run(['bash', str(tmp_path / 'build.sh')], env=env, text=True, capture_output=True)
    if expected.startswith('error: '):
        assert result.returncode != 0 and expected[7:] in result.stderr
        assert not (tmp_path / 'gpumd-mace').exists()
    else:
        assert result.returncode == 0, result.stderr
        assert Path(env['TEST_LOG']).read_text().strip() == expected
        assert ('V100 (sm_70)' in result.stdout) == ('sm_70' in expected)
