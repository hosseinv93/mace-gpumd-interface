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
    for name in ('build.sh', 'gpumd_commit.txt', 'mace.cu', 'mace.cuh'):
        shutil.copy(ROOT / name, tmp_path)
    commit = (tmp_path / 'gpumd_commit.txt').read_text().strip()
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
    (tmp_path / 'patch_gpumd.py').write_text('import os\nwith open(os.environ["TEST_LOG"], "a") as f: f.write("patch\\n")\n')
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
    for name in ('install.sh', 'requirements.txt', 'requirements-gpu-nl.txt'):
        shutil.copy(ROOT / name, tmp_path)
    # Emulate Python/pip, including the dependency resolver following -r includes.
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
        assert '-r requirements-gpu-nl.txt' in req.read_text()
        assert 'nvalchemi-toolkit-ops==' in (req.parent / 'requirements-gpu-nl.txt').read_text()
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
