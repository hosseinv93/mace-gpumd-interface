"""GPUs older than compute capability 7.5 (V100): accel, compile and nl adapt automatically."""
from pathlib import Path

import pytest
import torch
from ase.io import read

from gpumd_mace import backend as backend_module
from gpumd_mace.backend import MACEBackend, settings_for_gpu

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'nacl'


def never_called():
    raise AssertionError('the alchemiops probe must not run here')


@pytest.mark.parametrize('capability', [(7, 5), (8, 0), (9, 0), (12, 0)])
def test_new_gpus_keep_the_settings(capability):
    opt = {'accel': 'cueq', 'compile': 'default', 'nl': 'alchemiops'}
    assert settings_for_gpu(opt, capability, never_called) == []
    assert opt == {'accel': 'cueq', 'compile': 'default', 'nl': 'alchemiops'}


@pytest.mark.parametrize('alchemiops_runs, nl', [(True, 'alchemiops'), (False, 'torch')])
def test_v100_switches_to_e3nn_without_compile_and_keeps_a_working_list(alchemiops_runs, nl):
    opt = {'accel': 'cueq', 'compile': 'default', 'nl': 'alchemiops'}
    notes = settings_for_gpu(opt, (7, 0), lambda: alchemiops_runs)
    assert opt == {'accel': 'none', 'compile': 'off', 'nl': nl}
    assert 'accel=none' in notes[0] and 'compile=off' in notes[1]
    assert len(notes) == (2 if alchemiops_runs else 3)


def test_v100_turns_off_every_compile_mode():
    opt = {'accel': 'none', 'compile': 'max-autotune-no-cudagraphs', 'nl': 'torch'}
    assert len(settings_for_gpu(opt, (7, 0), never_called)) == 1
    assert opt['compile'] == 'off'


def test_v100_leaves_other_choices_alone():
    opt = {'accel': 'oeq', 'compile': 'off', 'nl': 'torch'}
    assert settings_for_gpu(opt, (7, 0), never_called) == []
    assert opt == {'accel': 'oeq', 'compile': 'off', 'nl': 'torch'}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('alchemiops_runs', [True, False])
def test_backend_on_a_gpu_reported_as_v100(monkeypatch, capsys, alchemiops_runs):
    """The real backend on this GPU, told that it is a V100."""
    monkeypatch.setattr(backend_module.torch.cuda, 'get_device_capability', lambda device=None: (7, 0))
    if not alchemiops_runs:
        monkeypatch.setattr(backend_module, '_alchemiops_runs_on', lambda device: False)
    n = len(read(EXAMPLE / 'model.xyz'))
    tokens = ['mace', '2', 'Na', 'Cl', str(EXAMPLE / 'trained.model'), 'graph=off']  # compile left at default
    backend = MACEBackend(tokens, '', n, device='cuda', guard_run_in=False)
    out = capsys.readouterr().out
    assert backend.accel == 'none' and 'accel=none (e3nn' in out
    assert not backend.compiled and 'using compile=off' in out and 'torch.compile enabled' not in out
    assert backend.nl_name == ('alchemiops' if alchemiops_runs else 'torch')
    assert ('using nl=torch' in out) == (not alchemiops_runs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_alchemiops_probe_runs_on_this_gpu():
    assert backend_module._alchemiops_runs_on(torch.device('cuda'))
