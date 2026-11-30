#!/usr/bin/env python
"""Time and check the backend without GPUMD, on any ASE-readable structure.

SPDX-License-Identifier: LGPL-3.0-or-later

Drives MACEBackend exactly like mace.cu does (GPUMD array layout, GPUMD-style wrapping of the
positions every step) along a synthetic trajectory, prints the time per call for the requested
settings and compares energies, forces and the total virial against an independent float64 ASE
MACECalculator at a few frames.

The motion is thermal-like, not a random walk: every frame is the input structure plus
independent uniform displacements of amplitude --displacement (default 0.05 A, about the
300 K vibration amplitude of a solid), optionally plus a uniform drift of --drift A per step
along x that carries atoms across the periodic boundary and forces Verlet rebuilds. A random
walk would soon put atoms on top of each other and produce meaningless, huge forces.

Examples (run with the interface environment, PYTHONPATH containing the repository):

    python tools/benchmark_backend.py examples/nacl/model.xyz examples/nacl/run.in
    python tools/benchmark_backend.py nacl.xyz run.in --steps 300 --settings \\
        "graph=on compile=off" "graph=off compile=off" \\
        "graph=on compile=default" "graph=off compile=default" \\
        "graph=on compile=default dtype=float32"

Each --settings string is appended to the MACE options (later keys win), so one run compares
several configurations on the same structure. Species order comes from the potential settings.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpumd_mace_fast import MACEBackend, parse_settings, settings_tokens, _VIRIAL_ORDER  # noqa: E402


def gpumd_wrap(positions, cell, pbc):
    frac = positions @ np.linalg.inv(cell)
    for k in range(3):
        if pbc[k]:
            frac[:, k] = np.where(frac[:, k] < 0.0, frac[:, k] + 1.0, frac[:, k])
            frac[:, k] = np.where(frac[:, k] > 1.0, frac[:, k] - 1.0, frac[:, k])
    return frac @ cell


def reference(model_path, atoms_list, device):
    from mace.calculators import MACECalculator
    calc = MACECalculator(model_paths=str(model_path), device=device, default_dtype='float64')
    out = []
    for atoms in atoms_list:
        a = atoms.copy()
        a.calc = calc
        e, f = a.get_potential_energies(), a.get_forces()
        # Total virial W = -dE/d(strain) with the physical boundary conditions. MACECalculator divides
        # the virial by the volume of the cell it builds internally (it replaces vectors of non-periodic
        # directions), so undo that normalisation with the same internal cell.
        stress = a.get_stress(voigt=False)
        internal_cell = calc._atoms_to_batch(a)['cell'].reshape(-1, 3, 3)[0]
        w = -stress * float(torch.linalg.det(internal_cell).abs())
        out.append((e, f, w))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('structure', help='ASE-readable structure (e.g. GPUMD model.xyz)')
    parser.add_argument('settings_file', help='run.in with inline MACE settings, or a legacy settings file')
    parser.add_argument('--settings', nargs='*', default=[''], help='option strings appended to the MACE settings')
    parser.add_argument('--steps', type=int, default=200, help='timed calls per configuration')
    parser.add_argument('--warm', type=int, default=20, help='untimed calls before timing')
    parser.add_argument('--displacement', type=float, default=0.05,
                        help='amplitude of the per-frame thermal-like displacements in A (0 keeps the structure fixed)')
    parser.add_argument('--drift', type=float, default=0.0,
                        help='uniform translation along x per step in A; exercises wrapping and Verlet rebuilds')
    parser.add_argument('--check-frames', type=int, default=3, help='frames compared with the ASE reference')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    overrides = sorted(k for k, v in os.environ.items() if k.startswith('GPUMD_MACE_') and v.strip())
    if overrides:
        print('WARNING: environment overrides may override --settings: ' + ', '.join(overrides), flush=True)
    from ase.io import read
    atoms = read(args.structure)
    symbols, model_path, _ = parse_settings(args.settings_file)
    base_line, _ = settings_tokens(args.settings_file)
    types = np.array([symbols.index(s) for s in atoms.get_chemical_symbols()], dtype=np.int32)
    n, cell, pbc = len(atoms), atoms.cell.array, [bool(p) for p in atoms.pbc]
    rng = np.random.default_rng(0)
    total = args.warm + args.steps
    frames = []
    for i in range(total):
        noise = rng.uniform(-args.displacement, args.displacement, (n, 3)) if args.displacement > 0 else 0.0
        drift = np.array([args.drift * i, 0.0, 0.0])
        frames.append(gpumd_wrap(atoms.positions + noise + drift, cell, pbc))
    check_idx = sorted(set(np.linspace(0, total - 1, args.check_frames, dtype=int).tolist()))
    ref_atoms = []
    for i in check_idx:
        a = atoms.copy()
        a.positions = frames[i]
        ref_atoms.append(a)
    print(f'reference: ASE MACECalculator float64 on {args.device} for frames {check_idx}', flush=True)
    refs = reference(model_path, ref_atoms, args.device)
    dev = torch.device(args.device)
    inverse = np.argsort(_VIRIAL_ORDER)
    print(f'{n} atoms, cell diag {np.diag(cell).round(2).tolist()}, pbc {pbc}, {total} calls per configuration\n')
    frames_dev = torch.tensor(np.stack(frames), device=dev)   # positions already on the device, as in GPUMD
    options = [t for t in base_line[2 + len(symbols):] if '=' in t]
    for extra in args.settings:
        tokens = ['mace', str(len(symbols)), *symbols, str(model_path.resolve()), *options, *extra.split()]
        backend = MACEBackend(tokens, '', n, device=dev)
        t_types = torch.tensor(types, device=dev)
        pos = torch.zeros((3, n), device=dev, dtype=torch.float64)
        e = torch.zeros(n, device=dev, dtype=torch.float64)
        f = torch.zeros((3, n), device=dev, dtype=torch.float64)
        v = torch.zeros((9, n), device=dev, dtype=torch.float64)
        backend.set_box(tuple(cell.T.reshape(-1).tolist()), *[int(p) for p in pbc])
        errors = []
        times = []
        for i in range(total):
            pos.copy_(frames_dev[i].T)
            e.zero_(); f.zero_(); v.zero_()
            if i >= args.warm and dev.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            backend.compute_tensors(t_types, pos, e, f, v)
            if i >= args.warm:
                if dev.type == 'cuda':
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            if i in check_idx:
                e_ref, f_ref, w_ref = refs[check_idx.index(i)]
                w = v.sum(1).cpu().numpy()[inverse].reshape(3, 3)
                errors.append((np.abs(e.cpu().numpy() - e_ref).max(), np.abs(f.T.cpu().numpy() - f_ref).max(),
                               np.abs(w - w_ref).max(), np.abs(f_ref).max()))
        times = np.array(times) * 1e3
        err = np.array(errors).max(0)
        print(f'settings "{extra or "(input defaults)"}": {times.mean():.3f} ms/call mean, '
              f'{np.median(times):.3f} median, {times.min():.3f} min | {backend.rebuilds} rebuilds, '
              f'{backend.recaptures} captures, graph {"on" if backend.use_graph else "off"}, '
              f'{backend.n_edges}/{backend.edge_budget} edges | vs float64 ASE: max |dE| {err[0]:.2e} eV/atom, '
              f'|dF| {err[1]:.2e} eV/A ({err[1] / max(err[3], 1e-300):.1e} of max |F| = {err[3]:.3g} eV/A), '
              f'|dW| {err[2]:.2e} eV\n', flush=True)
        del backend
        if dev.type == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
