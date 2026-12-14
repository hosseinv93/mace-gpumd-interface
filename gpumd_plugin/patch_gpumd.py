#!/usr/bin/env python3
"""Register the MACE potential in the pinned GPUMD checkout and refresh thermo output for heat_nhc.

SPDX-License-Identifier: LGPL-3.0-or-later

Five upstream files are edited:
  src/force/force.cu          registers inline and legacy file-based MACE settings
  src/model/read_xyz.cu       reads inline species and legacy MACE file options
  src/utilities/read_file.cu  recognises inline MACE as non-charge for trajectory output
  src/utilities/compact_nep.cu skips inline MACE during NEP potential-file discovery
  src/measure/dump_thermo.cu  refreshes thermo.out for heat_nhc at dump time
and mace.cu / mace.cuh are copied into src/force/. Every edit is validated before anything is
written, and a second run changes nothing.
"""
from pathlib import Path
import argparse
import subprocess

THERMO_REFRESH = '''  // HEAT_NHC integrates local reservoirs without refreshing global thermo.
  // Recompute observables at dump time; this does not change forces or dynamics.
  if (integrate.get_type() == EnsembleType::HEAT_NHC) {
    integrate.find_thermo(
      box.get_volume(), group, atom.mass, atom.potential_per_atom,
      atom.velocity_per_atom, atom.virial_per_atom, gpu_thermo);
  }

'''

REGISTRATION = '''#ifdef USE_MACE
  if (strcmp(potential_name, "mace") == 0) {
    // potential mace.txt            (model path and options inside mace.txt)
    // potential mace.txt model.file (legacy two-argument form)
    potential.reset(new MACE(tokens[1].c_str(), num_param == 3 ? tokens[2].c_str() : "", number_of_atoms));
  } else
#endif
'''

INLINE_FORCE_ANCHOR = '  if (num_param != 2 && num_param != 3) {\n'
INLINE_FORCE = '''#ifdef USE_MACE
  // GPUMD-MACE inline settings: no potential/settings file is opened.
  if (num_param >= 2 && tokens[1] == "mace") {
    if (!potentials.empty()) {
      PRINT_INPUT_ERROR("Multiple potentials may only be used with NEP potentials.\\n");
    }
    std::string settings;
    for (size_t i = 1; i < tokens.size(); ++i) {
      if (i > 1) settings += " ";
      settings += tokens[i];
    }
    std::unique_ptr<Potential> potential(new MACE(settings.c_str(), "", number_of_atoms, true));
    potential->N1 = 0;
    potential->N2 = number_of_atoms;
    potentials.push_back(std::move(potential));
    has_non_nep = true;
    return;
  }
#endif
'''

INLINE_READER_ANCHOR = 'void initialize_position(\n'
INLINE_READER = '''// GPUMD-MACE: read inline species before opening the structure.
std::vector<std::string> get_atom_symbols(const RunInput& run_input)
{
#ifdef USE_MACE
  const std::vector<std::string>* command = nullptr;
  for (const auto& line : run_input.lines()) {
    if (line.tokens.size() >= 2 && line.tokens[0] == "potential") command = &line.tokens;
  }
  if (command && (*command)[1] == "mace") {
    const auto& tokens = *command;
    if (tokens.size() < 5) {
      PRINT_INPUT_ERROR("Use: potential mace <ntypes> <symbols> <model> [options].\\n");
    }
    const int ntypes = get_int_from_token(tokens[2], __FILE__, __LINE__);
    if (ntypes <= 0 || static_cast<size_t>(ntypes) > tokens.size() - 4) {
      PRINT_INPUT_ERROR("Inline MACE species count is invalid or the model path is missing.\\n");
    }
    if (tokens[3 + ntypes].find('=') != std::string::npos) {
      PRINT_INPUT_ERROR("Inline MACE model path must follow the species, before options.\\n");
    }
    return std::vector<std::string>(tokens.begin() + 3, tokens.begin() + 3 + ntypes);
  }
#endif
  auto filename = get_filename_potential(run_input);
  return get_atom_symbols(filename);
}

'''
OLD_SYMBOL_LOOKUP = ('  auto filename_potential = get_filename_potential(run_input);\n'
                     '  atom_symbols = get_atom_symbols(filename_potential);\n')
NEW_SYMBOL_LOOKUP = '  atom_symbols = get_atom_symbols(run_input);\n'

CHARGE_ANCHOR = 'bool is_nep_charge_potential(const std::string& potential_file_name)\n{\n'
CHARGE_PATCH = '''#ifdef USE_MACE
  // Inline MACE is not a NEP charge model; "mace" is a keyword, not a filename.
  if (potential_file_name == "mace") return false;
#endif
'''
COMPACT_ANCHOR = '      files.push_back(line.tokens[1]);\n'
COMPACT_PATCH = '''#ifdef USE_MACE
      // Inline MACE has no potential file to compact.
      if (line.tokens[1] == "mace") continue;
#endif
'''
COMPACT_EMPTY_ANCHOR = '  if (potential_files.size() == 0) {\n'
COMPACT_EMPTY_PATCH = '''#ifdef USE_MACE
    // An inline potential is present even though there is no potential filename.
    for (const auto& line : run_input.lines()) {
      if (line.tokens.size() >= 2 && line.tokens[0] == "potential" && line.tokens[1] == "mace") return;
    }
#endif
'''


def inline_compact_probe(text):
    if COMPACT_PATCH in text:
        if text.count(COMPACT_PATCH) != 1:
            raise ValueError('Duplicate inline MACE compact-NEP probe')
    else:
        if text.count(COMPACT_ANCHOR) != 1:
            raise ValueError('Unsupported compact_nep.cu: use the pinned GPUMD revision')
        text = text.replace(COMPACT_ANCHOR, COMPACT_PATCH + COMPACT_ANCHOR, 1)
    if COMPACT_EMPTY_PATCH in text:
        if text.count(COMPACT_EMPTY_PATCH) != 1:
            raise ValueError('Duplicate inline MACE empty-file-list check')
        return text
    if text.count(COMPACT_EMPTY_ANCHOR) != 1:
        raise ValueError('Unsupported compact_nep.cu empty-file-list check')
    return text.replace(COMPACT_EMPTY_ANCHOR, COMPACT_EMPTY_ANCHOR + COMPACT_EMPTY_PATCH, 1)


def inline_charge_probe(text):
    if CHARGE_PATCH in text:
        if text.count(CHARGE_PATCH) != 1:
            raise ValueError('Duplicate inline MACE charge probe')
        return text
    if text.count(CHARGE_ANCHOR) != 1:
        raise ValueError('Unsupported read_file.cu: use the pinned GPUMD revision')
    return text.replace(CHARGE_ANCHOR, CHARGE_ANCHOR + CHARGE_PATCH, 1)


def inline_force(text):
    if INLINE_FORCE in text:
        if text.count(INLINE_FORCE) != 1:
            raise ValueError('Duplicate inline MACE dispatch')
        return text
    if text.count(INLINE_FORCE_ANCHOR) != 1:
        raise ValueError('Unsupported inline force.cu: use the pinned GPUMD revision')
    return text.replace(INLINE_FORCE_ANCHOR, INLINE_FORCE + INLINE_FORCE_ANCHOR, 1)


def inline_reader(text):
    if INLINE_READER in text:
        if text.count(INLINE_READER) != 1 or OLD_SYMBOL_LOOKUP in text or text.count(NEW_SYMBOL_LOOKUP) != 1:
            raise ValueError('Incomplete inline MACE species reader')
        return text
    if text.count(INLINE_READER_ANCHOR) != 1 or text.count(OLD_SYMBOL_LOOKUP) != 1:
        raise ValueError('Unsupported inline read_xyz.cu: use the pinned GPUMD revision')
    text = text.replace(INLINE_READER_ANCHOR, INLINE_READER + INLINE_READER_ANCHOR, 1)
    return text.replace(OLD_SYMBOL_LOOKUP, NEW_SYMBOL_LOOKUP, 1)


def registered_force(text):
    include = '#include "mace.cuh"'
    dispatch = 'potential.reset(new MACE('
    if include in text or dispatch in text:
        if text.count(include) != 1 or text.count(dispatch) != 1:
            raise ValueError('Incomplete or duplicate existing MACE registration; inspect force.cu')
        if REGISTRATION in text:
            return text
        raise ValueError('force.cu carries a different MACE registration (another interface version?); '
                         'restore the pinned upstream file first')
    include_anchor = '#include "adp.cuh"'
    dispatch_anchor = '  if (strcmp(potential_name, "tersoff_1989") == 0) {'
    if text.count(include_anchor) != 1 or text.count(dispatch_anchor) != 1:
        raise ValueError('Unsupported force.cu: use the GPUMD revision in gpumd_commit.txt')
    text = text.replace(include_anchor, '#ifdef USE_MACE\n' + include + '\n#endif\n' + include_anchor, 1)
    return text.replace(dispatch_anchor, REGISTRATION + dispatch_anchor, 1)


SPECIES_ANCHOR = '  if (tokens.size() != 2 + number_of_types) {\n'
SPECIES_PATCH = ('  if (number_of_types <= 0 || tokens.size() < 2 + number_of_types ||\n'
                 '      (tokens[0] != "mace" && tokens.size() != 2 + number_of_types)) {\n')


def tolerant_species_reader(text):
    """GPUMD reads the element symbols from the first line of the potential file and insists on exactly
    2 + ntypes tokens. The one-line mace.txt carries the model file and options after the symbols, so
    MACE files (first token "mace") may have more tokens; every other potential keeps the strict check."""
    if SPECIES_PATCH in text:
        if text.count(SPECIES_PATCH) != 1 or SPECIES_ANCHOR in text:
            raise ValueError('Existing species-reader patch differs; inspect read_xyz.cu')
        return text
    if text.count(SPECIES_ANCHOR) != 1:
        raise ValueError('Unsupported read_xyz.cu: use the pinned GPUMD revision')
    return text.replace(SPECIES_ANCHOR, SPECIES_PATCH, 1)


def refreshed_thermo(text):
    marker = 'HEAT_NHC integrates local reservoirs without refreshing global thermo.'
    if marker in text:
        if text.count(marker) != 1 or THERMO_REFRESH not in text:
            raise ValueError('Existing thermodynamic-output patch differs; inspect dump_thermo.cu')
        return text
    anchor = '  write_thermo_row(\n'
    if text.count(anchor) != 1:
        raise ValueError('Unsupported dump_thermo.cu: use the pinned GPUMD revision')
    return text.replace(anchor, THERMO_REFRESH + anchor, 1)


def write_if_changed(path, content):
    if path.exists() and path.read_bytes() == content:
        return
    temporary = path.with_name(path.name + '.mace-tmp')
    temporary.write_bytes(content)
    if path.exists():
        temporary.chmod(path.stat().st_mode)
    temporary.replace(path)


def patch(checkout, base=None):
    base = Path(base or Path(__file__).resolve().parent)
    src = Path(checkout).resolve() / 'src'
    force, thermo, reader = src / 'force/force.cu', src / 'measure/dump_thermo.cu', src / 'model/read_xyz.cu'
    charge = src / 'utilities/read_file.cu'
    compact = src / 'utilities/compact_nep.cu'
    # Validate every input before modifying the checkout.
    changes = {force: inline_force(registered_force(force.read_text())).encode(),
               thermo: refreshed_thermo(thermo.read_text()).encode(),
               reader: inline_reader(tolerant_species_reader(reader.read_text())).encode(),
               charge: inline_charge_probe(charge.read_text()).encode(),
               compact: inline_compact_probe(compact.read_text()).encode()}
    for source in ('mace.cu', 'mace.cuh'):
        changes[src / 'force' / source] = (base / source).read_bytes()
    for path, content in changes.items():
        write_if_changed(path, content)
    return src


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpumd', type=Path, default=base.parent / 'GPUMD',
                        help='GPUMD source checkout (default: %(default)s)')
    args = parser.parse_args()
    try:
        expected = (base / 'gpumd_commit.txt').read_text().strip()
        try:
            actual = subprocess.check_output(['git', '-C', str(args.gpumd), 'rev-parse', 'HEAD'],
                                             stderr=subprocess.DEVNULL, text=True).strip()
        except subprocess.CalledProcessError as exc:
            raise ValueError(f'{args.gpumd} is not a readable Git checkout; clone the pinned GPUMD revision first') from exc
        if actual != expected:
            raise ValueError(f'GPUMD is at {actual}; expected {expected}. No files changed.')
        src = patch(args.gpumd, base)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Cannot patch GPUMD: {exc}\n')
    print(f'Patched {src.parent} for MACE (inline/file settings, species reader, trajectory charge probe, '
          'heat_nhc thermo refresh).')


if __name__ == '__main__':
    main()
