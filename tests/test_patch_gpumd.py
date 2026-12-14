"""Patcher safety tests (no GPUMD checkout needed): python -m pytest tests/test_patch_gpumd.py -q"""
from pathlib import Path
import importlib.util
import subprocess
import sys
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / 'gpumd_plugin'
spec = importlib.util.spec_from_file_location('gpumd_patcher', PLUGIN / 'patch_gpumd.py')
patcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patcher)

FORCE = ('#include "adp.cuh"\nvoid dispatch() {\n  if (strcmp(potential_name, "tersoff_1989") == 0) {\n  }\n}\n'
         'void parse() {\n  if (num_param != 2 && num_param != 3) {\n  }\n}\n')
THERMO = ('void end_of_step() {\n  if ((step + 1) % dump_interval_ != 0)\n    return;\n'
          '  write_thermo_row(\n    fid_, gpu_thermo);\n}\n')
READER = ('  int number_of_types = get_int_from_token(tokens[1], __FILE__, __LINE__);\n'
          '  if (tokens.size() != 2 + number_of_types) {\n'
          '    std::cout << "The first line of the potential file should have " << number_of_types\n'
          '              << " atom symbols." << std::endl;\n    exit(1);\n  }\n'
          'void initialize_position(\n  const RunInput& run_input) {\n'
          '  auto filename_potential = get_filename_potential(run_input);\n'
          '  atom_symbols = get_atom_symbols(filename_potential);\n}\n')
COMPACT = '''static std::vector<std::string> get_potential_files(const RunInput& run_input)
{
  std::vector<std::string> files;
  for (const auto& line : run_input.lines()) {
    if (line.tokens.size() >= 2 && line.tokens[0] == "potential") {
      files.push_back(line.tokens[1]);
    }
  }
  return files;
}
void prepare_compact_nep_files(const RunInput& run_input)
{
  std::vector<std::string> potential_files = get_potential_files(run_input);
  if (potential_files.size() == 0) {
    PRINT_INPUT_ERROR("There is no 'potential' keyword in run.in.");
  }
}
'''


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / 'upstream'
    (root / 'src/force').mkdir(parents=True)
    (root / 'src/measure').mkdir(parents=True)
    (root / 'src/model').mkdir(parents=True)
    (root / 'src/utilities').mkdir(parents=True)
    (root / 'src/force/force.cu').write_text(FORCE)
    (root / 'src/measure/dump_thermo.cu').write_text(THERMO)
    (root / 'src/model/read_xyz.cu').write_text(READER)
    (root / 'src/utilities/read_file.cu').write_text(patcher.CHARGE_ANCHOR + '  return true;\n}\n')
    (root / 'src/utilities/compact_nep.cu').write_text(COMPACT)
    return root


def snapshot(root):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file()}


def test_patch_registers_one_argument_form_and_is_idempotent(checkout):
    patcher.patch(checkout, base=PLUGIN)
    force = (checkout / 'src/force/force.cu').read_text()
    thermo = (checkout / 'src/measure/dump_thermo.cu').read_text()
    assert force.count('potential.reset(new MACE(') == 1
    assert 'num_param == 3 ? tokens[2].c_str() : ""' in force          # `potential mace.txt` or legacy form
    assert force.count(patcher.INLINE_FORCE) == 1
    assert force.index('#include "mace.cuh"') < force.index('#include "adp.cuh"')
    assert thermo.count('integrate.find_thermo(') == 1
    assert thermo.index('return;') < thermo.index('integrate.find_thermo(')
    reader = (checkout / 'src/model/read_xyz.cu').read_text()
    assert patcher.SPECIES_ANCHOR not in reader and reader.count(patcher.SPECIES_PATCH) == 1
    assert 'tokens[0] != "mace"' in reader   # only MACE files may carry extra tokens
    assert reader.count(patcher.INLINE_READER) == 1
    assert patcher.OLD_SYMBOL_LOOKUP not in reader
    assert (checkout / 'src/utilities/read_file.cu').read_text().count(patcher.CHARGE_PATCH) == 1
    assert (checkout / 'src/utilities/compact_nep.cu').read_text().count(patcher.COMPACT_PATCH) == 1
    for name in ('mace.cu', 'mace.cuh'):
        assert (checkout / 'src/force' / name).read_bytes() == (PLUGIN / name).read_bytes()
    before = snapshot(checkout)
    patcher.patch(checkout, base=PLUGIN)
    assert snapshot(checkout) == before


def test_bad_thermo_source_leaves_force_source_untouched(checkout):
    before = (checkout / 'src/force/force.cu').read_bytes()
    (checkout / 'src/measure/dump_thermo.cu').write_text('unknown upstream layout\n')
    with pytest.raises(ValueError, match='Unsupported dump_thermo'):
        patcher.patch(checkout, base=PLUGIN)
    assert (checkout / 'src/force/force.cu').read_bytes() == before
    assert not (checkout / 'src/force/mace.cu').exists()


def test_partial_or_foreign_registration_is_rejected(checkout):
    force = checkout / 'src/force/force.cu'
    force.write_text(FORCE + '#include "mace.cuh"\n')
    with pytest.raises(ValueError, match='Incomplete or duplicate'):
        patcher.patch(checkout, base=PLUGIN)
    # a registration from the original interface (two-argument form) must not be silently kept
    force.write_text(FORCE.replace('#include "adp.cuh"', '#include "mace.cuh"\n#include "adp.cuh"')
                     + '// potential.reset(new MACE(tokens[1].c_str(), tokens[2].c_str(), number_of_atoms));\n')
    with pytest.raises(ValueError, match='different MACE registration'):
        patcher.patch(checkout, base=PLUGIN)


def test_missing_bridge_source_does_not_modify_upstream(checkout):
    before = (checkout / 'src/force/force.cu').read_bytes()
    with pytest.raises(FileNotFoundError):
        patcher.patch(checkout, base=checkout)
    assert (checkout / 'src/force/force.cu').read_bytes() == before


def test_cli_missing_checkout_fails_cleanly(tmp_path):
    missing = tmp_path / 'missing'
    p = subprocess.run([sys.executable, str(PLUGIN / 'patch_gpumd.py'), '--gpumd', str(missing)],
                       capture_output=True, text=True)
    assert p.returncode == 1 and 'Cannot patch GPUMD:' in p.stderr and 'Traceback' not in p.stderr
    assert not missing.exists()


@pytest.fixture(scope='module')
def inline_reader_binary(tmp_path_factory):
    """Compile the actual injected species reader with minimal GPUMD API stubs."""
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('requires a C++ compiler')
    folder = tmp_path_factory.mktemp('inline_reader')
    source = folder / 'reader.cpp'
    source.write_text('''#include <vector>
#include <string>
#include <stdexcept>
#include <iostream>
#define USE_MACE
#define PRINT_INPUT_ERROR(message) throw std::runtime_error(message)
struct Line { std::vector<std::string> tokens; };
struct RunInput {
  std::vector<Line> rows;
  const std::vector<Line>& lines() const { return rows; }
};
int get_int_from_token(const std::string& s, const char*, int) {
  size_t end; int n = std::stoi(s, &end);
  if (end != s.size()) throw std::runtime_error("invalid integer");
  return n;
}
std::string get_filename_potential(const RunInput&) { return "legacy"; }
std::vector<std::string> get_atom_symbols(std::string&) { return {"legacy"}; }
''' + patcher.INLINE_READER + patcher.CHARGE_ANCHOR + patcher.CHARGE_PATCH + '''  return true;
}
''' + patcher.inline_compact_probe(COMPACT) + '''int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "prepare-probe") {
    RunInput input;
    if (std::string(argv[2]) != "absent") input.rows.push_back({{"potential", argv[2]}});
    try { prepare_compact_nep_files(input); std::cout << "ready"; }
    catch (const std::exception& e) { std::cerr << e.what(); return 2; }
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "charge-probe") {
    std::cout << is_nep_charge_potential(argv[2]); return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "compact-probe") {
    RunInput input; input.rows.push_back({{"potential", argv[2]}});
    std::cout << get_potential_files(input).size(); return 0;
  }
  RunInput input; input.rows.push_back({{"potential"}});
  for (int i=1; i<argc; ++i) input.rows.back().tokens.push_back(argv[i]);
  try {
    for (const auto& s : get_atom_symbols(input)) std::cout << s << " ";
  } catch (const std::exception& e) { std::cerr << e.what(); return 2; }
}
''')
    binary = folder / 'reader'
    subprocess.run([compiler, '-std=c++17', str(source), '-o', str(binary)], check=True, capture_output=True)
    return binary


@pytest.mark.parametrize('args, expected', [
    (['mace', '2', 'Na', 'Cl', 'trained.model'], 'Na Cl'),
    (['mace', '2', 'Cl', 'Na', 'trained.model', 'graph=on'], 'Cl Na'),
    (['mace.txt'], 'legacy'),
    (['mace', '2', 'Na', 'Cl'], None),
    (['mace', '2', 'Na', 'Cl', 'graph=on'], None),
    (['mace', '-1', 'C', 'trained.model'], None),
    (['mace', '2147483647', 'C', 'trained.model'], None),
    (['mace', 'garbage', 'C', 'trained.model'], None),
    (['charge-probe', 'mace'], '0'),
    (['charge-probe', 'mace.txt'], '1'),
    (['compact-probe', 'mace'], '0'),
    (['compact-probe', 'nep.txt'], '1'),
    (['prepare-probe', 'mace'], 'ready'),
    (['prepare-probe', 'nep.txt'], 'ready'),
    (['prepare-probe', 'absent'], None),
])
def test_compiled_inline_species_reader(inline_reader_binary, args, expected):
    result = subprocess.run([str(inline_reader_binary), *args], capture_output=True, text=True)
    if expected is None:
        assert result.returncode == 2 and result.stderr
    else:
        assert result.returncode == 0 and result.stdout.strip() == expected
