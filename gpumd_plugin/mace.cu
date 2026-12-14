// SPDX-License-Identifier: LGPL-3.0-or-later
// GPUMD <-> Python bridge for the MACE potential. All numerical work happens in
// the Python package gpumd_mace (gpumd_mace/backend.py) on the GPU; this file only forwards device pointers and the box.
#ifdef USE_MACE
#include "mace.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace
{
[[noreturn]] void python_error(const char* message)
{
  if (PyErr_Occurred()) {
    PyErr_Print();
  }
  fprintf(stderr, "GPUMD-MACE: %s\n", message);
  fflush(stderr);
  exit(EXIT_FAILURE);
}

void initialize_python()
{
  if (Py_IsInitialized()) {
    return;
  }
  const char* exe = std::getenv("GPUMD_MACE_PYTHON");
  if (!exe || !*exe) {
    fprintf(stderr, "GPUMD-MACE: set GPUMD_MACE_PYTHON to the python of the backend environment.\n");
    exit(EXIT_FAILURE);
  }
  PyConfig config;
  PyConfig_InitPythonConfig(&config);
  config.parse_argv = 0;
  config.install_signal_handlers = 0; // GPUMD keeps its own Ctrl-C behaviour
  config.user_site_directory = 0;
  PyStatus status = PyConfig_SetBytesString(&config, &config.program_name, exe);
  if (!PyStatus_Exception(status)) {
    status = Py_InitializeFromConfig(&config);
  }
  PyConfig_Clear(&config);
  if (PyStatus_Exception(status)) {
    Py_ExitStatusException(status);
  }
}

bool attribute_flag(PyObject* object, const char* name)
{
  PyObject* value = PyObject_GetAttrString(object, name);
  if (!value) {
    python_error("backend attribute missing");
  }
  const int flag = PyObject_IsTrue(value);
  Py_DECREF(value);
  if (flag < 0) {
    python_error("backend attribute is not a flag");
  }
  return flag == 1;
}
} // namespace

MACE::MACE(const char* settings, const char* model, int n, bool inline_settings) : n_(n)
{
  int devices = 0;
  CHECK(gpuGetDeviceCount(&devices));
  if (devices != 1) {
    fprintf(stderr, "GPUMD-MACE: exactly one GPU must be visible (found %d); set CUDA_VISIBLE_DEVICES.\n", devices);
    exit(EXIT_FAILURE);
  }
  initialize_python();
  PyGILState_STATE gil = PyGILState_Ensure();
  PyObject* module = PyImport_ImportModule("gpumd_mace.backend");
  if (!module) {
    python_error("cannot import gpumd_mace.backend (run install.sh, or put the interface src/ directory on PYTHONPATH)");
  }
  PyObject* cls = PyObject_GetAttrString(module, "MACEBackend");
  Py_DECREF(module);
  if (!cls) {
    python_error("gpumd_mace.backend.MACEBackend missing");
  }
  PyObject* settings_arg = PyUnicode_FromString(settings);
  if (settings_arg && inline_settings) {
    PyObject* tokens = PyUnicode_Split(settings_arg, nullptr, -1);
    Py_DECREF(settings_arg);
    settings_arg = tokens;
  }
  if (!settings_arg) {
    python_error("cannot construct MACE settings");
  }
  backend_ = PyObject_CallFunction(cls, "Osi", settings_arg, model ? model : "", n_);
  Py_DECREF(settings_arg);
  Py_DECREF(cls);
  if (!backend_) {
    python_error("backend initialisation failed");
  }
  compute_ = PyObject_GetAttrString(backend_, "compute");
  set_box_ = PyObject_GetAttrString(backend_, "set_box");
  PyObject* cutoff = PyObject_GetAttrString(backend_, "cutoff");
  if (!compute_ || !set_box_ || !cutoff) {
    python_error("backend API is incomplete");
  }
  rc = PyFloat_AsDouble(cutoff);
  Py_DECREF(cutoff);
  if (PyErr_Occurred()) {
    python_error("invalid cutoff");
  }
  sync_ = attribute_flag(backend_, "sync");
  printf("GPUMD-MACE: model cutoff %.8g A, per-call device sync %s\n", rc, sync_ ? "on" : "off");
  PyGILState_Release(gil);
}

MACE::~MACE()
{
  if (Py_IsInitialized()) {
    PyGILState_STATE gil = PyGILState_Ensure();
    Py_XDECREF(compute_);
    Py_XDECREF(set_box_);
    Py_XDECREF(backend_);
    PyGILState_Release(gil);
  }
  // The interpreter is finalised at process exit: CUDA objects outlive some GPUMD objects.
}

void MACE::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  if (
    static_cast<int>(type.size()) != n_ || static_cast<int>(position.size()) != 3 * n_ ||
    static_cast<int>(potential.size()) != n_ || static_cast<int>(force.size()) != 3 * n_ ||
    static_cast<int>(virial.size()) != 9 * n_ || N1 != 0 || N2 != n_) {
    fprintf(stderr, "GPUMD-MACE: atom count or atom range changed; this is not supported.\n");
    exit(EXIT_FAILURE);
  }
  if (sync_) {
    CHECK(gpuDeviceSynchronize());
  }
  PyGILState_STATE gil = PyGILState_Ensure();

  // The box crosses to Python only when it changes (never during NVE/NVT runs).
  bool box_changed = !have_box_;
  for (int i = 0; i < 9 && !box_changed; ++i) {
    box_changed = h_[i] != box.cpu_h[i];
  }
  box_changed = box_changed || pbc_[0] != box.pbc_x || pbc_[1] != box.pbc_y || pbc_[2] != box.pbc_z;
  if (box_changed) {
    for (int i = 0; i < 9; ++i) {
      h_[i] = box.cpu_h[i];
    }
    pbc_[0] = box.pbc_x;
    pbc_[1] = box.pbc_y;
    pbc_[2] = box.pbc_z;
    have_box_ = true;
    PyObject* result = PyObject_CallFunction(
      set_box_, "(ddddddddd)iii", h_[0], h_[1], h_[2], h_[3], h_[4], h_[5], h_[6], h_[7], h_[8],
      pbc_[0], pbc_[1], pbc_[2]);
    if (!result) {
      python_error("box update failed");
    }
    Py_DECREF(result);
  }

  // Raw device pointers; the backend wraps them without copying and writes the
  // per-atom energy, force and virial straight into GPUMD's arrays.
  PyObject* result = PyObject_CallFunction(
    compute_, "KKKKK", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(type.data())),
    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(position.data())),
    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(potential.data())),
    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(force.data())),
    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(virial.data())));
  if (!result) {
    python_error("MACE evaluation failed");
  }
  Py_DECREF(result);
  PyGILState_Release(gil);
  if (sync_) {
    CHECK(gpuDeviceSynchronize());
  }
}
#endif
