// SPDX-License-Identifier: LGPL-3.0-or-later
// GPUMD potential that evaluates a MACE model through an embedded Python backend
// (gpumd_mace_fast.py). Compiled only with -DUSE_MACE.
#pragma once
#ifdef USE_MACE
#include "potential.cuh"
#include <Python.h>

class MACE : public Potential
{
public:
  using Potential::compute;
  // settings: a file path, or inline "mace <ntypes> <symbols> <model> [options]".
  // model: optional model path from the legacy file-based two-argument form.
  MACE(const char* settings, const char* model, int n, bool inline_settings = false);
  ~MACE() override;
  void compute(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial) override;

private:
  int n_;
  bool sync_ = false;      // device synchronisation around every call (debug aid, set in mace.txt)
  bool have_box_ = false;
  double h_[9] = {0.0};
  int pbc_[3] = {-1, -1, -1};
  PyObject* backend_ = nullptr;
  PyObject* compute_ = nullptr;
  PyObject* set_box_ = nullptr;
};
#endif
