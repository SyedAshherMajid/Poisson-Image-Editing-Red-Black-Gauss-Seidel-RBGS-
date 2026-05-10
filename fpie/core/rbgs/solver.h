#ifndef FPIE_CORE_RBGS_SOLVER_H_
#define FPIE_CORE_RBGS_SOLVER_H_

#include <tuple>

#include "base_solver.h"

// ── EquSolver ────────────────────────────────────────────────────────────────
// Red-Black Gauss-Seidel with persistent OpenMP thread pool.
// Pixels are re-labelled: red IDs 1..n_red, black IDs n_red+1..N-1.
// One fork/join per step() call instead of 2*iteration fork/join ops.
class RBGSEquSolver : public EquSolver {
  int* maskbuf;
  unsigned char* imgbuf;
  float* tmp;
  int n_red;
  int n_cpu;

 public:
  explicit RBGSEquSolver(int n_cpu);
  ~RBGSEquSolver();

  py::array_t<int> partition(py::array_t<int> mask);
  void post_reset();
  inline void update_equation(int i);
  void calc_error();
  std::tuple<py::array_t<unsigned char>, py::array_t<float>> step(int iteration);
};

// ── GridSolver ───────────────────────────────────────────────────────────────
// RBGS on the 2D grid directly — no pixel re-labelling.
// Red pixels: (row+col)%2==0  |  Black pixels: (row+col)%2==1
//
// Advantages over the existing openmp GridSolver:
//   1. No double-buffer (tmp) needed for correctness — the checkerboard
//      property guarantees that reds never read from other reds and blacks
//      never read from other blacks, so in-place updates are race-free.
//   2. Persistent OMP parallel region: one fork/join per step() call.
//   3. Gauss-Seidel convergence: black pixels immediately see fresh red values.
class RBGSGridSolver : public GridSolver {
  unsigned char* imgbuf;  // clamped [0,255] output
  float* errtmp;          // scratch for parallel error reduction
  int n_cpu;

 public:
  RBGSGridSolver(int grid_x, int grid_y, int n_cpu);
  ~RBGSGridSolver();

  void post_reset();
  inline void update_inplace(int id);
  void calc_error();
  std::tuple<py::array_t<unsigned char>, py::array_t<float>> step(int iteration);
};

#endif  // FPIE_CORE_RBGS_SOLVER_H_
