#include <omp.h>

#include <cstring>
#include <cmath>
#include <tuple>

#include "solver.h"

RBGSEquSolver::RBGSEquSolver(int n_cpu)
    : maskbuf(NULL), imgbuf(NULL), tmp(NULL), n_red(0), n_cpu(n_cpu),
      EquSolver() {
  omp_set_num_threads(n_cpu);
}

RBGSEquSolver::~RBGSEquSolver() {
  if (maskbuf != NULL) {
    delete[] maskbuf;
    delete[] imgbuf;
  }
  if (tmp != NULL) {
    delete[] tmp;
  }
}

py::array_t<int> RBGSEquSolver::partition(py::array_t<int> mask) {
  auto arr = mask.unchecked<2>();
  int n = arr.shape(0), m = arr.shape(1);
  if (maskbuf != NULL) {
    delete[] maskbuf;
  }
  maskbuf = new int[n * m];
  int cnt = 0;

  // Pass 1 — RED pixels: (i+j) % 2 == 0
  // Assigned IDs 1 .. n_red contiguously.
  // In the X array these become X[3 .. n_red*3+2], a contiguous block.
  // This contiguous layout is the foundation for SIMD vectorisation.
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      if ((i + j) % 2 == 0) {
        maskbuf[i * m + j] = (arr(i, j) > 0) ? ++cnt : 0;
      }
    }
  }
  n_red = cnt;  // boundary: red IDs are 1..n_red

  // Pass 2 — BLACK pixels: (i+j) % 2 == 1
  // Assigned IDs n_red+1 .. N-1 contiguously.
  // Due to the checkerboard property, every neighbour of a red pixel is black
  // and every neighbour of a black pixel is red (within the mask).
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      if ((i + j) % 2 == 1) {
        maskbuf[i * m + j] = (arr(i, j) > 0) ? ++cnt : 0;
      }
    }
  }

  return py::array({n, m}, maskbuf);
}

void RBGSEquSolver::post_reset() {
  if (tmp != NULL) {
    delete[] tmp;
    delete[] imgbuf;
  }
  tmp    = new float[N * 3];
  imgbuf = new unsigned char[N * 3];
}

inline void RBGSEquSolver::update_equation(int i) {
  int off3 = i * 3;
  int off4 = i * 4;
  // Load the four neighbour IDs (stored flat as ID*3 offsets).
  int id0 = A[off4 + 0] * 3;
  int id1 = A[off4 + 1] * 3;
  int id2 = A[off4 + 2] * 3;
  int id3 = A[off4 + 3] * 3;
  // Update all three colour channels simultaneously.
  X[off3 + 0] = (B[off3 + 0] + X[id0 + 0] + X[id1 + 0] +
                 X[id2 + 0] + X[id3 + 0]) / 4.0f;
  X[off3 + 1] = (B[off3 + 1] + X[id0 + 1] + X[id1 + 1] +
                 X[id2 + 1] + X[id3 + 1]) / 4.0f;
  X[off3 + 2] = (B[off3 + 2] + X[id0 + 2] + X[id1 + 2] +
                 X[id2 + 2] + X[id3 + 2]) / 4.0f;
}

void RBGSEquSolver::calc_error() {
  // Parallel residual computation into scratch buffer.
#pragma omp parallel for schedule(static) num_threads(n_cpu)
  for (int i = 1; i < N; ++i) {
    int off3 = i * 3;
    int off4 = i * 4;
    int id0  = A[off4 + 0] * 3;
    int id1  = A[off4 + 1] * 3;
    int id2  = A[off4 + 2] * 3;
    int id3  = A[off4 + 3] * 3;
    tmp[off3 + 0] = std::abs(B[off3+0] + X[id0+0] + X[id1+0] +
                             X[id2+0] + X[id3+0] - X[off3+0] * 4.0f);
    tmp[off3 + 1] = std::abs(B[off3+1] + X[id0+1] + X[id1+1] +
                             X[id2+1] + X[id3+1] - X[off3+1] * 4.0f);
    tmp[off3 + 2] = std::abs(B[off3+2] + X[id0+2] + X[id1+2] +
                             X[id2+2] + X[id3+2] - X[off3+2] * 4.0f);
  }
  // Sequential reduction (N is at most ~1M, fast enough).
  memset(err, 0, sizeof(err));
  for (int i = 1; i < N; ++i) {
    err[0] += tmp[i * 3 + 0];
    err[1] += tmp[i * 3 + 1];
    err[2] += tmp[i * 3 + 2];
  }
}

std::tuple<py::array_t<unsigned char>, py::array_t<float>>
RBGSEquSolver::step(int iteration) {
  // -----------------------------------------------------------------------
  // PERSISTENT PARALLEL REGION
  //
  // The existing openmp backend uses #pragma omp parallel for inside the
  // iteration loop, producing 2 * iteration fork/join operations (10 000
  // for 5000 iterations).  Here the thread team is created ONCE, and only
  // OpenMP barrier (#pragma omp for) is used between the two passes, which
  // is significantly cheaper than a full fork/join.
  // -----------------------------------------------------------------------
#pragma omp parallel num_threads(n_cpu)
  {
    for (int iter = 0; iter < iteration; ++iter) {
      // -------------------------------------------------------------------
      // RED PASS — pixels with (original_x + original_y) % 2 == 0
      //            IDs: 1 .. n_red
      //
      // All red pixels read ONLY from black neighbours (IDs > n_red).
      // Since no two red pixels share a neighbour, all red updates are
      // fully independent — no data races, embarrassingly parallel.
      // -------------------------------------------------------------------
#pragma omp for schedule(static)
      for (int j = 1; j <= n_red; ++j) {
        update_equation(j);
      }
      // Implicit OpenMP barrier: every thread waits here until ALL red
      // updates are written before any black update can begin.

      // -------------------------------------------------------------------
      // BLACK PASS — pixels with (original_x + original_y) % 2 == 1
      //              IDs: n_red+1 .. N-1
      //
      // Black pixels read ONLY from red neighbours (IDs 1..n_red).
      // Those red values were freshly written in the pass above.
      // This immediate use of updated values is what makes RBGS converge
      // roughly twice as fast as standard Jacobi per iteration.
      // -------------------------------------------------------------------
#pragma omp for schedule(static)
      for (int j = n_red + 1; j < N; ++j) {
        update_equation(j);
      }
      // Implicit OpenMP barrier: all black updates committed before the
      // next iteration's red pass reads them.
    }
  }
  // Thread team disbanded here — only one fork/join for all iterations.

  calc_error();

  // Clamp result to [0, 255] for output.
#pragma omp parallel for schedule(static) num_threads(n_cpu)
  for (int i = 0; i < N * 3; ++i) {
    imgbuf[i] = X[i] < 0.0f ? 0 : (X[i] > 255.0f ? 255 : (unsigned char)X[i]);
  }

  return std::make_tuple(py::array({N, 3}, imgbuf), py::array(3, err));
}
