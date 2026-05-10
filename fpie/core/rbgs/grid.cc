#include <omp.h>

#include <cstring>
#include <cmath>
#include <tuple>

#include "solver.h"

// ─────────────────────────────────────────────────────────────────────────────
// Constructor / Destructor
// ─────────────────────────────────────────────────────────────────────────────

RBGSGridSolver::RBGSGridSolver(int grid_x, int grid_y, int n_cpu)
    : imgbuf(NULL), errtmp(NULL), n_cpu(n_cpu), GridSolver(grid_x, grid_y) {
  omp_set_num_threads(n_cpu);
}

RBGSGridSolver::~RBGSGridSolver() {
  if (imgbuf != NULL) {
    delete[] imgbuf;
    delete[] errtmp;
  }
}

void RBGSGridSolver::post_reset() {
  if (imgbuf != NULL) {
    delete[] imgbuf;
    delete[] errtmp;
  }
  imgbuf = new unsigned char[N * m3];
  errtmp = new float[N * m3];
  memset(errtmp, 0, sizeof(float) * N * m3);
}

// ─────────────────────────────────────────────────────────────────────────────
// Core update — writes directly to tgt (in-place, race-free via checkerboard)
//
// Why in-place is safe:
//   Every red pixel's 4 neighbours are black, every black pixel's neighbours
//   are red.  During the red pass all writes go to red cells; reads come only
//   from black cells (untouched).  During the black pass writes go to black
//   cells; reads come only from red cells (already updated this iteration).
//   No two threads within the same pass ever write to the same cell.
// ─────────────────────────────────────────────────────────────────────────────
inline void RBGSGridSolver::update_inplace(int id) {
  int off3 = id * 3;
  int id0  = off3 - m3;   // up    (row-1, same col)
  int id1  = off3 - 3;    // left  (same row, col-1)
  int id2  = off3 + 3;    // right (same row, col+1)
  int id3  = off3 + m3;   // down  (row+1, same col)

  tgt[off3 + 0] = (grad[off3+0] + tgt[id0+0] + tgt[id1+0] + tgt[id2+0] + tgt[id3+0]) / 4.0f;
  tgt[off3 + 1] = (grad[off3+1] + tgt[id0+1] + tgt[id1+1] + tgt[id2+1] + tgt[id3+1]) / 4.0f;
  tgt[off3 + 2] = (grad[off3+2] + tgt[id0+2] + tgt[id1+2] + tgt[id2+2] + tgt[id3+2]) / 4.0f;
}

// ─────────────────────────────────────────────────────────────────────────────
// Error computation — parallel residual into errtmp, sequential reduction
// ─────────────────────────────────────────────────────────────────────────────
void RBGSGridSolver::calc_error() {
#pragma omp parallel for schedule(static) num_threads(n_cpu)
  for (int id = 0; id < N * M; ++id) {
    if (mask[id]) {
      int off3 = id * 3;
      int id0  = off3 - m3;
      int id1  = off3 - 3;
      int id2  = off3 + 3;
      int id3  = off3 + m3;
      errtmp[off3+0] = std::abs(grad[off3+0] + tgt[id0+0] + tgt[id1+0]
                                + tgt[id2+0] + tgt[id3+0] - tgt[off3+0] * 4.0f);
      errtmp[off3+1] = std::abs(grad[off3+1] + tgt[id0+1] + tgt[id1+1]
                                + tgt[id2+1] + tgt[id3+1] - tgt[off3+1] * 4.0f);
      errtmp[off3+2] = std::abs(grad[off3+2] + tgt[id0+2] + tgt[id1+2]
                                + tgt[id2+2] + tgt[id3+2] - tgt[off3+2] * 4.0f);
    } else {
      int off3 = id * 3;
      errtmp[off3+0] = errtmp[off3+1] = errtmp[off3+2] = 0.0f;
    }
  }
  memset(err, 0, sizeof(err));
  for (int id = 0; id < N * M; ++id) {
    int off3 = id * 3;
    err[0] += errtmp[off3+0];
    err[1] += errtmp[off3+1];
    err[2] += errtmp[off3+2];
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// step() — persistent OMP thread pool, RBGS two-pass iteration
//
// Thread team created ONCE for all `iteration` rounds.
// Between the two passes only a cheap OMP barrier is used (not a fork/join).
//
// RED   pixels: (row + col) % 2 == 0
//   row even → red cols 0, 2, 4 ...   start = row * M + 0
//   row odd  → red cols 1, 3, 5 ...   start = row * M + 1
//   start = row * M + (row % 2)
//
// BLACK pixels: (row + col) % 2 == 1   (opposite parity)
//   start = row * M + ((row+1) % 2)
// ─────────────────────────────────────────────────────────────────────────────
std::tuple<py::array_t<unsigned char>, py::array_t<float>>
RBGSGridSolver::step(int iteration) {

#pragma omp parallel num_threads(n_cpu)
  {
    for (int iter = 0; iter < iteration; ++iter) {

      // ── RED PASS ─────────────────────────────────────────────────────────
      // All red pixels are independent: every red neighbour is black and
      // untouched in this pass.  Writes are race-free; no tmp buffer needed.
#pragma omp for schedule(static)
      for (int row = 0; row < N; ++row) {
        int id_end   = (row + 1) * M;
        for (int id = row * M + (row % 2); id < id_end; id += 2) {
          if (mask[id]) update_inplace(id);
        }
      }
      // Implicit OMP barrier: all red updates committed before black reads them.

      // ── BLACK PASS ───────────────────────────────────────────────────────
      // Black pixels read only from red neighbours, which were freshly written
      // above — this is the Gauss-Seidel advantage over Jacobi.
#pragma omp for schedule(static)
      for (int row = 0; row < N; ++row) {
        int id_end   = (row + 1) * M;
        for (int id = row * M + ((row + 1) % 2); id < id_end; id += 2) {
          if (mask[id]) update_inplace(id);
        }
      }
      // Implicit OMP barrier: all black updates committed before next red pass.
    }
  }
  // Thread team disbanded here — only one fork/join for all iterations.

  calc_error();

  // Clamp result to [0, 255] for output.
#pragma omp parallel for schedule(static) num_threads(n_cpu)
  for (int i = 0; i < N * M * 3; ++i) {
    imgbuf[i] = tgt[i] < 0.0f ? 0 : (tgt[i] > 255.0f ? 255 : (unsigned char)tgt[i]);
  }

  return std::make_tuple(py::array({N, M, 3}, imgbuf), py::array(3, err));
}
