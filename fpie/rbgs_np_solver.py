"""NumPy implementation of Red-Black Gauss-Seidel (RBGS) EquSolver.

This module exists for two purposes:
  1. Algorithm correctness verification — runs without any C++ compilation.
  2. Convergence comparison — demonstrates that RBGS reaches the same
     solution as plain Jacobi/Gauss-Seidel in fewer iterations.

The C++ backend in fpie/core/rbgs/ mirrors this logic with OpenMP
parallelism and a persistent thread-team for performance.
"""

import numpy as np


class EquSolver:
    """Pure-NumPy RBGS equation solver (single-threaded, for verification)."""

    def __init__(self) -> None:
        self.N = 0
        self.n_red = 0

    def partition(self, mask: np.ndarray) -> np.ndarray:
        """Assign pixel IDs in red-first, black-second order.

        Red   pixels: (row + col) % 2 == 0  →  IDs 1 .. n_red
        Black pixels: (row + col) % 2 == 1  →  IDs n_red+1 .. N-1

        The contiguous red/black memory layout is the key data-packing
        strategy that enables SIMD vectorisation in the C++ backend.
        """
        rows, cols = mask.shape
        ids = np.zeros_like(mask, dtype=np.int32)
        cnt = 0

        # Pass 1 — RED pixels
        for i in range(rows):
            for j in range(cols):
                if (i + j) % 2 == 0 and mask[i, j] > 0:
                    cnt += 1
                    ids[i, j] = cnt
        self.n_red = cnt

        # Pass 2 — BLACK pixels
        for i in range(rows):
            for j in range(cols):
                if (i + j) % 2 == 1 and mask[i, j] > 0:
                    cnt += 1
                    ids[i, j] = cnt

        return ids

    def reset(
        self, N: int, A: np.ndarray, X: np.ndarray, B: np.ndarray
    ) -> None:
        self.N = N
        self.A = A.copy()
        self.B = B.copy()
        self.X = X.copy()

    def sync(self) -> None:
        pass

    def step(self, iteration: int) -> tuple[np.ndarray, np.ndarray]:
        """Run RBGS iterations.

        Each full iteration consists of two half-iterations:

        RED PASS:
          Update X[1..n_red] using neighbour values from X (black region).
          All red updates are independent — no red pixel shares a neighbour
          with another red pixel (checkerboard property).

        BLACK PASS:
          Update X[n_red+1..N-1] using neighbour values from X (red region).
          The red region was just refreshed, so black pixels immediately see
          the latest values — this is the Gauss-Seidel advantage over Jacobi.
        """
        n_red = self.n_red
        A, B, X = self.A, self.B, self.X

        for _ in range(iteration):
            # ---- RED PASS (IDs 1 .. n_red) ----
            r = slice(1, n_red + 1)
            id0 = A[r, 0]
            id1 = A[r, 1]
            id2 = A[r, 2]
            id3 = A[r, 3]
            X[r] = (B[r] + X[id0] + X[id1] + X[id2] + X[id3]) / 4.0

            # ---- BLACK PASS (IDs n_red+1 .. N-1) ----
            # Reads fresh red values written above.
            b = slice(n_red + 1, self.N)
            id0 = A[b, 0]
            id1 = A[b, 1]
            id2 = A[b, 2]
            id3 = A[b, 3]
            X[b] = (B[b] + X[id0] + X[id1] + X[id2] + X[id3]) / 4.0

        # Compute residual error per channel.
        all_ids = slice(1, self.N)
        id0 = A[all_ids, 0]
        id1 = A[all_ids, 1]
        id2 = A[all_ids, 2]
        id3 = A[all_ids, 3]
        residual = B[all_ids] + X[id0] + X[id1] + X[id2] + X[id3] - 4.0 * X[all_ids]
        err = np.abs(residual).sum(axis=0)

        out = X.copy()
        out = np.clip(out, 0, 255)
        return out, err
