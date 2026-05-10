"""
Convergence test: compare numpy Jacobi vs numpy-rbgs RBGS.
Measures error at each checkpoint to show RBGS converges faster.
"""

import time
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fpie.np_solver import EquSolver as NumpyEquSolver
from fpie.rbgs_np_solver import EquSolver as RBGSEquSolver

# ── Load images ────────────────────────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "docs", "_static", "images")
src = cv2.imread(os.path.join(BASE, "result2.jpg"))
tgt = cv2.imread(os.path.join(BASE, "result3.jpg"))
assert src is not None and tgt is not None, "Could not load images"

# ── Build elliptical mask ──────────────────────────────────────────────────────
h, w = src.shape[:2]
mask = np.zeros((h, w), dtype=np.uint8)
cv2.ellipse(mask,
            center=(w // 2, h // 2),
            axes=(w // 3, h // 3),
            angle=0, startAngle=0, endAngle=360,
            color=255, thickness=-1)

mask_on_src = (0, 0)
mask_on_tgt = (0, 0)

# ── Shared setup helper ────────────────────────────────────────────────────────
def make_processed_inputs(mask_raw):
    """Return (mask_bin, (x0,x1,y0,y1)) — same cropping as process.py."""
    m = mask_raw.copy().astype(np.int32)
    m[0] = 0; m[-1] = 0; m[:, 0] = 0; m[:, -1] = 0
    x, y = np.nonzero(m)
    x0, x1 = x.min() - 1, x.max() + 2
    y0, y1 = y.min() - 1, y.max() + 2
    return m[x0:x1, y0:y1], x0, x1, y0, y1

mask_crop, x0, x1, y0, y1 = make_processed_inputs(mask)
src_crop  = src [x0:x1, y0:y1]
tgt_crop  = tgt [x0:x1, y0:y1]
mask_adj  = (mask_crop >= 128).astype(np.int32)

print(f"Mask pixels: {mask_adj.sum():,}  |  Crop size: {mask_crop.shape}")
print()

# ── Checkpoints ───────────────────────────────────────────────────────────────
# Each entry is (label, iterations_this_chunk)
CHECKPOINTS = [10, 50, 100, 200, 500, 1000, 2000, 5000]
TOTAL = CHECKPOINTS[-1]

def run_solver(solver_cls, label):
    solver = solver_cls()
    ids = solver.partition(mask_adj.copy())

    # Build index (same as EquProcessor.mask2index)
    x_idx, y_idx = np.nonzero(mask_adj)
    N = x_idx.shape[0] + 1
    index = ids[x_idx, y_idx].argsort()
    ix, iy = x_idx[index], y_idx[index]

    src_f = src_crop.astype(np.float32)
    tgt_f = tgt_crop.astype(np.float32)

    src_C = src_f[ix,   iy  ]; src_U = src_f[ix-1, iy  ]
    src_D = src_f[ix+1, iy  ]; src_L = src_f[ix,   iy-1]
    src_R = src_f[ix,   iy+1]
    tgt_C = tgt_f[ix,   iy  ]; tgt_U = tgt_f[ix-1, iy  ]
    tgt_D = tgt_f[ix+1, iy  ]; tgt_L = tgt_f[ix,   iy-1]
    tgt_R = tgt_f[ix,   iy+1]

    def mixgrad(a, b):          # "max" mode
        mask_px = np.abs(a) < np.abs(b)
        a = a.copy(); a[mask_px] = b[mask_px]
        return a

    grad = (mixgrad(src_C - src_L, tgt_C - tgt_L)
          + mixgrad(src_C - src_R, tgt_C - tgt_R)
          + mixgrad(src_C - src_U, tgt_C - tgt_U)
          + mixgrad(src_C - src_D, tgt_C - tgt_D))

    A = np.zeros((N, 4), np.int32)
    X = np.zeros((N, 3), np.float32)
    B = np.zeros((N, 3), np.float32)

    X[1:] = tgt_f[ix, iy]
    A[1:, 0] = ids[ix-1, iy]
    A[1:, 1] = ids[ix+1, iy]
    A[1:, 2] = ids[ix,   iy-1]
    A[1:, 3] = ids[ix,   iy+1]
    B[1:] = grad

    m = (mask_adj[ix-1, iy] == 0).astype(float).reshape(-1, 1)
    B[1:] += m * tgt_f[ix-1, iy]
    m = (mask_adj[ix, iy-1] == 0).astype(float).reshape(-1, 1)
    B[1:] += m * tgt_f[ix, iy-1]
    m = (mask_adj[ix, iy+1] == 0).astype(float).reshape(-1, 1)
    B[1:] += m * tgt_f[ix, iy+1]
    m = (mask_adj[ix+1, iy] == 0).astype(float).reshape(-1, 1)
    B[1:] += m * tgt_f[ix+1, iy]

    solver.reset(N, A, X, B)

    results = []
    done = 0
    t_start = time.time()
    for cp in CHECKPOINTS:
        chunk = cp - done
        _, err = solver.step(chunk)
        done = cp
        elapsed = time.time() - t_start
        results.append((cp, err, elapsed))
        err_sum = float(err.sum())
        print(f"  [{label}] iter={cp:5d}  err={err_sum:10.1f}  "
              f"(R={err[0]:.1f} G={err[1]:.1f} B={err[2]:.1f})  "
              f"t={elapsed:.2f}s")

    return results

print("=" * 68)
print("NUMPY (Jacobi)")
print("=" * 68)
numpy_results = run_solver(NumpyEquSolver, "numpy     ")

print()
print("=" * 68)
print("NUMPY-RBGS (Red-Black Gauss-Seidel)")
print("=" * 68)
rbgs_results = run_solver(RBGSEquSolver, "numpy-rbgs")

# ── Summary table ─────────────────────────────────────────────────────────────
print()
print("=" * 80)
print(f"{'Iter':>6}  {'Numpy Error':>14}  {'RBGS Error':>14}  {'Speedup':>10}  {'RBGS Time':>10}")
print("-" * 80)

speedup_data = []
for (cp_n, err_n, t_n), (cp_r, err_r, t_r) in zip(numpy_results, rbgs_results):
    sum_n = float(err_n.sum())
    sum_r = float(err_r.sum())
    ratio = sum_n / sum_r if sum_r > 0 else float('inf')
    speedup_data.append((cp_n, sum_n, sum_r, ratio, t_n, t_r))
    print(f"{cp_n:6d}  {sum_n:14.1f}  {sum_r:14.1f}  {ratio:9.1f}x  {t_r:9.2f}s")

print("=" * 80)
print()

# ── Convergence crossover: find where RBGS reaches <1000 total error ──────────
threshold = 1000.0
numpy_cross = next((cp for cp, en, _, _, _, _ in speedup_data if en < threshold), None)
rbgs_cross  = next((cp for cp, _, er, _, _, _ in speedup_data if er < threshold), None)
print(f"Error < {threshold:.0f} threshold:")
print(f"  numpy     reaches it at: {numpy_cross or '>'+str(TOTAL)} iterations")
print(f"  numpy-rbgs reaches it at: {rbgs_cross or '>'+str(TOTAL)} iterations")

# Save raw data for the benchmark markdown
import json
data = {
    "mask_pixels": int(mask_adj.sum()),
    "checkpoints": CHECKPOINTS,
    "numpy": [(int(cp), [float(e) for e in err], float(t))
              for cp, err, t in numpy_results],
    "rbgs":  [(int(cp), [float(e) for e in err], float(t))
              for cp, err, t in rbgs_results],
}
with open("convergence_data.json", "w") as f:
    json.dump(data, f, indent=2)
print("\nSaved convergence_data.json")
