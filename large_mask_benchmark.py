"""
Scale benchmark: show where parallelism helps by testing increasing mask sizes.
Uses synthetic images so no download needed.
"""
import sys, os, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fpie.process import EquProcessor

def make_synthetic(size):
    """Return (src, tgt, mask) of given square size."""
    rng = np.random.default_rng(42)
    src  = (rng.integers(80, 200, (size, size, 3))).astype(np.uint8)
    tgt  = (rng.integers(30, 180, (size, size, 3))).astype(np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    # Ellipse covering ~60% of the image
    cv2.ellipse(mask, (size//2, size//2), (int(size*0.45), int(size*0.45)),
                0, 0, 360, 255, -1)
    return src, tgt, mask

SIZES  = [100, 200, 400, 800]
ITERS  = 1000
N_CPU  = 8

print(f"{'Size':>6}  {'Pixels':>10}  {'gcc(s)':>8}  {'openmp(s)':>10}  {'rbgs(s)':>8}  "
      f"{'omp/gcc':>8}  {'rbgs/gcc':>9}  {'rbgs err':>10}  {'gcc err':>8}")
print("-" * 100)

for size in SIZES:
    src, tgt, mask = make_synthetic(size)
    n_px = int((mask > 0).sum())

    row = {"size": size, "pixels": n_px}
    for bname, ncpu in [("gcc", 1), ("openmp", N_CPU), ("rbgs", N_CPU)]:
        try:
            proc = EquProcessor(gradient="max", backend=bname, n_cpu=ncpu)
            proc.reset(src, mask, tgt, (0, 0), (0, 0))
            t0 = time.perf_counter()
            out, err = proc.step(ITERS)
            row[bname + "_t"] = time.perf_counter() - t0
            row[bname + "_e"] = float(np.array(err).sum())
        except Exception as e:
            row[bname + "_t"] = -1
            row[bname + "_e"] = -1
            print(f"  {bname} failed: {e}")

    g = row.get("gcc_t", -1)
    o = row.get("openmp_t", -1)
    r = row.get("rbgs_t", -1)
    omp_ratio = o / g if g > 0 and o > 0 else 0
    rbgs_ratio = r / g if g > 0 and r > 0 else 0
    print(f"{size:6d}  {n_px:10,}  {g:8.3f}  {o:10.3f}  {r:8.3f}  "
          f"{omp_ratio:7.2f}x  {rbgs_ratio:8.2f}x  "
          f"{row.get('rbgs_e',-1):10.1f}  {row.get('gcc_e',-1):8.1f}")

print()
print("omp/gcc ratio = openmp_time / gcc_time.")
print("Ratio < 1.0x = FASTER than gcc (parallelism pays off).")
print("Ratio > 1.0x = SLOWER than gcc (thread overhead > compute gain).")
