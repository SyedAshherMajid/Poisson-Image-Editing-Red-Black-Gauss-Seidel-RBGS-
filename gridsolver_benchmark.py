"""
GridSolver benchmark: gcc vs openmp vs rbgs (our new backend).
Tests both real photos and synthetic scaling images.
Saves output images for visual verification.
"""

import sys, os, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fpie.process import GridProcessor

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "docs", "_static", "images")
N_CPU = 8
SEP = "=" * 80

def load(name):
    p = os.path.join(BASE, name)
    img = cv2.imread(p)
    assert img is not None, f"Cannot load {p}"
    return img

def make_mask(h, w, coverage=0.70):
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w//2, h//2),
                (int(w*coverage/2), int(h*coverage/2)),
                0, 0, 360, 255, -1)
    return mask

def count_px(mask):
    m = mask.copy(); m[0]=0; m[-1]=0; m[:,0]=0; m[:,-1]=0
    return int((m>=128).sum())

def run_grid(backend, src, tgt, mask, n_iter, ncpu=N_CPU):
    proc = GridProcessor(gradient="max", backend=backend, n_cpu=ncpu)
    proc.reset(src, mask, tgt, (0,0), (0,0))
    t0 = time.perf_counter()
    out, err = proc.step(n_iter)
    elapsed = time.perf_counter() - t0
    return out, float(np.array(err).sum()), elapsed

# ── PART 1: Real photo blends ─────────────────────────────────────────────────
print(SEP)
print("PART 1 — REAL PHOTO BENCHMARK (GridSolver)")
print("Backends: gcc (old sequential) vs openmp (old parallel) vs rbgs (our new)")
print(SEP)

photo_tests = [
    ("Test A  result3.jpg  614x461", "result3.jpg", "result4.jpg"),
    ("Test B  result1.jpg  770x427", "result1.jpg", "result3.jpg"),
]

ITERS = [500, 1000, 2000, 5000]

for test_label, tgt_f, src_f in photo_tests:
    tgt = load(tgt_f)
    src_raw = load(src_f)
    h, w = tgt.shape[:2]
    src = cv2.resize(src_raw, (w, h))
    mask = make_mask(h, w, coverage=0.70)
    n_px = count_px(mask)

    print(f"\n{SEP}")
    print(f"  {test_label}  |  Mask pixels: {n_px:,}  |  8 threads for openmp/rbgs")
    print(SEP)
    print(f"{'Iter':>6}  {'gcc(s)':>8}  {'gcc err':>10}  "
          f"{'omp(s)':>8}  {'omp err':>10}  "
          f"{'rbgs(s)':>8}  {'rbgs err':>10}  "
          f"{'rbgs vs gcc':>12}  {'rbgs vs omp':>12}")
    print("-" * 105)

    gcc_proc  = GridProcessor(gradient="max", backend="gcc",    n_cpu=1)
    omp_proc  = GridProcessor(gradient="max", backend="openmp", n_cpu=N_CPU)
    rbgs_proc = GridProcessor(gradient="max", backend="rbgs",   n_cpu=N_CPU)
    gcc_proc.reset(src, mask, tgt, (0,0), (0,0))
    omp_proc.reset(src, mask, tgt, (0,0), (0,0))
    rbgs_proc.reset(src, mask, tgt, (0,0), (0,0))

    gt = ot = rt = 0.0
    prev = 0
    last_outputs = {}

    for n_iter in ITERS:
        chunk = n_iter - prev

        t0 = time.perf_counter()
        g_out, g_err = gcc_proc.step(chunk)
        gt += time.perf_counter() - t0
        g_err = float(np.array(g_err).sum())

        t0 = time.perf_counter()
        o_out, o_err = omp_proc.step(chunk)
        ot += time.perf_counter() - t0
        o_err = float(np.array(o_err).sum())

        t0 = time.perf_counter()
        r_out, r_err = rbgs_proc.step(chunk)
        rt += time.perf_counter() - t0
        r_err = float(np.array(r_err).sum())

        prev = n_iter
        spd_gcc = gt / rt
        spd_omp = ot / rt

        print(f"{n_iter:6d}  {gt:8.3f}  {g_err:10.1f}  "
              f"{ot:8.3f}  {o_err:10.1f}  "
              f"{rt:8.3f}  {r_err:10.1f}  "
              f"{spd_gcc:10.2f}x  {spd_omp:10.2f}x")

        last_outputs[n_iter] = (g_out.copy(), o_out.copy(), r_out.copy())

    # Save comparison images
    lbl = "gridA" if "result3" in tgt_f else "gridB"
    for n_iter in [1000, 5000]:
        g, o, r = last_outputs[n_iter]
        diff_gr = np.clip(np.abs(g.astype(np.int16)-r.astype(np.int16))*10, 0, 255).astype(np.uint8)
        for img, tag in [(g,"gcc"),(o,"omp"),(r,"rbgs"),(diff_gr,"diff_gcc_rbgs_x10")]:
            cv2.putText(img, tag, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        row1 = np.hstack([g, o, r])
        row2_pad = np.zeros_like(g)
        row2 = np.hstack([diff_gr, row2_pad, row2_pad])
        compare = np.vstack([row1, row2])
        cv2.imwrite(f"grid_{lbl}_{n_iter}_compare.png", compare)
        cv2.imwrite(f"grid_{lbl}_{n_iter}_gcc.png",  g)
        cv2.imwrite(f"grid_{lbl}_{n_iter}_rbgs.png", r)

    # Pixel diff correctness
    g5, o5, r5 = last_outputs[5000]
    diff_gr5 = np.abs(g5.astype(float) - r5.astype(float))
    diff_or5 = np.abs(o5.astype(float) - r5.astype(float))
    print()
    print(f"  Correctness at 5000 iter (pixel diff):")
    print(f"    gcc  vs rbgs: max={diff_gr5.max():.1f}  mean={diff_gr5.mean():.4f}")
    print(f"    openmp vs rbgs: max={diff_or5.max():.1f}  mean={diff_or5.mean():.4f}")

# ── PART 2: Scaling test (synthetic) ─────────────────────────────────────────
print()
print(SEP)
print("PART 2 — SCALING BENCHMARK (GridSolver, synthetic images)")
print("Shows how speedup grows with image size")
print(SEP)

SIZES = [100, 200, 400, 800]
SCALE_ITERS = 1000

print(f"\n{'Size':>6}  {'Pixels':>10}  {'gcc(s)':>8}  {'omp(s)':>8}  "
      f"{'rbgs(s)':>8}  {'omp/gcc':>9}  {'rbgs/gcc':>10}  {'rbgs/omp':>10}")
print("-" * 90)

for size in SIZES:
    rng = np.random.default_rng(42)
    src_s = rng.integers(80, 200, (size, size, 3)).astype(np.uint8)
    tgt_s = rng.integers(30, 180, (size, size, 3)).astype(np.uint8)
    mask_s = make_mask(size, size, coverage=0.65)
    n_px_s = count_px(mask_s)

    _, _, gt = run_grid("gcc",    src_s, tgt_s, mask_s, SCALE_ITERS, 1)
    _, _, ot = run_grid("openmp", src_s, tgt_s, mask_s, SCALE_ITERS, N_CPU)
    _, _, rt = run_grid("rbgs",   src_s, tgt_s, mask_s, SCALE_ITERS, N_CPU)

    r_gcc = gt / rt
    r_omp = ot / rt
    winner = "rbgs" if rt < gt and rt < ot else ("gcc" if gt < ot else "openmp")
    print(f"{size:6d}  {n_px_s:10,}  {gt:8.3f}  {ot:8.3f}  "
          f"{rt:8.3f}  {gt/ot:8.2f}x  {gt/rt:9.2f}x  {ot/rt:9.2f}x")

print()
print("Column 'rbgs/gcc' = gcc_time / rbgs_time (>1 means rbgs is faster)")
print("Column 'rbgs/omp' = omp_time / rbgs_time (>1 means rbgs is faster than openmp)")
print(SEP)
print("ALL GRIDSOLVER BENCHMARKS COMPLETE")
print(SEP)
