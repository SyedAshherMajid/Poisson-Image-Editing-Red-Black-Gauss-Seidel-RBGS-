"""
Large-image benchmark: gcc (old) vs rbgs (new) on real photos.
Tests two real blends using the largest available images.
Saves output images and prints full timing + quality comparison.
"""

import sys, os, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fpie.process import EquProcessor

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "docs", "_static", "images")
N_CPU = 8

# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────
def load(name):
    p = os.path.join(BASE, name)
    img = cv2.imread(p)
    assert img is not None, f"Could not load {p}"
    return img

def make_ellipse_mask(h, w, coverage=0.65):
    """Ellipse covering ~coverage fraction of the image."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2),
                (int(w * coverage / 2), int(h * coverage / 2)),
                0, 0, 360, 255, -1)
    return mask

def run_one(backend, src, tgt, mask, n_iter, n_cpu=N_CPU):
    proc = EquProcessor(gradient="max", backend=backend, n_cpu=n_cpu)
    proc.reset(src, mask, tgt, (0, 0), (0, 0))
    t0 = time.perf_counter()
    out, err = proc.step(n_iter)
    elapsed = time.perf_counter() - t0
    return out, float(np.array(err).sum()), elapsed

def count_mask_pixels(mask):
    m = mask.copy().astype(np.int32)
    m[0]=0; m[-1]=0; m[:,0]=0; m[:,-1]=0
    return int((m >= 128).sum())

# ─────────────────────────────────────────────────────────────────────────────
# Test cases (src, tgt) — resize src to match tgt
# ─────────────────────────────────────────────────────────────────────────────
tests = [
    {
        "name":   "Test A — result3 (614×461 = 283k px)",
        "tgt_f":  "result3.jpg",
        "src_f":  "result4.jpg",
        "label":  "testA",
    },
    {
        "name":   "Test B — result1 (770×427 = 328k px)",
        "tgt_f":  "result1.jpg",
        "src_f":  "result3.jpg",
        "label":  "testB",
    },
]

ITERS_LIST = [500, 1000, 2000, 5000]

separator = "=" * 80

for test in tests:
    tgt = load(test["tgt_f"])
    src_raw = load(test["src_f"])
    h, w = tgt.shape[:2]
    # Resize source to exactly match target dimensions
    src = cv2.resize(src_raw, (w, h))
    mask = make_ellipse_mask(h, w, coverage=0.70)
    n_px = count_mask_pixels(mask)

    print()
    print(separator)
    print(f"  {test['name']}")
    print(f"  Image size: {w}×{h}  |  Active mask pixels: {n_px:,}  |  Coverage: 70%")
    print(separator)

    print(f"\n{'Iterations':>12}  {'gcc time':>10}  {'gcc error':>12}  "
          f"{'rbgs time':>10}  {'rbgs error':>12}  "
          f"{'Time saved':>12}  {'Speedup':>8}  {'Error ratio':>12}")
    print("-" * 105)

    gcc_outputs  = {}
    rbgs_outputs = {}

    prev = 0
    gcc_proc  = EquProcessor(gradient="max", backend="gcc",  n_cpu=1)
    rbgs_proc = EquProcessor(gradient="max", backend="rbgs", n_cpu=N_CPU)
    gcc_proc.reset(src, mask, tgt, (0, 0), (0, 0))
    rbgs_proc.reset(src, mask, tgt, (0, 0), (0, 0))

    gcc_t_total  = 0.0
    rbgs_t_total = 0.0

    for n_iter in ITERS_LIST:
        chunk = n_iter - prev

        t0 = time.perf_counter()
        gcc_out, gcc_err_arr = gcc_proc.step(chunk)
        gcc_t_total += time.perf_counter() - t0
        gcc_err = float(np.array(gcc_err_arr).sum())

        t0 = time.perf_counter()
        rbgs_out, rbgs_err_arr = rbgs_proc.step(chunk)
        rbgs_t_total += time.perf_counter() - t0
        rbgs_err = float(np.array(rbgs_err_arr).sum())

        prev = n_iter

        saved    = gcc_t_total - rbgs_t_total
        speedup  = gcc_t_total / rbgs_t_total
        err_ratio = gcc_err / rbgs_err if rbgs_err > 0 else 999

        print(f"{n_iter:12,}  {gcc_t_total:10.3f}  {gcc_err:12.1f}  "
              f"{rbgs_t_total:10.3f}  {rbgs_err:12.1f}  "
              f"{saved:+11.3f}s  {speedup:7.2f}x  {err_ratio:11.2f}x")

        gcc_outputs[n_iter]  = gcc_out.copy()
        rbgs_outputs[n_iter] = rbgs_out.copy()

    # ── Save output images ────────────────────────────────────────────────
    lbl = test["label"]
    for n_iter in [1000, 5000]:
        gcc_f  = f"bench_{lbl}_gcc_{n_iter}.png"
        rbgs_f = f"bench_{lbl}_rbgs_{n_iter}.png"
        cv2.imwrite(gcc_f,  gcc_outputs[n_iter])
        cv2.imwrite(rbgs_f, rbgs_outputs[n_iter])

    # ── Side-by-side comparison image ────────────────────────────────────
    for n_iter in [1000, 5000]:
        g = gcc_outputs[n_iter]
        r = rbgs_outputs[n_iter]
        diff = np.abs(g.astype(np.int16) - r.astype(np.int16)).astype(np.uint8)
        # Amplify diff 10× so it's visible
        diff_vis = np.clip(diff * 10, 0, 255).astype(np.uint8)
        # Add labels
        for img, lbl_txt in [(g, "gcc"), (r, "rbgs"), (diff_vis, "diff x10")]:
            cv2.putText(img, lbl_txt, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        side = np.hstack([g, r, diff_vis])
        cv2.imwrite(f"bench_{lbl}_compare_{n_iter}.png", side)

    # ── Pixel-level correctness at 5000 iter ──────────────────────────────
    g5 = gcc_outputs[5000].astype(np.float32)
    r5 = rbgs_outputs[5000].astype(np.float32)
    diff5 = np.abs(g5 - r5)
    print()
    print(f"  Pixel diff (gcc vs rbgs at 5000 iter):")
    print(f"    Max  pixel diff : {diff5.max():.1f}")
    print(f"    Mean pixel diff : {diff5.mean():.4f}")
    print(f"    % pixels diff>1 : {(diff5>1).mean()*100:.2f}%")

    # ── Summary sentence ──────────────────────────────────────────────────
    final_speedup   = gcc_t_total / rbgs_t_total
    final_err_ratio = gcc_err / rbgs_err
    print()
    print(f"  SUMMARY: rbgs is {final_speedup:.2f}x FASTER than gcc at 5000 iterations.")
    print(f"           rbgs has {final_err_ratio:.1f}x LOWER error (better convergence).")
    print()
    print(f"  Output files saved:")
    for n_iter in [1000, 5000]:
        print(f"    bench_{lbl}_gcc_{n_iter}.png      (gcc output at {n_iter} iter)")
        print(f"    bench_{lbl}_rbgs_{n_iter}.png     (rbgs output at {n_iter} iter)")
        print(f"    bench_{lbl}_compare_{n_iter}.png  (side-by-side comparison)")

print()
print(separator)
print("ALL TESTS COMPLETE")
print(separator)
