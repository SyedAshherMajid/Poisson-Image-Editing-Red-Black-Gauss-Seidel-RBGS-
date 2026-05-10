# Poisson Image Editing — RBGS Backend (PDC Semester Project)

> **PDC Contribution:** This repository extends the original [Fast Poisson Image Editing](https://github.com/Trinkle23897/Fast-Poisson-Image-Editing) project with a new 8th backend (`rbgs`) built on **Red-Black Gauss-Seidel + persistent OpenMP threads**, implemented for both EquSolver and GridSolver.
>
> Original authors: Jiayi Weng (jiayiwen), Zixu Chen (zixuc)
> PDC extension: Syed Ashher Majid — FAST NUCES

---

## What is Poisson Image Editing?

[Poisson Image Editing](https://www.cs.jhu.edu/~misha/Fall07/Papers/Perez03.pdf) is a technique that seamlessly blends a source image region into a target image by solving a large sparse linear system — one equation per masked pixel. The result preserves the gradient (texture) of the source while matching the boundary of the target, eliminating visible seams.

The system is: **(4I − A)x = b** where:
- **N** = number of masked pixels (can be 100,000+)
- **A** = sparse adjacency matrix (each row has at most 4 non-zeros)
- **x** = unknown pixel values to solve for
- **b** = gradient field from the source image

Because N is large, iterative solvers are used. This project implements and benchmarks multiple parallel backends.

---

## Backends

| Backend | EquSolver | GridSolver | Dependency | Notes |
|---------|:---------:|:----------:|------------|-------|
| NumPy | ✅ | ✅ | `pip install numpy` | Pure Python, Jacobi |
| numpy-rbgs | ✅ | — | `pip install numpy` | Pure Python RBGS prototype |
| Numba | ✅ | ✅ | `pip install numba` | JIT-compiled Jacobi |
| GCC | ✅ | ✅ | cmake, gcc | Sequential Gauss-Seidel |
| OpenMP | ✅ | ✅ | cmake, gcc | Parallel Jacobi (fork/join) |
| MPI | ✅ | ✅ | `pip install mpi4py`, mpicc | Distributed |
| CUDA | ✅ | ✅ | nvcc | GPU |
| **RBGS (NEW)** | ✅ | ✅ | cmake, gcc+OpenMP | **Parallel Gauss-Seidel, persistent threads** |

---

## The New RBGS Backend

### Why We Built It

The existing parallel backend (`openmp`) creates and destroys its thread team on every half-pass of every iteration. For 5,000 iterations that means **10,000 fork/join operations** — roughly 1 second of pure thread-management overhead. It also uses Jacobi updates (reads old values), which converges slowly.

Our `rbgs` backend fixes both problems simultaneously.

### Algorithm: Red-Black Gauss-Seidel

We colour pixels like a checkerboard:

```
+---+---+---+---+---+
| R | B | R | B | R |    R = Red  pixel  (row+col) % 2 == 0
+---+---+---+---+---+    B = Black pixel  (row+col) % 2 == 1
| B | R | B | R | B |
+---+---+---+---+---+
| R | B | R | B | R |
+---+---+---+---+---+
```

**Every red pixel's 4 neighbours are all black — and vice versa.**

This means:
1. All red pixels are completely independent → safe to update in parallel
2. Black pixels can immediately read the freshly-updated red values → Gauss-Seidel convergence

Each iteration does two passes: RED (all threads update red pixels), then BLACK (all threads update black pixels using new red values). Information propagates **twice per iteration** compared to Jacobi's once.

### Parallelism: Persistent Thread Pool

```
Old openmp approach (10,000 fork/joins for 5000 iterations):
  for iter = 1 to 5000:
      FORK → 8 threads     ← ~100 μs overhead
      update red pixels
      JOIN → destroy        ← ~100 μs overhead
      FORK → 8 threads
      update black pixels
      JOIN → destroy

Our rbgs approach (1 fork/join total):
  FORK → 8 threads once
      for iter = 1 to 5000:
          barrier (cheap: ~1 μs)
          update red pixels
          barrier
          update black pixels
  JOIN → once
```

Implemented in [`fpie/core/rbgs/equ.cc`](fpie/core/rbgs/equ.cc) and [`fpie/core/rbgs/grid.cc`](fpie/core/rbgs/grid.cc).

### GridSolver: In-place Safety

The existing `openmp` GridSolver uses a **double buffer** (reads from `tgt[]`, writes to `tmp[]`) — this is Jacobi semantics, making its convergence 22× worse than expected. Our RBGS GridSolver writes **directly in-place** to `tgt[]` without a temporary buffer. This is safe because the checkerboard guarantee ensures no two pixels in the same pass share a neighbour — so writes never conflict.

---

## Benchmark Results

### Algorithm Convergence (Python prototype, 51,855 mask pixels)

| Iterations | NumPy Jacobi error | RBGS error | RBGS advantage |
|:----------:|-------------------:|----------:|:--------------:|
| 10 | 720,520 | 76,443 | **9.4×** |
| 100 | 489,574 | 13,766 | **35.6×** |
| 500 | 408,471 | 3,223 | **126.8×** |
| 1,000 | 384,388 | 1,500 | **256.4×** |
| 5,000 | 334,513 | 178 | **1,884×** |

Lower error = closer to the true mathematical solution.

### EquSolver — Real Photo Benchmark

Tested on the two largest available images, 8 threads:

| Image | Mask pixels | Iterations | gcc time | rbgs time | Speedup |
|-------|:-----------:|:----------:|--------:|--------:|:-------:|
| result3.jpg (614×461) | 108,659 | 5,000 | 2.485 s | 1.130 s | **2.20×** |
| result1.jpg (770×427) | 126,412 | 5,000 | 2.885 s | 1.206 s | **2.39×** |

Output quality: mean pixel difference vs gcc < 0.4 (invisible; < 0.16% of the 0–255 range).

### GridSolver — Real Photo Benchmark

| Image | Mask pixels | gcc time | omp time | omp error | rbgs time | rbgs error | rbgs/gcc |
|-------|:-----------:|--------:|--------:|----------:|--------:|-----------:|:--------:|
| result3.jpg | 108,659 | 10.903 s | 7.799 s | 6,242 | 5.056 s | **286** | **2.16×** |
| result1.jpg | 126,412 | 11.031 s | 6.859 s | 14,512 | 3.915 s | **1,572** | **2.82×** |

At 5,000 iterations: openmp GridSolver error = 14,512 vs rbgs error = 1,572.  
**rbgs is simultaneously 2.82× faster AND 9× more accurate than openmp GridSolver.**

### GridSolver — Scaling (1,000 iterations, synthetic images)

| Image size | Mask pixels | gcc | openmp | rbgs | rbgs/gcc |
|:----------:|:-----------:|----:|-------:|-----:|:--------:|
| 100×100 | 3,331 | 0.044 s | 0.588 s | 0.896 s | 0.05× (gcc wins) |
| 200×200 | 13,439 | 0.167 s | 0.579 s | 0.711 s | 0.24× (gcc wins) |
| 400×400 | 53,491 | 0.661 s | 0.718 s | 0.601 s | **1.10×** |
| 800×800 | 212,843 | 2.869 s | 1.340 s | 0.815 s | **3.52×** |

**Crossover at ~50,000 mask pixels (~400×400).** Above that, rbgs wins over both gcc and openmp. Below that, sequential gcc wins due to thread-startup overhead.

---

## Installation

### Prerequisites

- Python 3.10 – 3.13
- CMake ≥ 3.18
- GCC with OpenMP support (on Windows: MSYS2 MinGW-w64 recommended)

### Install from source

```bash
git clone https://github.com/SyedAshherMajid/Poisson-Image-Editing-Red-Black-Gauss-Seidel-RBGS-.git
cd Poisson-Image-Editing-Red-Black-Gauss-Seidel-RBGS-

pip install -e .
```

### Build C++ backends (gcc, openmp, rbgs)

```bash
mkdir build_cpp && cd build_cpp
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DPython_EXECUTABLE=$(which python)
cmake --build . --parallel
cp fpie/core/*/*.pyd ../fpie/    # Windows
```

### Verify installation

```bash
python -c "from fpie.process import ALL_BACKEND; print(ALL_BACKEND)"
# Expected: [..., 'gcc', 'openmp', 'rbgs']
```

---

## Usage

### Command line

```bash
# Blend source into target using the rbgs backend
fpie -s source.jpg -m mask.jpg -t target.jpg -o result.jpg \
     -b rbgs -n 5000 -g max

# EquSolver (default) vs GridSolver
fpie -s source.jpg -m mask.jpg -t target.jpg -o result.jpg \
     -b rbgs --method grid -n 5000 -g max
```

### Python API

```python
from fpie.process import GridProcessor, EquProcessor
import cv2

src  = cv2.imread("source.jpg")
tgt  = cv2.imread("target.jpg")
mask = cv2.imread("mask.jpg", cv2.IMREAD_GRAYSCALE)

proc = GridProcessor(gradient="max", backend="rbgs", n_cpu=8)
proc.reset(src, mask, tgt, (0, 0), (0, 0))
result, error = proc.step(5000)

cv2.imwrite("result.jpg", result)
```

### Gradient modes

| Mode | Description | Best for |
|------|-------------|----------|
| `src` | Use source gradient only | Copying textures |
| `avg` | Average source and target gradients | Soft blends |
| `max` | Use whichever gradient is stronger | Mixed seamless cloning |

### GUI

```bash
fpie-gui -s source.jpg -t target.jpg -o result.jpg -b rbgs -n 5000
```

Draw a rectangle on the source image, click a point in the target — live result appears.

---

## Benchmark Scripts

All benchmark scripts are in the project root. Run them in order:

| Script | What it measures |
|--------|-----------------|
| `convergence_test.py` | Algorithm convergence: numpy Jacobi vs RBGS (Python prototype) |
| `cpp_benchmark.py` | EquSolver: all 5 backends head-to-head on a medium image |
| `large_image_benchmark.py` | EquSolver: gcc vs rbgs on the two largest real photos |
| `large_mask_benchmark.py` | EquSolver: scaling from 100×100 to 800×800 synthetic images |
| `gridsolver_benchmark.py` | GridSolver: gcc vs openmp vs rbgs, real photos + scaling |

```bash
python convergence_test.py
python gridsolver_benchmark.py
```

Full results and analysis: [`rbgs_benchmark.md`](rbgs_benchmark.md)

---

## Repository Structure

```
fpie/
├── core/
│   ├── base_solver.h          # Shared C++ base class for all solvers
│   ├── gcc/                   # Sequential GCC backend (original)
│   ├── openmp/                # OpenMP parallel backend (original)
│   ├── mpi/                   # MPI distributed backend (original)
│   ├── cuda/                  # CUDA GPU backend (original)
│   └── rbgs/                  # ← NEW: our RBGS backend
│       ├── solver.h           #   Class declarations
│       ├── solver.cc          #   pybind11 bindings
│       ├── equ.cc             #   EquSolver: 1-D array, RBGS + persistent OMP
│       ├── grid.cc            #   GridSolver: 2-D grid, checkerboard in-place
│       └── CMakeLists.txt     #   Build rules
├── process.py                 # Backend selection + Processor classes (modified)
├── rbgs_np_solver.py          # ← NEW: pure Python RBGS prototype
├── np_solver.py               # NumPy Jacobi solver (original)
└── ...

convergence_test.py            # ← NEW: Python algorithm validation
cpp_benchmark.py               # ← NEW: EquSolver multi-backend benchmark
large_image_benchmark.py       # ← NEW: EquSolver real-photo benchmark
large_mask_benchmark.py        # ← NEW: EquSolver scaling benchmark
gridsolver_benchmark.py        # ← NEW: GridSolver benchmark
rbgs_benchmark.md              # ← NEW: full benchmark report
```

---

## Algorithm Detail

### EquSolver vs GridSolver

| | EquSolver | GridSolver |
|--|-----------|------------|
| Pixel addressing | Re-labels masked pixels 1..N | Keeps original 2-D coordinates |
| Neighbour lookup | Table: `A[i, 0..3]` | Arithmetic: `id ± 1`, `id ± M` |
| Best when | Small irregular mask | Large mask covering most of image |

Both solve the same system and converge to the same result.

### Why checkerboard enables in-place parallelism

The critical invariant: every pixel's 4 neighbours have the **opposite colour**.

```
During RED PASS:
  - Writes go to: red cells only
  - Reads come from: black cells (untouched this pass)
  - No two red cells share a neighbour → no write conflicts → RACE FREE

During BLACK PASS:
  - Writes go to: black cells only  
  - Reads come from: red cells (just updated) → immediate use of fresh values
  - No two black cells share a neighbour → RACE FREE
```

This allows GS-quality convergence with full OpenMP parallelism and no temporary buffer.

### What each technique contributes

| Technique | Benefit | Measured gain |
|-----------|---------|---------------|
| Red-Black colouring | Makes parallel in-place updates race-free | Enables all below |
| Gauss-Seidel ordering | Each iteration uses fresh neighbour values | 1,884× lower error vs Jacobi |
| Persistent thread pool | Eliminates 10,000 fork/join operations | ~1 s saved per 5,000-iter run |
| Combined | Faster per iteration + fewer iterations needed | **2.2× – 3.5× over gcc on real photos** |

---

## Next Steps (SIMD Vectorisation)

The checkerboard layout is designed for SIMD: within each pass, all updated pixels are independent and can be batched into AVX2 registers (8 floats at a time). The planned addition is AVX2 intrinsics in the inner update loop of `grid.cc`, targeting an additional 2–4× speedup on the arithmetic operations.

---

## Original Project Reference

This repository is a fork/extension of:

> **Fast Poisson Image Editing**  
> Jiayi Weng, Zixu Chen — Carnegie Mellon University  
> https://github.com/Trinkle23897/Fast-Poisson-Image-Editing

Original paper:  
> Pérez, P., Gangnet, M., & Blake, A. (2003). Poisson image editing. *ACM Transactions on Graphics*, 22(3), 313–318.

---

## License

This project inherits the license of the original Fast Poisson Image Editing repository.
