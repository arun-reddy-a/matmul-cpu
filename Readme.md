# Matrix Multiplication (CPU) — Optimization Suite

A progressive series of dense matrix-matrix multiply implementations (1024×1024) demonstrating the impact of compiler flags, loop structure, cache awareness, tiling, and multithreading. Each step adds one or more optimizations; all are benchmarked with [Google Benchmark](https://github.com/google/benchmark).

---

## Prerequisites & Installation

Install dependencies with Homebrew (macOS):

```bash
brew install google-benchmark
brew install pkg-config
brew install libomp
```

- **google-benchmark** — benchmarking framework  
- **pkg-config** — optional; for build systems that use it to find benchmark  
- **libomp** — OpenMP runtime and headers (required for `7.cpp`)

**Python (for NumPy / PyTorch benchmarks):** use a native arm64 Python (not under Rosetta) in a virtual environment and install NumPy and PyTorch inside it:

```bash
cd matmul-cpu
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install numpy torch
```

To run the NumPy benchmark later, activate the same environment (`source .venv/bin/activate`) then run `python3 src/benchmark_numpy_matmul.py` or `./run_all_benchmarks.sh`.

---

## How to Run

From the `matmul-cpu` directory:

```bash
./run_all_benchmarks.sh
```

All source files live in **`src/`**: `src/1.cpp` … `src/7.cpp` and `src/benchmark_numpy_matmul.py`. The script:

- Compiles `src/1.cpp` and `src/2.cpp` with **default** clang (no extra optimization flags).
- Compiles `src/3.cpp`–`src/7.cpp` with **`-O3 -mcpu=native -ffast-math`** (on Apple Silicon, `-mcpu=native` tunes for the host core; `-march=native` only selects a baseline ISA).
- Links `src/7.cpp` with OpenMP (`-lomp` and libomp include/lib paths).
- Runs each benchmark and appends results to **`benchmark_results.txt`**.
- Runs **NumPy** matmul via `src/benchmark_numpy_matmul.py` (same 1024×1024 float32) for comparison with `7.cpp`; requires a Python environment with NumPy (see **Prerequisites**).
- Runs **PyTorch** matmul via `src/benchmark_torch_matmul.py` (same problem) on the **CPU** and on the **MPS** backend (Apple GPU).

---

## Source layout

All benchmarks and the NumPy script are in **`src/`**:

- **`src/1.cpp`** … **`src/7.cpp`** — C++ implementations (see table below).
- **`src/benchmark_numpy_matmul.py`** — NumPy matmul benchmark (1024×1024 float32).
- **`src/benchmark_torch_matmul.py`** — PyTorch matmul benchmark (1024×1024 float32), CPU and MPS.

## Optimizations by File

| File   | Name / focus | Optimizations |
|--------|----------------|---------------|
| **src/1.cpp** | Vanilla matmul | Naive triple loop, runtime dimensions; no compiler optimizations in the script. |
| **src/2.cpp** | Vanilla++ matmul | Same algorithm as 1, but **templated** on `M, N, K` so the compiler can specialize and optimize the inner loops. |
| **src/3.cpp** | Vanilla++ with flags | Same templated naive kernel as 2, built with **`-O3 -mcpu=native -ffast-math`** to enable vectorization and arch-specific tuning. |
| **src/4.cpp** | Register accumulation | Templated kernel plus an **explicit scalar accumulator** in the inner loop (reduces repeated memory writes and helps the compiler keep the value in a register). |
| **src/5.cpp** | Cache-aware loop order | Register accumulation with **loop order** chosen for cache locality (e.g. row-major access, reordered loops) to improve L1/L2 reuse. |
| **src/6.cpp** | Cache-aware + inner tiling | Same cache-friendly structure with **inner-loop tiling** (blocking) so that working set fits better in cache and reuse is maximized. |
| **src/7.cpp** | Tiling + multithreading | Same tiled, register-accumulator kernel with **OpenMP** parallelization over 256×256 row/column tiles, using all cores (`OMP_NUM_THREADS` to override) with dynamic scheduling. |

---

## Benchmark Results (Apple M5)

All benchmarks compute **C += A×B** for **1024×1024** float matrices (2·M·N·K ≈ 2.15G FLOPs per run). Times below are from a single run on an Apple M5 (4P+6E cores, 16 GB, macOS 26.5, native arm64), Apple clang 21, Python 3.14 + NumPy 2.5.5 (Accelerate) + PyTorch 2.15.0; re-run the script to regenerate `benchmark_results.txt`.

| # | Implementation | Time (ms) | CPU (ms) | FLOP/s |
|---|----------------|-----------|----------|--------|
| 1 | Vanilla matmul | 3108 | 3106 | 692 M/s |
| 2 | Vanilla++ (templated) | 3142 | 3139 | 684 M/s |
| 3 | Vanilla++ + flags | 1111 | 1106 | 1.94 G/s |
| 4 | Register accumulation | 1113 | 1109 | 1.94 G/s |
| 5 | Cache-aware loop order | 60.0 | 59.9 | 35.8 G/s |
| 6 | Cache-aware + inner tiling | 51.6 | 51.5 | 41.7 G/s |
| 7 | Tiling + OpenMP (multi-thread) | 13.6 | 109 | 158 G/s |
| — | **NumPy** (`A @ B`, float32) | 1.34 | — | 1605 G/s |
| — | **PyTorch CPU** (`A @ B`, float32) | 1.17 | — | 1833 G/s |
| — | **PyTorch MPS** (Apple GPU), per call | 1.58 | — | 1360 G/s |
| — | **PyTorch MPS** (Apple GPU), sustained† | 0.78 | — | 2753 G/s |

*Time*: wall-clock; *CPU*: total CPU time (for C++ benchmarks; for 7, sum across threads). NumPy/PyTorch use wall-clock only (mean of 20 calls). FLOP/s is reported by each benchmark (wall-clock based for 7). †100 matmuls queued back-to-back with a single GPU sync; the per-call MPS time includes ~0.5 ms of CPU→GPU dispatch and sync latency, which is why the GPU loses to the CPU at this size for single calls (at 2048² and above, MPS is clearly faster).

PyTorch CPU and NumPy both call into Apple Accelerate for matmul, so they land in the same range.

We fall short of NumPy mainly because Accelerate (NumPy's BLAS on macOS) runs the multiply on Apple's SME matrix unit, which reaches ~1.6 TFLOP/s even on a single thread — more than all ten cores' NEON units combined. Our kernels also use those NEON units inefficiently: the inner loop loads and stores `C` on every multiply-add, so it is limited by load/store bandwidth rather than arithmetic, whereas optimized BLAS keeps a block of `C` in registers and packs `A`/`B` into cache-friendly panels.

### Comparing with NumPy

To benchmark **NumPy** matmul (same problem size) after setting up the environment:

```bash
source .venv/bin/activate   # if not already active
python3 src/benchmark_numpy_matmul.py
```

The script reports mean time (ms) and FLOP/s. It is also run automatically at the end of **`./run_all_benchmarks.sh`** (using `.venv/bin/python` if present, otherwise `python3` on your `PATH`); its output is appended to **`benchmark_results.txt`**.

---

## Summary

Going from the naive implementation (1) to the fully optimized, tiled, and parallel one (7) yields a large speedup (on the order of **~230×** in wall time and FLOP/s in the run above), driven by:

1. **Compilation**: templating + `-O3 -mcpu=native -ffast-math`  
2. **Register usage**: explicit accumulator in the inner loop  
3. **Memory hierarchy**: cache-friendly loop order and tiling  
4. **Parallelism**: OpenMP over rows/columns or tiles  

For full, machine-specific numbers and metadata, inspect **`benchmark_results.txt`** after running **`./run_all_benchmarks.sh`**.
