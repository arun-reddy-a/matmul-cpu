#!/usr/bin/env python3
"""
Benchmark PyTorch matmul (1024×1024 float32), mirroring benchmark_numpy_matmul.py.
Two cases:
  1. CPU  — regular PyTorch tensors on the CPU
  2. MPS  — Apple GPU via the Metal Performance Shaders backend
Reports mean time (ms) and FLOP/s using the same FLOP count: 2*M*N*K.
"""

import time
import statistics
import torch

M, N, K = 1024, 1024, 1024
FLOPs_PER_MATMUL = 2.0 * M * N * K  # multiply-add per element
NUM_ITERATIONS = 20                  # run multiple times for stable mean
WARMUP = 3                           # warmup runs (not timed)
THROUGHPUT_BATCH = 100               # MPS only: queued matmuls per sync


def sync(device: str) -> None:
    # MPS kernels run asynchronously; wait for the GPU so timings are real.
    if device == "mps":
        torch.mps.synchronize()


def bench(device: str) -> None:
    gen = torch.Generator().manual_seed(42)
    A = (torch.rand((M, K), generator=gen, dtype=torch.float32) * 2 - 1).to(device)
    B = (torch.rand((K, N), generator=gen, dtype=torch.float32) * 2 - 1).to(device)
    C = torch.zeros((M, N), dtype=torch.float32, device=device)

    # Warmup (also triggers MPS kernel compilation / caching)
    for _ in range(WARMUP):
        C.zero_()
        C += A @ B
    sync(device)

    # Timed runs (C += A@B to match 7.cpp / NumPy semantics)
    times_ms = []
    for _ in range(NUM_ITERATIONS):
        C.zero_()
        sync(device)
        t0 = time.perf_counter()
        C += A @ B
        sync(device)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000)

    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.pstdev(times_ms)
    flops_per_sec = (FLOPs_PER_MATMUL / 1e9) / (mean_ms / 1000)

    label = {"cpu": f"CPU, {torch.get_num_threads()} threads", "mps": "MPS / Apple GPU"}[device]
    print(f"--- PyTorch matmul (1024×1024 float32) [{label}] ---")
    print(f"Iterations: {NUM_ITERATIONS}  (warmup: {WARMUP})")
    print(f"Time:       {mean_ms:.2f} ms  (std: {std_ms:.2f} ms)")
    print(f"FLOP/s:     {flops_per_sec:.2f} G/s")

    if device == "mps":
        # Per-call timing above includes CPU->GPU dispatch + sync latency (~0.5 ms).
        # Also report sustained GPU throughput: many matmuls queued, one sync.
        n = THROUGHPUT_BATCH
        sync(device)
        t0 = time.perf_counter()
        for _ in range(n):
            C += A @ B
        sync(device)
        per_ms = (time.perf_counter() - t0) * 1000 / n
        print(f"Throughput: {per_ms:.2f} ms/matmul, {(FLOPs_PER_MATMUL / 1e9) / (per_ms / 1000):.2f} G/s"
              f"  ({n} back-to-back, single sync)")


def main():
    print(f"PyTorch {torch.__version__}")
    bench("cpu")
    print()
    if torch.backends.mps.is_available():
        bench("mps")
    else:
        print("--- PyTorch matmul [MPS] --- skipped: MPS backend not available")


if __name__ == "__main__":
    main()
