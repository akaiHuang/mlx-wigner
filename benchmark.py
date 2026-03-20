"""
Benchmark: mlx-wigner (GPU) vs sympy.physics.wigner (CPU)

Author: Sheng-Kai Huang
"""

import time
import sys

import mlx.core as mx
import numpy as np


def benchmark_mlx(batch_sizes=(1, 10, 100, 1000, 10000, 100000)):
    """Benchmark mlx-wigner 3j on GPU for various batch sizes."""
    from mlx_wigner import wigner_3j

    print("=" * 70)
    print("mlx-wigner GPU benchmark (Wigner 3j)")
    print("=" * 70)

    for N in batch_sizes:
        # Random valid quantum numbers: j in {0, 0.5, 1, ..., 5}
        rng = np.random.default_rng(42)
        j_vals = rng.choice(np.arange(0, 5.5, 0.5), size=(N, 3))
        j1 = mx.array(j_vals[:, 0], dtype=mx.float32)
        j2 = mx.array(j_vals[:, 1], dtype=mx.float32)
        j3 = mx.array(j_vals[:, 2], dtype=mx.float32)

        # m = 0 for simplicity (always valid if triangle holds)
        m1 = mx.zeros(N, dtype=mx.float32)
        m2 = mx.zeros(N, dtype=mx.float32)
        m3 = mx.zeros(N, dtype=mx.float32)

        # Warm-up
        result = wigner_3j(j1, j2, j3, m1, m2, m3)
        mx.eval(result)

        # Timed run
        start = time.perf_counter()
        result = wigner_3j(j1, j2, j3, m1, m2, m3)
        mx.eval(result)
        elapsed = time.perf_counter() - start

        print(f"  N = {N:>7d}  |  {elapsed*1000:8.2f} ms  |  {N/elapsed:12.0f} symbols/sec")

    print()


def benchmark_sympy(N_max=1000):
    """Benchmark sympy.physics.wigner on CPU for comparison."""
    try:
        from sympy.physics.wigner import wigner_3j as sympy_3j
    except ImportError:
        print("sympy not installed, skipping CPU benchmark.")
        print("Install with: pip install sympy")
        return

    print("=" * 70)
    print("sympy CPU benchmark (Wigner 3j)")
    print("=" * 70)

    rng = np.random.default_rng(42)

    for N in [1, 10, 100, 1000]:
        if N > N_max:
            break

        j_vals = rng.choice(np.arange(0, 5.5, 0.5), size=(N, 3))

        start = time.perf_counter()
        for i in range(N):
            j1, j2, j3 = j_vals[i]
            float(sympy_3j(j1, j2, j3, 0, 0, 0))
        elapsed = time.perf_counter() - start

        print(f"  N = {N:>7d}  |  {elapsed*1000:8.2f} ms  |  {N/elapsed:12.0f} symbols/sec")

    print()


def benchmark_6j():
    """Benchmark Wigner 6j symbols on GPU."""
    from mlx_wigner import wigner_6j

    print("=" * 70)
    print("mlx-wigner GPU benchmark (Wigner 6j)")
    print("=" * 70)

    rng = np.random.default_rng(42)

    for N in [1, 10, 100, 1000, 10000]:
        j_vals = rng.choice(np.arange(0, 4.0, 0.5), size=(N, 6))
        arrays = [mx.array(j_vals[:, i], dtype=mx.float32) for i in range(6)]

        # Warm-up
        result = wigner_6j(*arrays)
        mx.eval(result)

        start = time.perf_counter()
        result = wigner_6j(*arrays)
        mx.eval(result)
        elapsed = time.perf_counter() - start

        print(f"  N = {N:>7d}  |  {elapsed*1000:8.2f} ms  |  {N/elapsed:12.0f} symbols/sec")

    print()


def benchmark_9j():
    """Benchmark Wigner 9j symbols on GPU."""
    from mlx_wigner import wigner_9j

    print("=" * 70)
    print("mlx-wigner GPU benchmark (Wigner 9j)")
    print("=" * 70)

    rng = np.random.default_rng(42)

    for N in [1, 10, 100, 1000]:
        j_vals = rng.choice(np.arange(0, 3.0, 0.5), size=(N, 9))
        arrays = [mx.array(j_vals[:, i], dtype=mx.float32) for i in range(9)]

        # Warm-up
        result = wigner_9j(*arrays)
        mx.eval(result)

        start = time.perf_counter()
        result = wigner_9j(*arrays)
        mx.eval(result)
        elapsed = time.perf_counter() - start

        print(f"  N = {N:>7d}  |  {elapsed*1000:8.2f} ms  |  {N/elapsed:12.0f} symbols/sec")

    print()


if __name__ == "__main__":
    print()
    print("mlx-wigner: GPU-accelerated Wigner symbols benchmark")
    print("Author: Sheng-Kai Huang")
    print()

    benchmark_mlx()
    benchmark_sympy(N_max=1000)
    benchmark_6j()
    benchmark_9j()

    print("Done.")
