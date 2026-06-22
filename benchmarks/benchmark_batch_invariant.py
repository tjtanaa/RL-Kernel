#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Performance benchmark for batch-invariant BF16 GEMM on gfx950.

Measures:
  1. TFLOPS at various matrix sizes (M, N, K)
  2. Batch invariance overhead vs non-invariant torch.matmul
  3. Roofline analysis: compute-bound vs memory-bound classification
  4. Bandwidth utilization for memory-bound cases
  5. Comm overhead for distributed all-reduce

gfx950 (MI355X) roofline reference:
  - Peak bf16 MFMA: 2.5 PFLOPS (per GPU)
  - HBM3E bandwidth: 8 TB/s
  - LDS bandwidth: ~64 TB/s aggregate (256 CUs * 256 B/cycle * 2.4 GHz)
  - Infinity Fabric: ~1 TB/s per GPU (inter-GPU)

Usage:
  python benchmark_batch_invariant.py [--csv results.csv] [--sizes small,medium,large]
  torchrun --nproc_per_node=8 benchmark_batch_invariant.py --distributed
"""

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

import torch

DEVICE = "cuda"
DTYPE = torch.bfloat16

# gfx950 hardware constants
GFX950_PEAK_BF16_TFLOPS = 2500.0   # 2.5 PFLOPS
GFX950_HBM_BW_TBS = 8.0            # 8 TB/s
GFX950_LDS_BW_TBS = 64.0           # ~64 TB/s aggregate


@dataclass
class BenchmarkResult:
    M: int
    N: int
    K: int
    tflops: float
    time_ms: float
    roofline_pct: float
    is_compute_bound: bool
    method: str


def compute_tflops(M: int, N: int, K: int, time_ms: float) -> float:
    """Compute TFLOPS for GEMM: 2*M*N*K FLOPs."""
    flops = 2.0 * M * N * K
    return flops / (time_ms * 1e-3) / 1e12


def compute_arithmetic_intensity(M: int, N: int, K: int) -> float:
    """Arithmetic intensity = FLOPs / bytes accessed.

    For GEMM: FLOPs = 2*M*N*K
    Bytes = (M*K + K*N) * 2 (bf16) + M*N * 2 (output)
    """
    flops = 2.0 * M * N * K
    bytes_accessed = (M * K + K * N + M * N) * 2  # bf16
    return flops / bytes_accessed


def classify_roofline(M: int, N: int, K: int) -> tuple[bool, float]:
    """Classify as compute-bound or memory-bound.

    Ridge point = peak_TFLOPS / peak_BW
    If arithmetic_intensity > ridge_point: compute-bound
    """
    ai = compute_arithmetic_intensity(M, N, K)
    ridge_point = (GFX950_PEAK_BF16_TFLOPS * 1e12) / (GFX950_HBM_BW_TBS * 1e12)
    is_compute = ai > ridge_point
    return is_compute, ai


def bench_kernel(
    fn,
    warmup: int = 20,
    iters: int = 100,
) -> float:
    """Benchmark a kernel function, return median time in ms."""
    # Warmup
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    # Timed runs
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    times.sort()
    return times[len(times) // 2]  # median


def benchmark_gemm_sizes(
    sizes: List[tuple],
    use_batch_invariant: bool = True,
) -> List[BenchmarkResult]:
    """Benchmark GEMM at multiple sizes."""
    results = []

    for M, N, K in sizes:
        A = torch.randn(M, K, dtype=DTYPE, device=DEVICE)
        B = torch.randn(K, N, dtype=DTYPE, device=DEVICE)

        is_compute, ai = classify_roofline(M, N, K)

        if use_batch_invariant:
            try:
                from rl_engine.kernels.ops.rocm import batch_invariant_matmul
                fn = lambda: batch_invariant_matmul(A, B)
                method = "batch_invariant"
            except (ImportError, RuntimeError):
                print(f"  Skipping batch-invariant for ({M},{N},{K}) - not available")
                continue
        else:
            fn = lambda: torch.matmul(A, B)
            method = "torch_matmul"

        time_ms = bench_kernel(fn)
        tflops = compute_tflops(M, N, K, time_ms)

        if is_compute:
            roofline_pct = tflops / GFX950_PEAK_BF16_TFLOPS * 100
        else:
            # Memory-bound: compare to bandwidth limit
            bytes_accessed = (M * K + K * N + M * N) * 2
            achieved_bw = bytes_accessed / (time_ms * 1e-3) / 1e12
            roofline_pct = achieved_bw / GFX950_HBM_BW_TBS * 100

        result = BenchmarkResult(
            M=M, N=N, K=K,
            tflops=tflops,
            time_ms=time_ms,
            roofline_pct=roofline_pct,
            is_compute_bound=is_compute,
            method=method,
        )
        results.append(result)

    return results


def benchmark_batch_invariance_overhead(
    sizes: List[tuple],
) -> List[dict]:
    """Compare batch-invariant GEMM vs torch.matmul overhead."""
    overhead_results = []

    for M, N, K in sizes:
        A = torch.randn(M, K, dtype=DTYPE, device=DEVICE)
        B = torch.randn(K, N, dtype=DTYPE, device=DEVICE)

        # torch.matmul
        time_torch = bench_kernel(lambda: torch.matmul(A, B))

        # batch-invariant
        try:
            from rl_engine.kernels.ops.rocm import batch_invariant_matmul
            time_bi = bench_kernel(lambda: batch_invariant_matmul(A, B))
        except (ImportError, RuntimeError):
            time_bi = float("nan")

        overhead = ((time_bi - time_torch) / time_torch * 100) if time_bi == time_bi else float("nan")

        overhead_results.append({
            "M": M, "N": N, "K": K,
            "torch_ms": time_torch,
            "bi_ms": time_bi,
            "overhead_pct": overhead,
        })

    return overhead_results


def benchmark_comm(
    sizes: List[int],
) -> List[dict]:
    """Benchmark all-reduce communication overhead."""
    import torch.distributed as dist

    if not dist.is_initialized():
        print("  Skipping comm benchmarks (torch.distributed not initialized)")
        return []

    comm_results = []

    for nelem in sizes:
        tensor = torch.randn(nelem, dtype=DTYPE, device=DEVICE)

        # RCCL all-reduce
        def rccl_fn():
            out = tensor.clone()
            dist.all_reduce(out)
            return out

        time_rccl = bench_kernel(rccl_fn)

        # Batch-invariant all-reduce
        try:
            from rl_engine.kernels.ops.rocm import deterministic_allreduce
            time_bi = bench_kernel(lambda: deterministic_allreduce(tensor))
        except (ImportError, RuntimeError):
            time_bi = float("nan")

        bytes_moved = nelem * 2 * 2 * (dist.get_world_size() - 1) / dist.get_world_size()
        bw_rccl = bytes_moved / (time_rccl * 1e-3) / 1e9  # GB/s

        comm_results.append({
            "nelem": nelem,
            "bytes_MB": nelem * 2 / 1e6,
            "rccl_ms": time_rccl,
            "bi_ms": time_bi,
            "rccl_bw_gbs": bw_rccl,
        })

    return comm_results


# ── Pre-defined size sets ────────────────────────────────────────────────

SMALL_SIZES = [
    (1, 4096, 4096),
    (4, 4096, 4096),
    (8, 4096, 4096),
    (16, 4096, 4096),
]

MEDIUM_SIZES = [
    (32, 4096, 4096),
    (64, 4096, 4096),
    (128, 4096, 4096),
    (64, 8192, 4096),
]

LARGE_SIZES = [
    (256, 4096, 4096),
    (512, 4096, 4096),
    (1024, 4096, 4096),
    (128, 8192, 8192),
]

LLAMA_SIZES = [
    # LLaMA-70B shapes (typical linear layers)
    (1, 8192, 8192),      # attention QKV projection
    (1, 8192, 28672),     # FFN up projection
    (1, 28672, 8192),     # FFN down projection
    (128, 8192, 8192),    # batched attention
    (128, 8192, 28672),   # batched FFN
]

ALL_SIZES = SMALL_SIZES + MEDIUM_SIZES + LARGE_SIZES + LLAMA_SIZES


def print_results(results: List[BenchmarkResult], title: str = ""):
    """Pretty-print benchmark results."""
    if title:
        print(f"\n{'='*80}")
        print(f"  {title}")
        print(f"{'='*80}")

    print(f"{'M':>6} {'N':>6} {'K':>6} {'TFLOPS':>8} {'Time(ms)':>10} "
          f"{'Roofline%':>10} {'Bound':>8} {'Method':>18}")
    print("-" * 80)

    for r in results:
        bound = "Compute" if r.is_compute_bound else "Memory"
        print(f"{r.M:>6} {r.N:>6} {r.K:>6} {r.tflops:>8.1f} {r.time_ms:>10.3f} "
              f"{r.roofline_pct:>9.1f}% {bound:>8} {r.method:>18}")


def save_csv(results: List[BenchmarkResult], filename: str):
    """Save results to CSV."""
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "M", "N", "K", "tflops", "time_ms", "roofline_pct",
            "is_compute_bound", "method"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow(r.__dict__)


def main():
    parser = argparse.ArgumentParser(description="Batch-invariant GEMM benchmark")
    parser.add_argument("--csv", type=str, help="Save results to CSV file")
    parser.add_argument("--sizes", type=str, default="all",
                       choices=["small", "medium", "large", "llama", "all"],
                       help="Size set to benchmark")
    parser.add_argument("--iters", type=int, default=100, help="Iterations per size")
    parser.add_argument("--distributed", action="store_true",
                       help="Include distributed comm benchmarks")
    args = parser.parse_args()

    size_map = {
        "small": SMALL_SIZES,
        "medium": MEDIUM_SIZES,
        "large": LARGE_SIZES,
        "llama": LLAMA_SIZES,
        "all": ALL_SIZES,
    }
    sizes = size_map[args.sizes]

    print(f"Batch-Invariant BF16 GEMM Benchmark (gfx950)")
    print(f"Sizes: {args.sizes} ({len(sizes)} configs)")
    print(f"Peak bf16: {GFX950_PEAK_BF16_TFLOPS:.0f} TFLOPS")
    print(f"HBM BW: {GFX950_HBM_BW_TBS:.1f} TB/s")

    # Batch-invariant GEMM
    bi_results = benchmark_gemm_sizes(sizes, use_batch_invariant=True)
    print_results(bi_results, "Batch-Invariant GEMM")

    # torch.matmul baseline
    torch_results = benchmark_gemm_sizes(sizes, use_batch_invariant=False)
    print_results(torch_results, "torch.matmul (baseline)")

    # Overhead comparison
    overhead = benchmark_batch_invariance_overhead(sizes)
    if overhead:
        print(f"\n{'='*80}")
        print("  Batch Invariance Overhead")
        print(f"{'='*80}")
        print(f"{'M':>6} {'N':>6} {'K':>6} {'torch(ms)':>10} {'BI(ms)':>10} {'Overhead%':>10}")
        print("-" * 60)
        for o in overhead:
            print(f"{o['M']:>6} {o['N']:>6} {o['K']:>6} "
                  f"{o['torch_ms']:>10.3f} {o['bi_ms']:>10.3f} "
                  f"{o['overhead_pct']:>9.1f}%")

    # Distributed benchmarks
    if args.distributed:
        import torch.distributed as dist
        if dist.is_initialized():
            comm_sizes = [1024, 4096, 16384, 65536, 262144, 1048576]
            comm_results = benchmark_comm(comm_sizes)
            if comm_results:
                print(f"\n{'='*80}")
                print("  All-Reduce Communication")
                print(f"{'='*80}")
                print(f"{'Size(MB)':>10} {'RCCL(ms)':>10} {'BI(ms)':>10} {'RCCL(GB/s)':>12}")
                print("-" * 50)
                for c in comm_results:
                    print(f"{c['bytes_MB']:>10.2f} {c['rccl_ms']:>10.3f} "
                          f"{c['bi_ms']:>10.3f} {c['rccl_bw_gbs']:>12.1f}")

    # Save CSV
    if args.csv:
        all_results = bi_results + torch_results
        save_csv(all_results, args.csv)
        print(f"\nResults saved to {args.csv}")


if __name__ == "__main__":
    main()
