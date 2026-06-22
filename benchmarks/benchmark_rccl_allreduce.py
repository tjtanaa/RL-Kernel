#!/usr/bin/env python3
"""Benchmark RCCL all-reduce on 8x gfx950 GPUs as baseline for comparison with rocSHMEM."""
import os
import sys
import time
import torch
import torch.distributed as dist

def benchmark_rccl_allreduce(local_rank, world_size, sizes, warmup=10, iters=50):
    """Benchmark torch.distributed all_reduce (RCCL backend) at various sizes."""
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=local_rank, world_size=world_size)

    peak_link_bw = 64.0  # GB/s, MI300X XGMI per-link per-direction

    results = []

    if local_rank == 0:
        print("=" * 80)
        print(f"RCCL All-Reduce Benchmark — {world_size} GPUs (gfx950)")
        print("=" * 80)
        print(f"Backend: {dist.get_backend()}")
        print(f"Bus BW formula: 2*(N-1)/N * msg_bytes / time")
        print(f"Peak XGMI link bandwidth (roofline): {peak_link_bw} GB/s per direction\n")
        print(f"{'Elements':>12} {'Size(KB)':>12} {'Time(us)':>12} {'BusBW(GB/s)':>12} {'%Roofline':>12}")
        print("-" * 65)

    for nelem in sizes:
        # bf16 tensor
        tensor = torch.ones(nelem, dtype=torch.bfloat16, device=device) / world_size

        # Warmup
        for _ in range(warmup):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        dist.barrier()

        # Timed
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        dist.barrier()
        t1 = time.perf_counter()

        time_us = (t1 - t0) / iters * 1e6
        msg_bytes = nelem * 2  # bf16 = 2 bytes
        bus_bw = 2.0 * (world_size - 1) / world_size * msg_bytes / (time_us * 1e-6) / 1e9
        roofline_pct = bus_bw / peak_link_bw * 100.0

        results.append({
            "nelem": nelem,
            "size_kb": nelem * 2 / 1024,
            "time_us": time_us,
            "bus_bw_gbps": bus_bw,
            "roofline_pct": roofline_pct,
        })

        if local_rank == 0:
            print(f"{nelem:12d} {nelem * 2 / 1024:12.1f} {time_us:12.2f} {bus_bw:12.3f} {roofline_pct:11.1f}%")

    # Also benchmark with float32 for reference (rocSHMEM native uses float)
    if local_rank == 0:
        print(f"\n{'── float32 (for fair comparison with rocSHMEM float_sum_reduce) ──':^65}")
        print(f"{'Elements':>12} {'Size(KB)':>12} {'Time(us)':>12} {'BusBW(GB/s)':>12} {'%Roofline':>12}")
        print("-" * 65)

    for nelem in sizes:
        tensor = torch.ones(nelem, dtype=torch.float32, device=device) / world_size

        for _ in range(warmup):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        dist.barrier()

        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        dist.barrier()
        t1 = time.perf_counter()

        time_us = (t1 - t0) / iters * 1e6
        msg_bytes = nelem * 4  # float32 = 4 bytes
        bus_bw = 2.0 * (world_size - 1) / world_size * msg_bytes / (time_us * 1e-6) / 1e9
        roofline_pct = bus_bw / peak_link_bw * 100.0

        results.append({
            "nelem": nelem,
            "dtype": "float32",
            "size_kb": nelem * 4 / 1024,
            "time_us": time_us,
            "bus_bw_gbps": bus_bw,
            "roofline_pct": roofline_pct,
        })

        if local_rank == 0:
            print(f"{nelem:12d} {nelem * 4 / 1024:12.1f} {time_us:12.2f} {bus_bw:12.3f} {roofline_pct:11.1f}%")

    dist.destroy_process_group()
    return results


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", "0")))
    world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("OMPI_COMM_WORLD_SIZE", "1")))

    sizes = [
        1024,           # 2 KB (bf16)
        4096,           # 8 KB
        16384,          # 32 KB
        65536,          # 128 KB
        262144,         # 512 KB
        1048576,        # 2 MB
        4194304,        # 8 MB
        16777216,       # 32 MB
        67108864,       # 128 MB
    ]

    benchmark_rccl_allreduce(local_rank, world_size, sizes)


if __name__ == "__main__":
    main()
