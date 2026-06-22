#!/usr/bin/env python3
"""Single RCCL all-reduce for profiling with rocprofv3."""
import os
import torch
import torch.distributed as dist

local_rank = int(os.environ.get("LOCAL_RANK", "0"))
world_size = int(os.environ.get("WORLD_SIZE", "1"))
torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")

os.environ["MASTER_ADDR"] = "127.0.0.1"
os.environ["MASTER_PORT"] = "29500"
dist.init_process_group("nccl", rank=local_rank, world_size=world_size)

# Single large all-reduce for profiling
nelem = 16 * 1024 * 1024  # 16M elements = 64 MB (float32)
tensor = torch.ones(nelem, dtype=torch.float32, device=device)

# Warmup
for _ in range(3):
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()
dist.barrier()

# Profiled run
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()
dist.barrier()

dist.destroy_process_group()
