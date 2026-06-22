#!/usr/bin/env python3
import os
import torch
import torch.distributed as dist

os.environ["MASTER_ADDR"] = "127.0.0.1"
os.environ["MASTER_PORT"] = "29501"

rank = int(os.environ.get("RANK", "0"))
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
world_size = int(os.environ.get("WORLD_SIZE", "4"))

torch.cuda.set_device(local_rank)
dist.init_process_group("nccl", rank=rank, world_size=world_size)

# Single large all-reduce for profiling
nelem = 4 * 1024 * 1024  # 16 MB
tensor = torch.ones(nelem, dtype=torch.float32, device=f"cuda:{local_rank}")

# Warmup
for _ in range(3):
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()

# Profiled
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()

dist.destroy_process_group()
