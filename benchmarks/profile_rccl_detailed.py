#!/usr/bin/env python3
"""Profile RCCL algorithm selection and timing breakdown."""
import os
os.environ['NCCL_DEBUG'] = 'INFO'
os.environ['NCCL_DEBUG_SUBSYS'] = 'COLL,INIT'
os.environ['NCCL_ALGO'] = ''  # Let NCCL choose

import torch
import torch.distributed as dist
import time

torch.distributed.init_process_group(backend='nccl', init_method='env://')
rank = dist.get_rank()
world_size = dist.get_world_size()

device = torch.device(f'cuda:{rank % 8}')
torch.cuda.set_device(device)

sizes = [1024, 16*1024, 256*1024, 4*1024*1024]

for size in sizes:
    tensor = torch.randn(size, device=device, dtype=torch.float32)
    
    # Warmup
    for _ in range(5):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    
    # Timed
    start = time.perf_counter()
    for _ in range(100):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    
    if rank == 0:
        bus_bw = 2 * (world_size - 1) / world_size * size * 4 / elapsed * 100 / 1e9
        print(f"Size: {size/1024:.1f} KB, Time: {elapsed/100*1e6:.1f} μs, Bus BW: {bus_bw:.1f} GB/s")

dist.destroy_process_group()
