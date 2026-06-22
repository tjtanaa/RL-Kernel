# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for batch-invariant deterministic communication operations.

Requires torch.distributed initialized (run with torchrun or mpirun).
"""

import os
import pytest
import torch
import torch.distributed as dist

try:
    from rl_engine.kernels.ops.rocm import (
        BatchInvariantComm,
        deterministic_allreduce,
        is_batch_invariant_available,
    )
except ImportError:
    is_batch_invariant_available = lambda: False

DEVICE = "cuda"
DTYPE = torch.bfloat16
RTOL = 1e-2
ATOL = 1e-2


def _init_dist():
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))


def _skip_if_no_dist():
    try:
        _init_dist()
    except Exception:
        pytest.skip("torch.distributed not available")


def _skip_if_single_gpu():
    _skip_if_no_dist()
    if dist.get_world_size() < 2:
        pytest.skip("Need >= 2 GPUs for comm tests")


class TestDeterministicAllReduce:
    """Test that all-reduce produces correct and deterministic results."""

    def test_correctness_sum(self):
        _skip_if_no_dist()
        comm = BatchInvariantComm()

        tensor = torch.randn(1024, dtype=DTYPE, device=DEVICE)
        result = comm.allreduce(tensor)

        # Gather all tensors and compute reference sum
        gathered = [torch.zeros_like(tensor) for _ in range(comm.world_size)]
        dist.all_gather(gathered, tensor, group=comm.group)
        ref = sum(t.float() for t in gathered).to(DTYPE)

        torch.testing.assert_close(result, ref, rtol=RTOL, atol=ATOL)

    def test_determinism_across_runs(self):
        _skip_if_no_dist()
        comm = BatchInvariantComm()

        tensor = torch.randn(4096, dtype=DTYPE, device=DEVICE)
        results = [comm.allreduce(tensor) for _ in range(5)]

        for i in range(1, 5):
            assert torch.equal(results[0], results[i]), \
                f"Non-deterministic all-reduce: run 0 != run {i}"

    def test_different_batch_sizes_same_result(self):
        """All-reducing the same data embedded in different-size tensors
        should produce identical results for the shared elements."""
        _skip_if_no_dist()
        comm = BatchInvariantComm()

        # Small tensor
        small = torch.randn(256, dtype=DTYPE, device=DEVICE)
        result_small = comm.allreduce(small)

        # Same data in larger tensor
        large = torch.randn(1024, dtype=DTYPE, device=DEVICE)
        large[:256] = small
        result_large = comm.allreduce(large)

        assert torch.equal(result_small, result_large[:256]), \
            "All-reduce not batch-invariant: same data, different result"


class TestAllGather:
    def test_all_gather_correctness(self):
        _skip_if_no_dist()
        comm = BatchInvariantComm()

        tensor = torch.randn(256, dtype=DTYPE, device=DEVICE)
        result = comm.all_gather(tensor)

        assert result.shape[0] == 256 * comm.world_size

        # Verify our rank's chunk
        rank_chunk = result[comm.rank * 256:(comm.rank + 1) * 256]
        assert torch.equal(rank_chunk, tensor)


class TestReduceScatter:
    def test_reduce_scatter_correctness(self):
        _skip_if_no_dist()
        comm = BatchInvariantComm()

        total_size = 1024 * comm.world_size
        tensor = torch.randn(total_size, dtype=DTYPE, device=DEVICE)

        result = comm.reduce_scatter(tensor)
        assert result.shape[0] == 1024

        # Reference: sum of all ranks' chunks at our rank's position
        gathered = [torch.zeros_like(tensor) for _ in range(comm.world_size)]
        dist.all_gather(gathered, tensor, group=comm.group)

        chunk_start = comm.rank * 1024
        chunk_end = chunk_start + 1024
        ref = sum(t[chunk_start:chunk_end].float() for t in gathered).to(DTYPE)

        torch.testing.assert_close(result, ref, rtol=RTOL, atol=ATOL)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
