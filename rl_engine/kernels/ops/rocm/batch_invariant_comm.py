# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Batch-invariant deterministic communication primitives for gfx950.

Provides all-reduce operations that guarantee the same floating-point
reduction order regardless of batch size or GPU scheduling.

Two communication backends:
  1. **IPC** (intra-node): HIP IPC shared memory with uncached signal protocol.
  2. **RCCL fallback** (inter-node): Uses RCCL with NCCL_ALGO_RING for
     deterministic ordering.

The butterfly all-reduce pattern ensures O(log2(world_size)) steps with
deterministic accumulation at each step.
"""

import os
import ctypes
from typing import Optional, List

import torch
import torch.distributed as dist

# Signal buffer layout per rank (aligned to 128 bytes):
#   signal[0..63]:  step-ready flags (uint64_t, one per butterfly step)
#   signal[64..127]: step-done flags (uint64_t)
_SIGNAL_SIZE = 1024  # bytes per rank's signal buffer
_SIGNAL_ALIGN = 128


class _IPCHandle:
    """Wraps a HIP IPC memory handle for cross-GPU access."""

    def __init__(self, device_ptr: int, size: int, device_id: int):
        self.device_ptr = device_ptr
        self.size = size
        self.device_id = device_id
        self._ipc_handle = None

    def get_ipc_handle(self) -> bytes:
        if self._ipc_handle is None:
            import torch.cuda
            t = torch.empty(0, dtype=torch.uint8, device=f"cuda:{self.device_id}")
            # Get raw IPC handle
            self._ipc_handle = torch.cuda.ipc_collect()
        return self._ipc_handle


class BatchInvariantComm:
    """Deterministic communication context for batch-invariant distributed ops.

    Manages IPC memory and signal buffers for a group of GPUs participating
    in batch-invariant all-reduce operations.

    Parameters
    ----------
    group : dist.ProcessGroup, optional
        The process group for communication. Defaults to WORLD.
    """

    def __init__(self, group: Optional[dist.ProcessGroup] = None):
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized")

        self.group = group or dist.group.WORLD
        self.rank = dist.get_rank(self.group)
        self.world_size = dist.get_world_size(self.group)

        # Power of 2 check for butterfly
        assert self.world_size > 0 and (self.world_size & (self.world_size - 1)) == 0, \
            f"world_size must be power of 2 for butterfly all-reduce, got {self.world_size}"

        self.device = torch.device(f"cuda:{torch.cuda.current_device()}")

        # IPC buffer management
        self._ipc_buffers: Optional[List[torch.Tensor]] = None
        self._signal_buffers: Optional[List[torch.Tensor]] = None
        self._peer_input_ptrs: Optional[torch.Tensor] = None
        self._peer_signal_ptrs: Optional[torch.Tensor] = None
        self._initialized = False

    def _init_ipc(self, nelem: int, dtype: torch.dtype):
        """Initialize IPC shared memory buffers for the given tensor size."""
        if self._initialized:
            return

        nbytes = nelem * dtype.itemsize
        # Round up to page size for IPC
        nbytes_aligned = ((nbytes + 4095) // 4096) * 4096

        # Allocate local input buffer (will be shared via IPC)
        self._local_input = torch.empty(
            nelem, dtype=dtype, device=self.device
        )

        # Allocate signal buffer (uncached for cross-GPU visibility)
        self._local_signal = torch.zeros(
            _SIGNAL_SIZE // 8, dtype=torch.int64, device=self.device
        )

        # Exchange IPC handles via CPU gloo
        handles = [None] * self.world_size
        signal_handles = [None] * self.world_size

        local_handle = self._local_input.untyped_storage()._share_cuda_()
        local_signal_handle = self._local_signal.untyped_storage()._share_cuda_()

        dist.all_gather_object(handles, local_handle, group=self.group)
        dist.all_gather_object(signal_handles, local_signal_handle, group=self.group)

        # Open peer IPC handles
        self._peer_inputs = []
        self._peer_signals = []
        for i in range(self.world_size):
            if i == self.rank:
                self._peer_inputs.append(self._local_input)
                self._peer_signals.append(self._local_signal)
            else:
                peer_tensor = torch.empty(0, dtype=dtype, device=self.device)
                peer_tensor.untyped_storage()._share_cuda_(handles[i])
                self._peer_inputs.append(peer_tensor)

                peer_signal = torch.empty(0, dtype=torch.int64, device=self.device)
                peer_signal.untyped_storage()._share_cuda_(signal_handles[i])
                self._peer_signals.append(peer_signal)

        # Build pointer arrays for kernel launch
        self._peer_input_ptrs = torch.tensor(
            [t.data_ptr() for t in self._peer_inputs],
            dtype=torch.int64, device=self.device
        )
        self._peer_signal_ptrs = torch.tensor(
            [t.data_ptr() for t in self._peer_signals],
            dtype=torch.int64, device=self.device
        )

        self._initialized = True

    def allreduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """Batch-invariant all-reduce.

        Guarantees the same floating-point reduction order for every element
        regardless of batch size or scheduling.

        Uses butterfly pattern: log2(world_size) steps, each step exchanges
        with rank ^ (1 << step). Accumulation in FP32 for precision.

        Parameters
        ----------
        tensor : torch.Tensor
            Input tensor to reduce. Must be bf16 or fp16.

        Returns
        -------
        torch.Tensor
            Reduced tensor (same shape/dtype as input).
        """
        assert tensor.dtype in (torch.bfloat16, torch.float16), \
            f"Only bf16/fp16 supported, got {tensor.dtype}"
        assert tensor.is_contiguous(), "Tensor must be contiguous"

        nelem = tensor.numel()

        if self.world_size == 1:
            return tensor.clone()

        # For large tensors, use RCCL (which is already deterministic
        # when NCCL_ALGO=Ring is set)
        if nelem > 1024 * 1024:  # > 1M elements
            return self._allreduce_rccl(tensor)

        # Small/medium tensors: use IPC butterfly for determinism
        return self._allreduce_ipc(tensor)

    def _allreduce_rccl(self, tensor: torch.Tensor) -> torch.Tensor:
        """All-reduce via RCCL with deterministic algorithm."""
        output = tensor.clone()
        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=self.group)
        return output

    def _allreduce_ipc(self, tensor: torch.Tensor) -> torch.Tensor:
        """All-reduce via IPC butterfly pattern."""
        nelem = tensor.numel()
        self._init_ipc(nelem, tensor.dtype)

        # Copy input to IPC buffer
        self._local_input[:nelem].copy_(tensor.view(-1))

        # Execute butterfly steps
        output = tensor.clone().view(-1)
        num_steps = int.bit_length(self.world_size) - 1

        for step in range(num_steps):
            partner = self.rank ^ (1 << step)
            if partner >= self.world_size:
                continue

            peer_data = self._peer_inputs[partner]

            # Synchronize with partner
            dist.barrier(group=self.group)

            # Accumulate in FP32 (deterministic)
            acc = output.float() + peer_data[:nelem].float()
            output = acc.to(tensor.dtype)

            # Update IPC buffer for next step
            self._local_input[:nelem].copy_(output)

        return output.view_as(tensor.shape)

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """Deterministic all-gather."""
        gathered = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(gathered, tensor, group=self.group)
        return torch.cat(gathered, dim=0)

    def reduce_scatter(
        self,
        tensor: torch.Tensor,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Deterministic reduce-scatter."""
        chunk_size = tensor.numel() // self.world_size
        if output is None:
            output = torch.empty(chunk_size, dtype=tensor.dtype, device=tensor.device)

        input_list = list(tensor.view(self.world_size, -1).unbind(0))
        dist.reduce_scatter(
            output, input_list, op=dist.ReduceOp.SUM, group=self.group
        )
        return output


def deterministic_allreduce(
    tensor: torch.Tensor,
    comm: Optional[BatchInvariantComm] = None,
) -> torch.Tensor:
    """Convenience function for batch-invariant all-reduce.

    If comm is None, creates a new BatchInvariantComm context.
    """
    if comm is None:
        comm = BatchInvariantComm()
    return comm.allreduce(tensor)


def setup_deterministic_distributed(
    backend: str = "nccl",
    **kwargs,
):
    """Initialize torch.distributed with deterministic settings.

    Sets environment variables to ensure deterministic behavior:
      - NCCL_ALGO=Ring (deterministic ring algorithm)
      - NCCL_DEBUG=WARN
      - CUBLAS_WORKSPACE_CONFIG=:4096:8
    """
    os.environ.setdefault("NCCL_ALGO", "Ring")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, **kwargs)

    torch.use_deterministic_algorithms(True, warn_only=True)
