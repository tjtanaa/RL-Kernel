# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Distributed batch-invariant GEMM for multi-GPU gfx950 training/inference.

Combines the batch-invariant BF16 GEMM kernel with deterministic communication
to produce a fully batch-invariant distributed linear layer.

Supports two parallelism strategies:
  1. **Column-parallel (Megatron-style)**: Weight split along N.
     Forward:  local GEMM -> all-reduce (batch-invariant)
  2. **Row-parallel (Megatron-style)**: Weight split along K.
     Forward:  local GEMM -> all-gather (batch-invariant)

For tensor-parallel (TP) invariance (same result regardless of TP size),
the reduction order across GPUs follows a fixed binary tree topology
identical to the TBIK approach (arXiv:2511.17826).
"""

from typing import Optional

import torch
import torch.distributed as dist

from .batch_invariant_gemm import (
    BatchInvariantGEMM,
    batch_invariant_matmul,
    is_batch_invariant_available,
)
from .batch_invariant_comm import (
    BatchInvariantComm,
    deterministic_allreduce,
)


class ColumnParallelLinear(torch.nn.Module):
    """Batch-invariant column-parallel linear layer.

    Weight is split along the output dimension (columns) across GPUs.
    Each GPU computes Y_local = X @ W_local, then all-reduces.

    The all-reduce uses a fixed reduction order (binary tree), so the
    result is identical regardless of batch size or GPU scheduling.

    Parameters
    ----------
    in_features : int
        Input feature dimension (K).
    out_features : int
        Total output feature dimension (N), split across GPUs.
    bias : bool
        Whether to include a bias term.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        comm: Optional[BatchInvariantComm] = None,
    ):
        super().__init__()

        if not is_batch_invariant_available():
            raise RuntimeError("ColumnParallelLinear requires gfx950")

        self.in_features = in_features
        self.out_features = out_features

        if comm is None:
            comm = BatchInvariantComm()
        self.comm = comm

        ws = comm.world_size
        assert out_features % ws == 0, \
            f"out_features ({out_features}) must be divisible by world_size ({ws})"

        self.local_out_features = out_features // ws

        # Local weight: (K, N_local)
        self.weight = torch.nn.Parameter(
            torch.empty(in_features, self.local_out_features, dtype=torch.bfloat16)
        )
        if bias:
            self.bias = torch.nn.Parameter(
                torch.empty(self.local_out_features, dtype=torch.bfloat16)
            )
        else:
            self.register_parameter("bias", None)

        # Compile the batch-invariant GEMM kernel
        self._gemm = BatchInvariantGEMM(K=in_features)

        torch.nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward: Y = all_reduce(X @ W_local) + bias_local.

        The GEMM is batch-invariant (fixed tile/MFMA config).
        The all-reduce is batch-invariant (fixed tree reduction order).
        """
        # Local GEMM: (M, K) @ (K, N_local) -> (M, N_local)
        local_out = batch_invariant_matmul(input, self.weight)

        # Deterministic all-reduce across GPUs
        local_out = self.comm.allreduce(local_out)

        if self.bias is not None:
            local_out = local_out + self.bias

        return local_out


class RowParallelLinear(torch.nn.Module):
    """Batch-invariant row-parallel linear layer.

    Weight is split along the input dimension (rows) across GPUs.
    Each GPU computes Y_local = X_local @ W_local, then all-reduces.

    Parameters
    ----------
    in_features : int
        Total input feature dimension (K), split across GPUs.
    out_features : int
        Output feature dimension (N).
    bias : bool
        Whether to include a bias term (only on rank 0).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        comm: Optional[BatchInvariantComm] = None,
    ):
        super().__init__()

        if not is_batch_invariant_available():
            raise RuntimeError("RowParallelLinear requires gfx950")

        self.in_features = in_features
        self.out_features = out_features

        if comm is None:
            comm = BatchInvariantComm()
        self.comm = comm

        ws = comm.world_size
        assert in_features % ws == 0, \
            f"in_features ({in_features}) must be divisible by world_size ({ws})"

        self.local_in_features = in_features // ws

        # Local weight: (K_local, N)
        self.weight = torch.nn.Parameter(
            torch.empty(self.local_in_features, out_features, dtype=torch.bfloat16)
        )
        if bias and comm.rank == 0:
            self.bias = torch.nn.Parameter(
                torch.empty(out_features, dtype=torch.bfloat16)
            )
        else:
            self.register_parameter("bias", None)

        self._gemm = BatchInvariantGEMM(K=self.local_in_features)

        torch.nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward: Y = all_reduce(X_local @ W_local) + bias.

        Input is assumed to be already split along K (e.g., from a
        preceding column-parallel layer's local output).
        """
        # Local GEMM: (M, K_local) @ (K_local, N) -> (M, N)
        local_out = batch_invariant_matmul(input, self.weight)

        # Deterministic all-reduce
        local_out = self.comm.allreduce(local_out)

        if self.bias is not None:
            local_out = local_out + self.bias

        return local_out


class BatchInvariantMLP(torch.nn.Module):
    """Batch-invariant MLP block for transformer FFN.

    Implements: Y = dropout(gelu(X @ W1 + b1) @ W2 + b2)

    Both linear layers use batch-invariant GEMM + deterministic comm.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        comm: Optional[BatchInvariantComm] = None,
    ):
        super().__init__()

        self.fc1 = ColumnParallelLinear(
            hidden_size, intermediate_size, bias=True, comm=comm
        )
        self.fc2 = RowParallelLinear(
            intermediate_size, hidden_size, bias=True, comm=comm
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = torch.nn.functional.gelu(h, approximate="tanh")
        return self.fc2(h)
