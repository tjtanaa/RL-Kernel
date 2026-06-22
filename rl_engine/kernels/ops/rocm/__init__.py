# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ROCm batch-invariant operators for gfx950.

Exports:
  - BatchInvariantGEMM: Fixed-tile bf16 GEMM kernel
  - batch_invariant_matmul: Functional API for C = A @ B
  - batch_invariant_linear: Drop-in F.linear replacement
  - BatchInvariantComm: Deterministic all-reduce context
  - deterministic_allreduce: Functional all-reduce API
  - ColumnParallelLinear: TP column-parallel linear layer
  - RowParallelLinear: TP row-parallel linear layer
"""

from .batch_invariant_gemm import (
    BatchInvariantGEMM,
    batch_invariant_matmul,
    batch_invariant_linear,
    is_batch_invariant_available,
)

from .batch_invariant_comm import (
    BatchInvariantComm,
    deterministic_allreduce,
    setup_deterministic_distributed,
)

from .distributed_gemm import (
    ColumnParallelLinear,
    RowParallelLinear,
    BatchInvariantMLP,
)

__all__ = [
    "BatchInvariantGEMM",
    "batch_invariant_matmul",
    "batch_invariant_linear",
    "is_batch_invariant_available",
    "BatchInvariantComm",
    "deterministic_allreduce",
    "setup_deterministic_distributed",
    "ColumnParallelLinear",
    "RowParallelLinear",
    "BatchInvariantMLP",
]
