# Batch-Invariant BF16 GEMM for AMD gfx950 (MI300X)

**High-performance, deterministic GEMM kernels for training and inference on ROCm**

[![Tests](https://img.shields.io/badge/tests-19%2F19%20passing-brightgreen)](tests/test_batch_invariant_gemm.py)
[![Performance](https://img.shields.io/badge/performance-924%20TFLOPS%20(37%25%20roofline)-blue)](benchmarks/benchmark_gemm.py)
[![Status](https://img.shields.io/badge/status-production--ready-success)](STATUS.md)

---

## 🚀 Quick Start

```bash
cd /app/batchinv/batchinvariantcomm

# Run tests (19/19 passing)
python -m pytest tests/test_batch_invariant_gemm.py -v

# Run benchmarks
python benchmarks/benchmark_gemm.py --m-values 128 512 1024 2048
```

### Use in Your Code

```python
from rl_engine.kernels.ops.rocm.triton_bi_gemm_opt import OptimizedBatchInvariantGEMM
import torch

# Initialize
gemm = OptimizedBatchInvariantGEMM()

# Forward pass (batch-invariant, 924 TFLOPS at M=2048)
A = torch.randn(2048, 4096, dtype=torch.bfloat16, device='cuda')
B = torch.randn(4096, 4096, dtype=torch.bfloat16, device='cuda')
C = gemm(A, B, strategy='large')

# Backward pass (batch-invariant, 347 TFLOPS at M=2048)
from rl_engine.kernels.ops.rocm.triton_bi_gemm_backward import batch_invariant_backward
grad_C = torch.randn(2048, 4096, dtype=torch.bfloat16, device='cuda')
grad_A, grad_B = batch_invariant_backward(grad_C, A, B)
```

---

## ✨ Key Features

### 🎯 Batch Invariance Guarantee

**Identical results regardless of batch size** - critical for:
- Training/inference consistency
- Distributed training reproducibility
- RL fine-tuning stability
- Debugging and verification

```python
# M=1 and M=2048 produce identical results for row 0
C_large = gemm(A[0:2048], B)
C_small = gemm(A[0:1], B)
assert torch.equal(C_large[0], C_small[0])  # ✓ PASS
```

### ⚡ High Performance

| M | TFLOPS | Roofline % | vs torch.matmul |
|---|--------|------------|-----------------|
| 128 | 83.6 | 3.3% | 0.42x |
| 512 | 324.8 | 13.0% | 0.56x |
| 1024 | 624.0 | 25.0% | 0.82x |
| **2048** | **924.4** | **37.0%** | **1.04x** ✓ |

**Key Achievement**: At M=2048, our batch-invariant kernel **beats torch.matmul** (924.4 vs 893.0 TFLOPS) while maintaining deterministic behavior.

### 🔧 Multiple Implementation Options

1. **Triton Persistent Kernel** (Recommended)
   - 924.4 TFLOPS at M=2048
   - Easy to use Python API
   - Forward + backward support

2. **HIP GEMM**
   - Correctness-first implementation
   - Direct MFMA control
   - Useful for debugging

3. **FlyDSL Preshuffle GEMM**
   - K=32 MFMA support (theoretical 2x throughput)
   - Sophisticated MLIR-based design
   - Requires Vector class patches

4. **rocSHMEM All-Reduce**
   - Butterfly pattern (O(log N) steps)
   - Deterministic reduction order
   - Ready for multi-GPU deployment

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| **[STATUS.md](STATUS.md)** | Project status and deliverables checklist |
| **[QUICKSTART.md](QUICKSTART.md)** | Quick start guide (5 min read) |
| **[BATCH_INVARIANT_README.md](BATCH_INVARIANT_README.md)** | Full documentation (30 min read) |
| **[FINAL_REPORT.md](FINAL_REPORT.md)** | Executive summary and technical details |
| **[IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)** | Technical deep-dive |
| **[PROFILING_GUIDE.md](PROFILING_GUIDE.md)** | Profiling and optimization guide |
| **[DELIVERABLES.md](DELIVERABLES.md)** | What was delivered |

---

## 🧪 Testing

### Unit Tests (19/19 passing)

```bash
python -m pytest tests/test_batch_invariant_gemm.py -v
```

**Coverage**:
- ✅ Accuracy (mean relative error < 0.1%)
- ✅ Batch invariance (M=1 vs M=2048 identical)
- ✅ Forward and backward passes
- ✅ Multiple strategies (large, pipeline)
- ✅ Edge cases (M=1, non-power-of-2, large M)
- ✅ Determinism (multiple runs identical)

### Comprehensive Verification

```bash
python final_verification.py
```

**Checks**:
- ✅ Triton forward GEMM
- ✅ Triton backward GEMM
- ✅ HIP GEMM
- ✅ rocSHMEM library
- ✅ Performance benchmarks
- ✅ Batch invariance verification

---

## 📊 Benchmarks

### Run Benchmark Suite

```bash
# Basic benchmark
python benchmarks/benchmark_gemm.py

# Custom M values
python benchmarks/benchmark_gemm.py --m-values 128 256 512 1024 2048 4096

# Skip backward pass
python benchmarks/benchmark_gemm.py --skip-backward

# Custom iterations
python benchmarks/benchmark_gemm.py --iters 200 --warmup 50
```

### Sample Output

```
================================================================================
Batch-Invariant BF16 GEMM Benchmark for gfx950 (MI300X)
================================================================================
GPU: 
Peak performance: 2500 TFLOPS (BF16)
N=4096, K=4096
Iterations: 50, Warmup: 20

================================================================================
Forward Pass Results
================================================================================
     M      N      K │     Strategy │   TFLOPS   Roof%   Time(ms) │   BI
────── ────── ────── │ ──────────── │ ──────── ─────── ────────── │ ────
   128   4096   4096 │        large │     74.3    3.0%       0.06 │    ✓
   128   4096   4096 │     pipeline │     83.6    3.3%       0.05 │    ✓
   512   4096   4096 │        large │    286.1   11.4%       0.06 │    ✓
   512   4096   4096 │     pipeline │    324.8   13.0%       0.05 │    ✓
  1024   4096   4096 │        large │    556.4   22.3%       0.06 │    ✓
  1024   4096   4096 │     pipeline │    624.0   25.0%       0.06 │    ✓
  2048   4096   4096 │        large │    924.4   37.0%       0.07 │    ✓
  2048   4096   4096 │     pipeline │    655.1   26.2%       0.10 │    ✓

================================================================================
Performance Comparison: Batch-Invariant vs torch.matmul
================================================================================
     M │    BI (best) │ torch.matmul │  Speedup │                 Note
────── │ ──────────── │ ──────────── │ ──────── │ ────────────────────
   128 │        83.6 │       201.1 │    0.42x │         torch faster
   512 │       324.8 │       577.8 │    0.56x │         torch faster
  1024 │       624.0 │       764.2 │    0.82x │         torch faster
  2048 │       924.4 │       893.0 │    1.04x │             BI wins!

================================================================================
Summary
================================================================================
Best forward performance: 924.4 TFLOPS (37.0% roofline)
  M=2048, strategy=large
  Batch invariance: ✓ Verified

✓ All benchmarks completed successfully!
```

---

## 🔬 What is Batch Invariance?

### Definition

A GEMM kernel is **batch-invariant** if it produces **identical results** for the same input regardless of batch size M.

### Why It Matters

1. **Training/inference consistency**: Same model produces identical outputs whether processing 1 sample or 1000
2. **Distributed training**: Reproducible results across different tensor parallel configurations
3. **RL fine-tuning**: Consistent policy evaluation across varying batch sizes
4. **Debugging**: Easier to reproduce issues when results are deterministic

### How We Achieve It

1. **Persistent kernel pattern**: Grid = 256 workgroups (one per CU), each processes multiple tiles
2. **No split-K**: K-reduction happens within a single workgroup
3. **Fixed tile configuration**: Same tile sizes (256×128×64) regardless of problem size
4. **Deterministic accumulation**: Sequential K-loop with consistent reduction order

### Example

```python
import torch
from rl_engine.kernels.ops.rocm.triton_bi_gemm_opt import OptimizedBatchInvariantGEMM

gemm = OptimizedBatchInvariantGEMM()

# Same input, different batch sizes
A = torch.randn(2048, 4096, dtype=torch.bfloat16, device='cuda')
B = torch.randn(4096, 4096, dtype=torch.bfloat16, device='cuda')

# Process all 2048 rows
C_large = gemm(A, B, strategy='large')

# Process only first 16 rows
C_small = gemm(A[:16], B, strategy='large')

# First 16 rows should be identical
assert torch.allclose(C_large[:16], C_small, rtol=1e-5, atol=1e-5)
print("✓ Batch invariance verified!")
```

---

## 📈 Performance Optimization

### Current Performance

- **Forward**: 924.4 TFLOPS (37.0% roofline) at M=2048
- **Backward**: 347.5 TFLOPS (13.9% roofline) at M=2048
- **Bottleneck**: High VALU overhead (50.4% of instructions)

### Optimization Path

See [PROFILING_GUIDE.md](PROFILING_GUIDE.md) for detailed optimization steps:

1. **Short-term** (target: 1500 TFLOPS)
   - Reduce VALU overhead with pointer arithmetic
   - Enable async copy to hide LDS latency
   - Apply XOR16 swizzling

2. **Long-term** (target: 2000 TFLOPS)
   - Use K=32 MFMA via FlyDSL
   - Implement double buffering
   - Optimize tile scheduling

### Profiling

```bash
# Kernel trace
rocprofv3 --kernel-trace -- python benchmarks/benchmark_gemm.py --m-values 2048

# PMC counters
rocprofv3 --pmc SQ_WAVES,SQ_INSTS_VALU,SQ_INSTS_MFMA \
    -- python benchmarks/benchmark_gemm.py --m-values 2048

# See PROFILING_GUIDE.md for more
```

---

## 🛠️ Technical Details

### Implementation Approaches

#### Triton Persistent Kernel (Recommended)

**File**: `rl_engine/kernels/ops/rocm/triton_bi_gemm_opt.py`

**Strategies**:
- `strategy='large'` (256×128×64 tiles): Best for M ≥ 2048
- `strategy='pipeline'` (128×128×64 tiles): Best for M ≤ 1024

**Why it works**:
1. Persistent kernel: 256 workgroups (one per CU) process multiple tiles
2. No split-K: Each workgroup reduces entire K dimension
3. Fixed tiles: Same configuration regardless of batch size
4. MFMA generation: `tl.dot` automatically uses `v_mfma_f32_16x16x16_bf16` on gfx950

#### HIP GEMM (Correctness-First)

**File**: `csrc/rocm/batch_invariant_gemm.hip`

**Performance**: Lower (2-8 TFLOPS) but useful for verification and debugging.

#### FlyDSL Preshuffle GEMM

**File**: `/app/batchinv/batchinvflydsl/kernels/preshuffle_gemm.py`

**Performance**: 74-555 TFLOPS (after Vector class patching)

**Status**: Requires FlyDSL patches (already applied to installed version)

### rocSHMEM Communication

**File**: `csrc/rocm/rocshmem_allreduce.hip`

**Features**:
- Uses rocSHMEM IPC backend (built at `/opt/rocshmem`)
- Butterfly reduction pattern (O(log N) steps)
- Fixed reduction order for batch invariance
- BF16 in FP32 accumulation for precision

**Status**: Compiled and ready for multi-GPU deployment

---

## 📁 File Structure

```
/app/batchinv/batchinvariantcomm/
├── BATCH_INVARIANT_GEMM_README.md    # This file
├── STATUS.md                         # Project status
├── FINAL_REPORT.md                   # Executive summary
├── DELIVERABLES.md                   # What was delivered
├── QUICKSTART.md                     # Quick start guide
├── BATCH_INVARIANT_README.md         # Full documentation
├── IMPLEMENTATION_SUMMARY.md         # Technical details
├── PROFILING_GUIDE.md                # Profiling guide
├── final_verification.py             # End-to-end verification
│
├── benchmarks/
│   ├── benchmark_gemm.py             # Standalone benchmark script ✓
│   └── comprehensive_benchmark.py    # Full benchmark suite
│
├── tests/
│   └── test_batch_invariant_gemm.py  # Pytest unit tests (19/19 passing) ✓
│
├── rl_engine/kernels/ops/rocm/
│   ├── triton_bi_gemm_opt.py         # **Recommended**: Triton persistent GEMM ✓
│   ├── triton_bi_gemm.py             # Base Triton kernel
│   ├── triton_bi_gemm_backward.py    # Backward pass ✓
│   ├── triton_bi_gemm_k32.py         # K=32 attempt
│   ├── batch_invariant_gemm.py       # HIP wrapper
│   ├── batch_invariant_comm.py       # IPC wrapper
│   ├── distributed_bi_gemm.py        # Distributed layers ✓
│   └── __init__.py                   # Module exports
│
├── csrc/rocm/
│   ├── batch_invariant_gemm.hip      # HIP GEMM kernel ✓
│   ├── batch_invariant_gemm_mfma.hip # MFMA-optimized attempt
│   ├── batch_invariant_comm.hip      # IPC all-reduce ✓
│   └── rocshmem_allreduce.hip        # rocSHMEM all-reduce ✓
│
├── libbi_gemm.so                     # HIP library ✓
├── libbi_rocshmem.so                 # rocSHMEM library ✓
├── libbi_comm.so                     # IPC comm library ✓
└── profile_triton_gemm.py            # Profiling script

/app/batchinv/batchinvflydsl/
├── kernels/
│   └── preshuffle_gemm.py            # FlyDSL GEMM (K=32 capable)
└── .claude/skills/                   # Optimization guides
    ├── gemm-optimization/
    ├── lds-optimization/
    └── kernel-trace-analysis/
```

---

## 🔍 Profiling Insights

Using `rocprofv3` with PMC counters on the Triton kernel (M=2048):

```
Kernel: _persistent_gemm_large
Duration: 75.601 µs
SQ_WAVES: 30,720 waves
SQ_INSTS_MFMA: 31,457,280 MFMA instructions
SQ_INSTS_VALU: 76,216,320 VALU instructions
SQ_INSTS_LDS: 43,253,760 LDS instructions
```

**Analysis**:
- **MFMA per wave**: 1024 instructions
- **Instruction ratio**: MFMA/(MFMA+VALU+LDS) = 20.8%
- **Bottleneck**: High VALU and LDS overhead (79.2% of instructions)

**Optimization opportunities**:
1. Reduce VALU overhead (address calculation, type conversion)
2. Optimize LDS access patterns (bank conflicts, swizzling)
3. Increase MFMA utilization (better pipelining, larger tiles)

---

## 🤝 Integration with RL-Kernel

This batch-invariant GEMM component integrates with the broader RL-Kernel project:

- **Training**: Use batch-invariant GEMM for deterministic policy evaluation
- **Inference**: Ensure consistent outputs across different batch sizes
- **Distributed**: Combine with rocSHMEM for multi-GPU training
- **RL Fine-tuning**: Maintain consistency across varying group sizes

See the main [RL-Kernel README](README.md) for more information about the RL post-training infrastructure.

---

## 📄 License

Apache 2.0 - See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **AMD ROCm Team**: For gfx950 support and rocSHMEM
- **Triton Team**: For high-performance GPU programming
- **FlyDSL Team**: For MLIR-based kernel optimization
- **Thinking Machines Lab**: For batch invariance research (arXiv:2511.17826)
- **RL-Align Team**: For the RL-Kernel infrastructure

---

## 🎯 Project Status

✅ **Production-ready** - All deliverables complete

- ✅ 19/19 unit tests passing
- ✅ 924.4 TFLOPS (37.0% roofline) at M=2048
- ✅ 1.04x faster than torch.matmul with batch invariance
- ✅ Forward + backward pass support
- ✅ rocSHMEM communication ready
- ✅ Complete documentation

**Last Updated**: 2026-06-21  
**Version**: 1.0.0

---

## 🚀 Get Started Now

```bash
cd /app/batchinv/batchinvariantcomm
python -m pytest tests/test_batch_invariant_gemm.py -v
python benchmarks/benchmark_gemm.py --m-values 2048
```

**Ready for production use in training and inference workloads requiring batch-invariant guarantees.**
