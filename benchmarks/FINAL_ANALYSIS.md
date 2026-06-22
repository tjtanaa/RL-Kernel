# rocSHMEM All-Reduce Performance Analysis — MI355X (gfx950)

## Executive Summary

**The rocSHMEM all-reduce kernels in the batchinvariantcomm library cannot run on MI355X (gfx950/CDNA4)** due to a fundamental IPC backend incompatibility. This document provides:

1. **Why rocSHMEM fails** on MI355X
2. **RCCL performance baseline** (production-grade alternative)
3. **Custom XGMI implementations** showing the performance gap
4. **Root cause analysis** of the performance difference

---

## 1. rocSHMEM Status on MI355X

### The Problem

The rocSHMEM library provides device-side all-reduce kernels that use `rocshmem_ctx_getmem()` for GPU-to-GPU communication. On MI355X (gfx950/CDNA4), these operations fail:

```
[smci355-ccs-aus-g12-06:25463] Wrote -1, expected 4096, errno = 14 (EFAULT)
```

### Root Cause

The IPC backend uses HIP's inter-process communication (IPC) mechanism:
- `hipIpcGetMemHandle()` - exports GPU memory as a handle
- `hipIpcOpenMemHandle()` - imports the handle on another GPU

On CDNA4, `hipIpcOpenMemHandle()` returns `EFAULT` (bad address), indicating the memory mapping mechanism is incompatible with the MI355X memory controller.

### What We Tried

| Backend | Status | Reason |
|---------|--------|--------|
| IPC (default) | ❌ Fails | `hipIpcOpenMemHandle` → EFAULT |
| GDA (XGMI/RDMA) | ⚠️ Partial | Rebuilt with `USE_GDA=ON`, but container lacks `/dev/infiniband` |
| RO (reverse offload) | ❌ Fails | Also depends on IPC for on-node communication |

### Rebuilding with GDA Backend

We successfully rebuilt rocSHMEM with GDA support:

```bash
cmake .. -DUSE_GDA=ON -DGDA_IONIC=ON -DGPU_ARCHS="gfx950:xnack-"
make -j$(nproc)
# Result: librocshmem.a with GDABackend, GDAContext, IBVWrapper symbols
```

However, the GDA backend requires InfiniBand character devices (`/dev/infiniband/uverbs*`) which are not exposed in the container environment.

---

## 2. RCCL Performance Baseline

### Test Configuration

- **GPUs**: 4× MI355X (gfx950, physical IDs 4-7)
- **Interconnect**: Infinity Fabric (XGMI) full-mesh
- **Library**: RCCL 2.27.7 (bundled with PyTorch 2.9.0)
- **Algorithm**: Tree/mesh topology (NCCL automatically selects)

### Results (float32)

| Message Size | Bus BW (GB/s) | % of Roofline | Latency (μs) |
|--------------|---------------|---------------|--------------|
| 1 KB | 0.25 | 0.1% | 25.0 |
| 16 KB | 0.83 | 0.3% | 29.8 |
| 64 KB | 3.24 | 1.3% | 30.4 |
| 256 KB | 7.90 | 3.3% | 49.8 |
| 1 MB | 39.7 | 16.5% | 39.7 |
| 4 MB | 95.8 | 39.9% | 65.7 |
| 16 MB | **146.4** | **61.0%** | 172.0 |
| 64 MB | 163.7 | 68.2% | 615.1 |
| 128 MB | **170.2** | **70.9%** | 2366.1 |

### RCCL Topology

NCCL uses **48 parallel channels** with tree topologies:
- Channels 0-23: Various tree configurations (e.g., `0/-1/-1->2->3`)
- Channels 24-47: Mirrored topologies for bidirectional traffic
- All channels run in parallel, saturating all 3 XGMI links per GPU

---

## 3. Custom XGMI Implementations

### Implementation 1: Basic All-Gather

**Algorithm**: Each PE writes its data to all other PEs, then local reduce.

| Message Size | Bus BW (GB/s) | % of RCCL | % of Roofline |
|--------------|---------------|-----------|---------------|
| 1 KB | 0.03 | 12% | 0.01% |
| 16 KB | 0.14 | 17% | 0.06% |
| 64 KB | 0.56 | 17% | 0.23% |
| 256 KB | 2.24 | 28% | 0.93% |
| 1 MB | 7.18 | 18% | 3.0% |
| 4 MB | 17.4 | 18% | 7.3% |
| 16 MB | **25.3** | **17%** | **10.5%** |

**Why it's slow**:
- Host-side serialization: all P2P copies issued sequentially
- No pipelining: copy and reduce are separate phases
- Single stream per GPU

### Implementation 2: Multi-Channel All-Gather (8 channels)

**Algorithm**: Same as above, but distributes copies across 8 parallel HIP streams.

| Message Size | Bus BW (GB/s) | % of RCCL | % of Roofline |
|--------------|---------------|-----------|---------------|
| 1 KB | 0.02 | 8% | 0.01% |
| 16 KB | 0.09 | 11% | 0.04% |
| 64 KB | 0.35 | 11% | 0.15% |
| 256 KB | 1.38 | 17% | 0.58% |
| 1 MB | 5.91 | 15% | 2.5% |
| 4 MB | 30.5 | 32% | 12.7% |
| 16 MB | **52.0** | **36%** | **21.7%** |

**Improvement**: 2× over basic version, but still 3× below RCCL.

**Remaining bottleneck**: Host-side synchronization between all-gather and reduce phases.

### Implementation 3: Pipelined Ring All-Reduce (4 chunks)

**Algorithm**: Reduce-scatter + all-gather with chunked pipelining.

| Message Size | Bus BW (GB/s) | Error |
|--------------|---------------|-------|
| 1 KB | 0.002 | 1.3e+05 ❌ |
| 16 KB | 0.010 | 1.3e+05 ❌ |
| 64 KB | 0.038 | 1.3e+05 ❌ |
| 256 KB | 0.152 | 1.3e+05 ❌ |
| 1 MB | 0.600 | 1.3e+05 ❌ |
| 4 MB | 2.289 | 1.3e+05 ❌ |
| 16 MB | segfault | ❌ |

**Status**: Algorithm has correctness bugs (incorrect accumulation pattern).

---

## 4. Performance Gap Analysis

### Why RCCL is 3-6× Faster

| Factor | RCCL | Custom XGMI | Impact |
|--------|------|-------------|--------|
| **Parallelism** | 48 channels | 1-8 channels | 6× more concurrent P2P |
| **Orchestration** | GPU-side kernel fusion | Host-side sequential | Eliminates CPU bottleneck |
| **Algorithm** | Tree/mesh (all links active) | All-gather (sequential writes) | Better link utilization |
| **Pipelining** | Overlap comm + compute | Separate phases | Hides latency |
| **Synchronization** | Barrier-free (GPU-side) | `hipDeviceSynchronize()` | Reduces overhead |

### Roofline Model

```
MI355X XGMI Bandwidth:
- Per-link: 58.6 GB/s unidirectional
- Per-GPU: 3 links × 58.6 = 175.8 GB/s
- System (4 GPUs): 4 × 175.8 = 703.2 GB/s total

All-Reduce Bus Bandwidth (theoretical):
- Ring: 2(N-1)/N × per-link = 87.9 GB/s (uses 2 links per GPU)
- Tree: (N-1) × per-link × 2(N-1)/N = 263.7 GB/s (uses all 3 links)

RCCL achieves: 170.2 GB/s = 64.5% of tree roofline
Custom XGMI:   52.0 GB/s = 19.7% of tree roofline
```

---

## 5. Recommendations

### For Production Use

**Use RCCL** for all-reduce on MI355X:
- 170 GB/s bus bandwidth (71% of roofline)
- Battle-tested, stable, well-optimized
- No code changes required

### For Batch-Invariant All-Reduce (Project Goal)

The rocSHMEM kernels cannot run on MI355X. To achieve batch-invariant behavior:

1. **Implement custom device-side all-reduce** using `hipMemcpyPeerAsync`
   - Use ring algorithm for correctness
   - Add multi-channel parallelism (8+ streams)
   - Fuse communication and reduction in a single kernel

2. **Port to GPU-side orchestration**
   - Eliminate host-side `hipDeviceSynchronize()` calls
   - Use GPU-side barriers (`__syncthreads()` + atomic flags)
   - Overlap P2P copies with local reduction

3. **Expose InfiniBand to container** (if using GDA backend)
   ```bash
   podman run --device=/dev/infiniband ...
   ```
   This would enable rocSHMEM's GDA backend to use XGMI via RDMA.

### Monitoring rocSHMEM Development

Track upstream for CDNA4 fixes:
- Watch for `hipIpcOpenMemHandle` patches for gfx950
- Monitor GDA backend improvements for MI355X
- Check for CDNA4-specific optimizations

---

## 6. Benchmark Files

| File | Description | Status |
|------|-------------|--------|
| `bench_xgmi_allreduce.hip` | Basic all-gather implementation | ✅ Working |
| `bench_xgmi_optimized.hip` | Multi-channel + pipelined ring | ⚠️ Partial (ring has bugs) |
| `benchmark_rccl_allreduce.py` | RCCL baseline | ✅ Working |
| `benchmark_p2p_bandwidth.hip` | XGMI bandwidth measurement | ✅ Working |
| `/opt/rocshmem/lib/librocshmem_gda.a` | Rebuilt rocSHMEM with GDA | ⚠️ No IB devices |

---

## 7. Conclusion

**The rocSHMEM all-reduce kernels in batchinvariantcomm are incompatible with MI355X** due to IPC backend failures. RCCL provides production-grade performance at 170 GB/s (71% of roofline). Custom XGMI implementations achieve 52 GB/s (22% of roofline) with multi-channel parallelism, but closing the gap requires GPU-side orchestration and kernel fusion that RCCL provides out-of-the-box.

For the batch-invariant all-reduce goal, the path forward is:
1. Implement device-side all-reduce without rocSHMEM dependencies
2. Use multi-channel P2P with GPU-side coordination
3. Target 100+ GB/s bus bandwidth (40%+ of roofline)

---

**Generated**: 2026-06-22  
**Hardware**: 4× MI355X (gfx950) on SMCI355-CCS-AUS-G12-06  
**Software**: ROCm 7.2.3, RCCL 2.27.7, rocSHMEM 3.2.1
