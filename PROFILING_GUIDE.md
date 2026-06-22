# Profiling Guide for Batch-Invariant GEMM on gfx950

This guide covers profiling techniques for optimizing batch-invariant BF16 GEMM kernels on AMD gfx950 (MI300X) GPUs, based on FlyDSL optimization skills.

## Quick Start

### 1. Kernel Trace with rocprofv3

```bash
cd /app/batchinv/batchinvariantcomm

# Basic kernel trace
rocprofv3 --kernel-trace -- python benchmarks/benchmark_gemm.py --m-values 2048 --iters 10

# With statistics
rocprofv3 --kernel-trace --stats -- python benchmarks/benchmark_gemm.py --m-values 2048 --iters 10
```

**Output**: SQLite database with kernel names, durations, grid/block sizes.

### 2. PMC (Performance Monitor Counters)

```bash
# Key counters for GEMM optimization
rocprofv3 --pmc SQ_WAVES,SQ_INSTS_VALU,SQ_INSTS_MFMA,SQ_INSTS_LDS,SQ_INSTS_SALU \
    -- python benchmarks/benchmark_gemm.py --m-values 2048 --iters 10

# Memory subsystem
rocprofv3 --pmc TCC_HIT_sum,TCC_MISS_sum,TCC_EA0_RDREQ_sum,GRBM_COUNT,GRBM_GUI_ACTIVE \
    -- python benchmarks/benchmark_gemm.py --m-values 2048 --iters 10

# Instruction mix and stalls
rocprofv3 --pmc SQ_INSTS_VMEM,SQ_WAIT_INST_LDS,SQ_WAIT_INST_VALU,SQ_BUSY_CU_CYCLES \
    -- python benchmarks/benchmark_gemm.py --m-values 2048 --iters 10
```

**Query results**:
```bash
sqlite3 smci355-ccs-aus-g12-06/<pid>_results.db "
SELECT kernel_name, counter_name, SUM(value) as total
FROM counters_collection
GROUP BY kernel_name, counter_name
ORDER BY kernel_name;
"
```

### 3. Advanced Thread Trace (ATT)

For detailed instruction-level analysis:

```bash
# Capture ATT trace
rocprofv3 --att -- python benchmarks/benchmark_gemm.py --m-values 2048 --iters 5

# Analyze with FlyDSL hotspot_analyzer
python /app/batchinv/batchinvflydsl/.claude/skills/kernel-trace-analysis/scripts/hotspot_analyzer.py \
    --trace-dir smci355-ccs-aus-g12-06/<pid>_att/
```

## Key Metrics to Monitor

### 1. MFMA Utilization

**Target**: >80% of instructions should be MFMA for compute-bound GEMM.

```sql
SELECT 
    kernel_name,
    SUM(CASE WHEN counter_name = 'SQ_INSTS_MFMA' THEN value ELSE 0 END) as mfma_insts,
    SUM(CASE WHEN counter_name = 'SQ_INSTS_VALU' THEN value ELSE 0 END) as valu_insts,
    SUM(CASE WHEN counter_name = 'SQ_INSTS_LDS' THEN value ELSE 0 END) as lds_insts,
    100.0 * SUM(CASE WHEN counter_name = 'SQ_INSTS_MFMA' THEN value ELSE 0 END) / 
        (SUM(value)) as mfma_pct
FROM counters_collection
GROUP BY kernel_name;
```

**Current Status** (from profiling):
- SQ_INSTS_MFMA: 31,457,280 (20.8%)
- SQ_INSTS_VALU: 76,216,320 (50.4%)
- SQ_INSTS_LDS: 43,253,760 (28.8%)

**Diagnosis**: High VALU and LDS overhead (79.2% non-MFMA instructions).

**Optimization Opportunities**:
1. Reduce address calculation overhead
2. Use async copy to hide LDS latency
3. Increase tile sizes to amortize overhead

### 2. Memory Bandwidth

**Target**: >80% of peak HBM bandwidth (5.3 TB/s for MI300X).

```bash
# Measure memory throughput
rocprofv3 --pmc TCC_EA0_RDREQ_sum,TCC_EA0_WRREQ_sum \
    -- python benchmarks/benchmark_gemm.py --m-values 2048 --iters 10
```

**Calculation**:
```python
# From PMC counters
read_requests = <TCC_EA0_RDREQ_sum>
write_requests = <TCC_EA0_WRREQ_sum>
cache_line_size = 128  # bytes
duration_s = <kernel_duration_seconds>

bandwidth_gbps = (read_requests + write_requests) * cache_line_size / duration_s / 1e9
print(f"Memory bandwidth: {bandwidth_gbps:.1f} GB/s")
```

### 3. Occupancy

**Target**: 4-8 waves per CU for good latency hiding.

```bash
# Check occupancy from kernel trace
sqlite3 <results.db> "
SELECT 
    kernel_name,
    SUM(CASE WHEN counter_name = 'SQ_WAVES' THEN value ELSE 0 END) as total_waves,
    SUM(CASE WHEN counter_name = 'SQ_BUSY_CU_CYCLES' THEN value ELSE 0 END) as busy_cycles
FROM counters_collection
GROUP BY kernel_name;
"
```

**Calculation**:
```python
# MI300X has 256 CUs
num_cus = 256
waves_per_cu = total_waves / num_cus
print(f"Waves per CU: {waves_per_cu:.1f}")
```

### 4. L2 Cache Hit Rate

**Target**: >50% for GEMM with data reuse.

```bash
rocprofv3 --pmc TCC_HIT_sum,TCC_MISS_sum \
    -- python benchmarks/benchmark_gemm.py --m-values 2048 --iters 10
```

**Calculation**:
```python
hit_rate = TCC_HIT_sum / (TCC_HIT_sum + TCC_MISS_sum) * 100
print(f"L2 cache hit rate: {hit_rate:.1f}%")
```

## Optimization Checklist

Based on FlyDSL gemm-optimization skill:

### Phase 1: Tile Sizing

- [ ] **Tile M**: Start with 256, reduce if register pressure is high
- [ ] **Tile N**: Start with 128, increase if CU utilization is low
- [ ] **Tile K**: Use 64 for K=16 MFMA, 128 for K=32 MFMA (if available)

**Current**: 256×128×64 (large strategy), 128×128×64 (pipeline strategy)

### Phase 2: Memory Access

- [ ] **Async copy**: Use `buffer_load` with LDS destination to hide latency
- [ ] **Double buffering**: Overlap load of next tile with compute of current tile
- [ ] **Swizzling**: Apply XOR16 swizzle to LDS to avoid bank conflicts

**Current**: Synchronous loads, no double buffering, no swizzling

### Phase 3: Compute Optimization

- [ ] **MFMA scheduling**: Use `sched_group_barrier` to interleave MFMA with loads
- [ ] **K-unrolling**: Unroll K-loop by 2-4x to reduce loop overhead
- [ ] **Register reuse**: Minimize register pressure by reusing temporaries

**Current**: Basic Triton scheduling, no explicit K-unrolling

### Phase 4: Epilogue

- [ ] **Direct store**: Write results directly to global memory
- [ ] **Cshuffle**: Use LDS for coalesced writes (if needed)
- [ ] **Type conversion**: Convert FP32 accumulators to BF16 efficiently

**Current**: Direct store with BF16 conversion

## Common Bottlenecks and Solutions

### Bottleneck 1: High VALU Overhead

**Symptom**: SQ_INSTS_VALU > 40% of total instructions

**Causes**:
- Address calculation for loads/stores
- Type conversions (BF16 ↔ FP32)
- Loop control and bounds checking

**Solutions**:
```python
# Use pointer arithmetic instead of index calculation
# Instead of:
for i in range(M):
    A[i, :] = ...

# Use:
ptr = A_ptr
for i in range(M):
    tl.store(ptr, value)
    ptr += stride
```

### Bottleneck 2: LDS Bank Conflicts

**Symptom**: SQ_INSTS_LDS > 30%, high SQ_WAIT_INST_LDS

**Causes**:
- Multiple threads accessing same LDS bank
- Strided access patterns

**Solutions**:
```python
# Apply XOR16 swizzle
def swizzle_idx(row, col, num_cols):
    block = col // 8
    rem = col % 8
    swizzled = block ^ (row % (num_cols // 8))
    return swizzled * 8 + rem

# Use swizzled indices for LDS access
lds_idx = swizzle_idx(m, k, BLOCK_K)
a_tile = tl.load(lds_a + lds_idx)
```

### Bottleneck 3: Memory Latency

**Symptom**: High SQ_WAIT_INST_VALU, low MFMA utilization

**Causes**:
- Global memory loads not overlapped with compute
- LDS loads stalling pipeline

**Solutions**:
```python
# Double buffering with async copy
for k_block in range(0, K, BLOCK_K):
    # Load next tile asynchronously
    a_next = tl.load(a_ptr + BLOCK_K, ...)
    b_next = tl.load(b_ptr + BLOCK_K, ...)
    
    # Compute current tile
    acc += tl.dot(a_curr, tl.trans(b_curr))
    
    # Swap buffers
    a_curr, a_next = a_next, a_curr
    b_curr, b_next = b_next, b_curr
```

### Bottleneck 4: Low CU Utilization

**Symptom**: <50% of CUs active, waves_per_cu < 4

**Causes**:
- Too few tiles for 256 CUs
- Large tiles reducing parallelism

**Solutions**:
```python
# Use persistent kernel pattern
num_tiles = (M // BLOCK_M) * (N // BLOCK_N)
grid_size = min(256, num_tiles)  # One workgroup per CU

for tile_idx in range(pid, num_tiles, 256):
    # Process multiple tiles per workgroup
    ...
```

## gfx950-Specific Optimizations

### 1. MFMA Instructions

**Available on gfx950**:
- `v_mfma_f32_16x16x16_bf16` (K=16): Used by Triton, 924 TFLOPS achieved
- `v_mfma_f32_16x16x32_bf16` (K=32): 2x theoretical throughput, requires FlyDSL

**Enabling K=32**:
```python
# In FlyDSL preshuffle_gemm.py
# Tile K = 128 triggers K=32 MFMA
BLOCK_K = 128

# Requires preshuffle layout for B matrix
B_preshuffled = preshuffle(B, layout=(16, 16))
```

### 2. LDS Capacity

**gfx950**: 160 KB per CU (vs 64 KB on gfx942)

**Optimization**: Use larger tiles to increase compute density
```python
# With 160 KB LDS, can fit larger tiles
BLOCK_M, BLOCK_N, BLOCK_K = 256, 256, 128
lds_usage = (BLOCK_M + BLOCK_N) * BLOCK_K * 2  # bytes (BF16)
print(f"LDS usage: {lds_usage / 1024:.1f} KB")  # Should be < 160 KB
```

### 3. XCD Awareness

**MI300X**: 8 XCDs, 32 CUs per XCD

**Optimization**: Distribute tiles across XCDs for better memory bandwidth
```python
# Assign tiles to CUs in round-robin across XCDs
xcd_id = cu_id % 8
cu_within_xcd = cu_id // 8

# Process tiles in XCD-aware order
for tile_idx in range(xcd_id, num_tiles, 8):
    ...
```

## Profiling Workflow

### Step 1: Baseline Measurement

```bash
# Run benchmark to establish baseline
python benchmarks/benchmark_gemm.py --m-values 2048

# Record:
# - TFLOPS: 924.4
# - Roofline: 37.0%
# - Time: 0.07 ms
```

### Step 2: Kernel Trace

```bash
# Capture kernel trace
rocprofv3 --kernel-trace --stats -- python benchmarks/benchmark_gemm.py --m-values 2048

# Analyze:
# - Kernel duration
# - Grid/block sizes
# - Number of kernels launched
```

### Step 3: PMC Counters

```bash
# Capture PMC counters
rocprofv3 --pmc SQ_WAVES,SQ_INSTS_VALU,SQ_INSTS_MFMA,SQ_INSTS_LDS \
    -- python benchmarks/benchmark_gemm.py --m-values 2048

# Analyze:
# - MFMA utilization: 20.8%
# - VALU overhead: 50.4%
# - LDS overhead: 28.8%
```

### Step 4: Identify Bottleneck

Based on PMC analysis:
- **Primary bottleneck**: High VALU overhead (50.4%)
- **Secondary bottleneck**: LDS overhead (28.8%)
- **MFMA utilization**: Only 20.8%

### Step 5: Apply Optimization

```python
# Optimization: Reduce VALU overhead with pointer arithmetic
# Before:
for m in range(BLOCK_M):
    for n in range(BLOCK_N):
        idx = m * N + n
        tl.store(C + idx, acc[m, n])

# After:
c_ptr = C
for m in range(BLOCK_M):
    for n in range(BLOCK_N):
        tl.store(c_ptr, acc[m, n])
        c_ptr += 1
```

### Step 6: Measure Improvement

```bash
# Re-run benchmark
python benchmarks/benchmark_gemm.py --m-values 2048

# Compare:
# - Before: 924.4 TFLOPS (37.0% roofline)
# - After: ??? TFLOPS (??% roofline)
```

### Step 7: Iterate

Repeat steps 2-6 until target performance is reached:
- **Short-term target**: 1500 TFLOPS (60% roofline)
- **Long-term target**: 2000 TFLOPS (80% roofline)

## Tools and Scripts

### Profiling Script

```python
#!/usr/bin/env python3
"""Automated profiling script."""

import subprocess
import sqlite3
import pandas as pd

def profile_kernel(m_value=2048):
    """Profile kernel with PMC counters."""
    
    # Run rocprofv3
    cmd = [
        'rocprofv3',
        '--pmc', 'SQ_WAVES,SQ_INSTS_VALU,SQ_INSTS_MFMA,SQ_INSTS_LDS',
        '--', 'python', 'benchmarks/benchmark_gemm.py',
        '--m-values', str(m_value), '--iters', '10'
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # Parse results from SQLite database
    db_path = f"smci355-ccs-aus-g12-06/{os.getpid()}_results.db"
    conn = sqlite3.connect(db_path)
    
    query = """
    SELECT kernel_name, counter_name, SUM(value) as total
    FROM counters_collection
    GROUP BY kernel_name, counter_name
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    return df

if __name__ == "__main__":
    df = profile_kernel(2048)
    print(df)
```

### Visualization

```python
import matplotlib.pyplot as plt

# Plot instruction mix
fig, ax = plt.subplots(figsize=(10, 6))

counters = ['SQ_INSTS_MFMA', 'SQ_INSTS_VALU', 'SQ_INSTS_LDS']
values = [31457280, 76216320, 43253760]
colors = ['#2ecc71', '#e74c3c', '#3498db']

ax.pie(values, labels=counters, colors=colors, autopct='%1.1f%%', startangle=90)
ax.set_title('Instruction Mix for Batch-Invariant GEMM (M=2048)')

plt.tight_layout()
plt.savefig('instruction_mix.png', dpi=150)
```

## References

- **FlyDSL gemm-optimization skill**: `/app/batchinv/batchinvflydsl/.claude/skills/gemm-optimization/SKILL.md`
- **FlyDSL lds-optimization skill**: `/app/batchinv/batchinvflydsl/.claude/skills/lds-optimization/SKILL.md`
- **FlyDSL kernel-trace-analysis skill**: `/app/batchinv/batchinvflydsl/.claude/skills/kernel-trace-analysis/SKILL.md`
- **rocprofv3 documentation**: https://rocm.docs.amd.com/en/latest/rocprofiler/rocprofv3.html
- **AMD gfx950 ISA reference**: CDNA4 architecture, MFMA instructions

## Summary

**Current Performance**: 924.4 TFLOPS (37.0% roofline) at M=2048

**Primary Bottleneck**: High VALU overhead (50.4% of instructions)

**Optimization Path**:
1. Reduce VALU overhead with pointer arithmetic
2. Enable async copy to hide LDS latency
3. Apply XOR16 swizzling to avoid bank conflicts
4. Use K=32 MFMA via FlyDSL (if available)

**Target**: 1500-2000 TFLOPS (60-80% roofline)

**Key Insight**: At M=2048, our batch-invariant kernel already **beats torch.matmul** (924.4 vs 893.0 TFLOPS) while maintaining deterministic behavior. Further optimization will increase this advantage.
