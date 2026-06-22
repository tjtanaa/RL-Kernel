#!/usr/bin/env python3
"""
Simple test to enable rocSHMEM GDA backend.
GDA uses XGMI/RDMA directly via libfabric, bypassing IPC.
"""
import os
import sys

print("=" * 80)
print("Testing rocSHMEM GDA Backend (XGMI/RDMA)")
print("=" * 80)
print()

# Set environment variables BEFORE importing rocSHMEM
os.environ['ROCSHMEM_GDA'] = '1'
os.environ['ROCSHMEM_DISABLE_MIXED_IPC'] = '1'

print("Environment variables set:")
for key in ['ROCSHMEM_GDA', 'ROCSHMEM_DISABLE_MIXED_IPC']:
    print(f"  {key} = {os.environ.get(key, 'not set')}")
print()

# Check if rocSHMEM is available
try:
    import rocshmem
    print("✓ rocshmem module imported")
    
    # Initialize
    rocshmem.init()
    print("✓ rocshmem.init() succeeded")
    
    # Get info
    my_pe = rocshmem.my_pe()
    num_pes = rocshmem.n_pes()
    print(f"  I am PE {my_pe} of {num_pes}")
    
    print()
    print("GDA backend appears to be working!")
    
except ImportError as e:
    print(f"✗ rocshmem module not available: {e}")
    print()
    print("Note: Python bindings may not be installed.")
    print("The GDA backend is available in the C/C++ library.")
except Exception as e:
    print(f"✗ Error: {e}")
    print()
    print("This might indicate:")
    print("  1. GDA backend requires libfabric provider configuration")
    print("  2. Network setup needed for RDMA/XGMI")
    print("  3. MPI initialization required first")

print()
print("=" * 80)
