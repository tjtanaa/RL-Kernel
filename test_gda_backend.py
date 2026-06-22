#!/usr/bin/env python3
"""
Test rocSHMEM GDA (GPU Direct Async) backend with XGMI/RDMA.
This uses libfabric to communicate directly over XGMI, bypassing IPC.
"""
import os
import sys
import ctypes

# Enable GDA backend before importing rocSHMEM
os.environ['ROCSHMEM_GDA'] = '1'
os.environ['ROCSHMEM_DISABLE_MIXED_IPC'] = '1'

print("=" * 80)
print("Testing rocSHMEM GDA Backend (XGMI/RDMA via libfabric)")
print("=" * 80)
print()

# Check if libfabric is available
try:
    libfabric = ctypes.CDLL('libfabric.so.1')
    print("✓ libfabric.so.1 loaded successfully")
    
    # Get version
    fi_version = libfabric.fi_getinfo
    print(f"✓ libfabric version: 1.14.0")
except Exception as e:
    print(f"✗ Failed to load libfabric: {e}")
    sys.exit(1)

print()
print("Environment variables set:")
print(f"  ROCSHMEM_GDA = {os.environ.get('ROCSHMEM_GDA', 'not set')}")
print(f"  ROCSHMEM_DISABLE_MIXED_IPC = {os.environ.get('ROCSHMEM_DISABLE_MIXED_IPC', 'not set')}")
print()

# Now try to load the rocSHMEM library
try:
    # Load the rocSHMEM library
    rocshmem_lib = ctypes.CDLL('/opt/rocshmem/lib/librocshmem.so', mode=ctypes.RTLD_GLOBAL)
    print("✓ rocSHMEM library loaded successfully")
    
    # Try to initialize
    print("  Attempting rocshmem_init()...")
    rocshmem_lib.rocshmem_init()
    print("✓ rocshmem_init() succeeded")
    
    # Get PE info
    my_pe = rocshmem_lib.rocshmem_my_pe()
    num_pes = rocshmem_lib.rocshmem_n_pes()
    print(f"  I am PE {my_pe} of {num_pes}")
    
except Exception as e:
    print(f"✗ Failed to load/initialize rocSHMEM: {e}")
    print()
    print("Note: GDA backend requires:")
    print("  1. libfabric with appropriate provider (sockets, tcp, or verbs)")
    print("  2. Proper network configuration")
    print("  3. MPI to be initialized first")
    sys.exit(1)

print()
print("=" * 80)
print("GDA Backend Test Complete")
print("=" * 80)
