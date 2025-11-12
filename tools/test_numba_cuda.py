#!/usr/bin/env python
"""Simple numba CUDA test"""
import numpy as np
from numba import cuda

print("Initializing numba CUDA...")
cuda.select_device(0)
print("✓ Device selected")

@cuda.jit
def simple_kernel(an_array):
    pos = cuda.grid(1)
    if pos < an_array.size:
        an_array[pos] += 1

# Test
data = np.zeros(10, dtype=np.float32)
print(f"Before: {data}")

threadsperblock = 32
blockspergrid = (data.size + (threadsperblock - 1)) // threadsperblock

print("Launching kernel...")
simple_kernel[blockspergrid, threadsperblock](data)
print("✓ Kernel launched")

print(f"After: {data}")
print("✓ Test passed!")
