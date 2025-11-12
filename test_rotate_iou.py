#!/usr/bin/env python
"""
Quick test for rotate_iou GPU evaluation (the problematic part)
"""
import numpy as np
import torch

print("Step 1: PyTorch CUDA initialization...")
print(f"  PyTorch version: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
print(f"  CUDA device: {torch.cuda.get_device_name(0)}")

# Initialize CUDA with PyTorch
device = torch.device('cuda:0')
dummy = torch.zeros(1).to(device)
print(f"  ✓ PyTorch CUDA context initialized")

print("\nStep 2: Import numba...")
import numba
print(f"  numba version: {numba.__version__}")

print("\nStep 3: Import numba.cuda...")
from numba import cuda
print(f"  ✓ numba.cuda imported")

print("\nStep 4: Import rotate_iou (the critical part)...")
try:
    from pcdet.datasets.kitti.kitti_object_eval_python import rotate_iou
    print(f"  ✓ rotate_iou imported successfully!")
except Exception as e:
    print(f"  ✗ Failed to import rotate_iou:")
    print(f"    {type(e).__name__}: {e}")
    exit(1)

print("\nStep 5: Test rotate_iou_gpu_eval function...")
try:
    # Create dummy boxes for testing
    boxes = np.array([[0, 0, 0, 1, 1, 1, 0]], dtype=np.float32)
    query_boxes = np.array([[0.5, 0, 0, 1, 1, 1, 0]], dtype=np.float32)

    iou = rotate_iou.rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1)
    print(f"  ✓ rotate_iou_gpu_eval executed successfully!")
    print(f"  Result shape: {iou.shape}, values: {iou}")
    print("\n🎉 SUCCESS! numba CUDA context issue is resolved!")

except Exception as e:
    print(f"  ✗ Failed to execute rotate_iou_gpu_eval:")
    print(f"    {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
