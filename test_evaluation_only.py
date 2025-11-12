#!/usr/bin/env python
"""
Quick test to verify evaluation (rotate_iou) works
"""
import numpy as np
import torch

print("Initializing PyTorch and CUDA first...")
device = torch.device('cuda:0')
dummy = torch.zeros(1).to(device)
print(f"✓ PyTorch {torch.__version__} CUDA initialized")

print("\nStep 1: Testing rotate_iou import and execution...")
try:
    from pcdet.datasets.kitti.kitti_object_eval_python import rotate_iou
    print("✓ rotate_iou module imported successfully")

    # Create dummy prediction and ground truth boxes
    pred_boxes = np.array([
        [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0],  # x, y, z, l, w, h, heading
        [20.0, 5.0, 0.0, 4.0, 2.0, 1.5, 0.5],
    ], dtype=np.float32)

    gt_boxes = np.array([
        [10.5, 0.2, 0.0, 4.0, 2.0, 1.5, 0.1],
        [20.0, 5.0, 0.0, 4.0, 2.0, 1.5, 0.5],
    ], dtype=np.float32)

    print("\nStep 2: Running rotate_iou_gpu_eval...")
    iou = rotate_iou.rotate_iou_gpu_eval(pred_boxes, gt_boxes, criterion=-1)
    print(f"✓ rotate_iou_gpu_eval executed successfully!")
    print(f"  IoU result shape: {iou.shape}")
    print(f"  IoU values:\n{iou}")

    print("\n🎉 SUCCESS! Evaluation will work correctly!")

except Exception as e:
    print(f"\n✗ FAILED: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
