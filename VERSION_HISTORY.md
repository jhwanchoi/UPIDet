# Version History for UPIDet Environment

## 2025-01-11 - Current Working Environment (Before Multi-GPU Fix Attempt)

### Status
- ✅ Single GPU training: WORKING
- ❌ Multi-GPU training: NCCL error (ncclInvalidUsage)
- ✅ Evaluation: WORKING (with cuda-python fix)
- ✅ Demo/Inference: WORKING

### Python & Core
- Python: 3.8
- uv: latest

### PyTorch Stack (CRITICAL - DO NOT CHANGE WITHOUT BACKUP)
- torch: 1.9.0+cu111
- torchvision: 0.10.0+cu111
- torchaudio: 0.9.0
- NCCL version: 2.7.8 (built into PyTorch 1.9.0)

### Sparse Convolution
- spconv-cu111: 2.1.25

### CUDA & GPU
- CUDA Runtime: 11.1 (from PyTorch)
- CUDA Toolkit: 11.7 (for building extensions)
- CUDA Driver: 13.0 (580.95.05)
- GPUs: 8x RTX 3090

### Critical Dependencies
- numba: 0.58.1 (upgraded from 0.53.1 for CUDA 13.0)
- llvmlite: 0.41.1 (upgraded with numba)
- cuda-python: 12.3.0 (CRITICAL for rotate_iou_gpu_eval)
- numpy: 1.21.6 (pinned <1.22 for numba compatibility)

### Other Key Packages
- opencv-python: 4.10.0.84
- kornia: 0.5.11
- open3d: 0.18.0
- SharedArray: 3.2.4
- easydict: 1.13
- pycocotools: 2.0.8
- scikit-image: 0.24.0
- terminaltables: 3.1.10
- tensorboardX: 2.6.2.2

### Known Issues
- Multi-GPU NCCL error with RTX 3090 + Driver 580.95.05
- NCCL 2.7.8 too old for this GPU/driver combination
- Attempted fixes: NCCL_P2P_DISABLE=1, NCCL_IB_DISABLE=1 (failed)

### Code Modifications
- database_sampler.py: np.int → np.int32 (fixed deprecation)
- upidet.yaml: USE_ROAD_PLANE: False
- rotate_iou.py: cuda.select_device() commented out
- dist_train.sh: Added PYTHON_CMD support

---

## 2025-01-11 17:20 - Multi-GPU Support SUCCESS ✅

### Status
- ✅ Single GPU training: WORKING
- ✅ Multi-GPU training (2 GPUs): WORKING (~1.2s/it)
- ✅ Multi-GPU training (8 GPUs): WORKING (~1.7s/it)
- ✅ Evaluation: WORKING
- ✅ Demo/Inference: WORKING

### Changes Applied
- torch: 1.9.0+cu111 → **1.10.2+cu113**
- torchvision: 0.10.0+cu111 → **0.11.3+cu113**
- torchaudio: 0.9.0 → **0.10.2+cu113**
- NCCL: 2.7.8 → **21.0.3 (2.10.3)**

### Compatibility Verified
- ✅ spconv-cu111 2.1.25: Works with PyTorch 1.10.2+cu113
- ✅ numba 0.58.1 + cuda-python 12.3.0: Compatible
- ✅ CUDA extensions: Rebuilt successfully
- ✅ All custom ops (iou3d_nms, roiaware_pool3d, etc.): Working

### Critical Fix: CUDA_VISIBLE_DEVICES Issue
**Problem**: Environment had `CUDA_VISIBLE_DEVICES=0` set, causing multi-GPU to fail
- Requesting 8 GPUs but only GPU 0 was visible
- NCCL tried to initialize 8 processes on 1 GPU → ncclInvalidUsage error

**Solution**:
- Makefile updated to `unset CUDA_VISIBLE_DEVICES` before multi-GPU training
- Or manually: `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` when launching

### Makefile Configuration
- BATCH_SIZE: 2 (per GPU)
- NGPUS: 8
- Total batch size: 16 (automatically calculated)
- Automatically unsets CUDA_VISIBLE_DEVICES for multi-GPU training

### Usage
```bash
# Single GPU training
make train

# Multi-GPU training (8 GPUs) - now works correctly!
make train-multi-gpu
```

### Rollback Plan (if needed)
```bash
# Restore to PyTorch 1.9.0+cu111 environment:
bash rollback_to_working.sh
```

