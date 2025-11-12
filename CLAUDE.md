# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

UPIDet is a cross-modal 3D object detection system that combines LiDAR point clouds and camera images. Based on OpenPCDet, it introduces normalized local coordinate map estimation and point-to-pixel modules to enhance detection performance by leveraging both modalities. The system achieves top performance on KITTI benchmark, particularly in cyclist detection.

## Installation and Setup

### Initial Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Install spconv (required sparse convolution library)
# For PyTorch 1.1: use spconv v1.0 (commit 8da6f96)
# For PyTorch 1.3+: use spconv v1.2 or latest spconv v2.x
# See docs/INSTALL.md for detailed version compatibility

# Build the project with CUDA extensions
python setup.py develop
```

### Dataset Preparation

**KITTI Dataset:**
```bash
# After downloading KITTI 3D object detection dataset, generate data infos:
python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml

# Download KINS segmentation annotations (instance masks) and replace the generated pkl files
# Required for the 2D auxiliary task (semantic segmentation)
```

**Waymo Dataset:**
```bash
# Install waymo-open-dataset
pip3 install waymo-open-dataset-tf-2-5-0 --user

# Extract point clouds and generate data infos (takes several hours)
python -m pcdet.datasets.waymo.waymo_dataset --func create_waymo_infos \
    --cfg_file tools/cfgs/dataset_configs/waymo_dataset.yaml

# For Waymo: checkout branch "waymo_lidar" for single-modal training,
# then checkout "waymo" for cross-modal training using single-modal weights
```

## Common Commands

### Training

**Single GPU:**
```bash
cd tools
python train.py --cfg_file ./cfgs/kitti_models/upidet.yaml
```

**Multi-GPU (4 GPUs):**
```bash
cd tools
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/dist_train.sh 4 --cfg_file ./cfgs/kitti_models/upidet.yaml
```

**Training Parameters:**
- `--batch_size`: Override config batch size
- `--epochs`: Override number of training epochs
- `--workers`: Number of dataloader workers (default: 0)
- `--ckpt`: Resume from checkpoint
- `--pretrained_model`: Load pretrained weights
- `--extra_tag`: Tag for experiment naming (default: 'default')
- `--sync_bn`: Use synchronized batch normalization
- `--fix_random_seed`: Fix random seed for reproducibility

### Testing

**Evaluate All Checkpoints (Single GPU):**
```bash
cd tools
python test.py --eval_all --cfg_file ./cfgs/kitti_models/upidet.yaml
```

**Multi-GPU Testing (4 GPUs):**
```bash
cd tools
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/dist_test.sh 4 --eval_all --cfg_file ./cfgs/kitti_models/upidet.yaml
```

**Evaluate Specific Checkpoint:**
```bash
cd tools
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/dist_test.sh 4 \
    --cfg_file ./cfgs/kitti_models/upidet.yaml \
    --ckpt ../output/upidet/default/ckpt/checkpoint_epoch_80.pth
```

## Code Architecture

### Core Components

**Detector Pipeline (pcdet/models/detectors/):**
- UPIDet model maps to `Point3DSSD` class in point_3dssd.py:23
- Inherits from `Detector3DTemplate` which provides the base detection framework
- Module execution follows: Backbone3D → PointHead → ROIHead (optional) → PostProcessing
- The forward pass processes batch_dict through module_list sequentially

**3D Backbones (pcdet/models/backbones_3d/):**
- `3DSSD_Backbone` (in pointnet2_backbone.py): PointNet++-based architecture used by UPIDet
- Processes point clouds through Set Abstraction (SA) layers with multi-scale grouping
- Supports different sampling methods: distance FPS ('d-fps'), semantic FPS ('s-fps')
- `IASSD_backbone`: Alternative instance-aware backbone

**Point Heads (pcdet/models/dense_heads/):**
- `PointHeadVote`: Generates vote centers from candidate points
- Performs classification and regression on voted points
- Implements multi-task losses (vote, classification, angle, IoU, corner)

**ROI Heads (pcdet/models/roi_heads/):**
- `PDVHead` (pdv_head.py): Point-Density-Aware refinement head used by UPIDet
- Implements density-aware RoI grid pooling with attention mechanism
- Density confidence prediction module for improved localization
- Target assignment uses IoU-based sampling with configurable FG/BG thresholds

**2D Backbones (pcdet/models/backbones_2d/):**
- Image feature extraction for cross-modal fusion
- Maps features to BEV (Bird's Eye View) representation

### Configuration System

All model configs are in `tools/cfgs/`:
- `kitti_models/upidet.yaml`: Main UPIDet configuration
- `dataset_configs/`: Dataset-specific configurations (KITTI, Waymo, nuScenes, Lyft)
- `waymo_models/`: Waymo-specific model variants

Config inheritance uses `_BASE_CONFIG_` key to extend dataset configs.

### Data Processing Pipeline

**Data Augmentation (pcdet/datasets/augmentor/):**
- `gt_sampling`: Database sampling with PC-Image joint augmentation
- `random_world_flip`: Horizontal flipping along x-axis
- `random_world_rotation`: Random rotation within angle range
- `random_world_scaling`: Random scaling of entire scene

**Data Processors (pcdet/datasets/processor/):**
- `mask_points_and_boxes_outside_range`: Remove out-of-range data
- `sample_points`: Downsample to fixed number of points (16384 for UPIDet)
- `shuffle_points`: Shuffle point order during training

### Custom CUDA Operations

Located in `pcdet/ops/`:
- `iou3d_nms/`: 3D IoU computation and NMS
- `roiaware_pool3d/`: RoI-aware pooling for 3D boxes
- `roipoint_pool3d/`: Point-based RoI pooling
- `pointnet2/`: PointNet++ operations (ball query, grouping, sampling, interpolation)

These are compiled during `python setup.py develop` and require CUDA toolkit.

## Key Implementation Details

### Multi-Modal Data Loading
- Dataset `GET_ITEM_LIST` in config specifies: `['points', 'images', 'calib_matricies', 'segmentation', 'gt_boxes2d']`
- Image augmentation is synchronized with point cloud augmentation when `AUG_WITH_IMAGE: True`
- Calibration matrices handle coordinate transformation between LiDAR and camera spaces

### Training Configuration
- Default batch size: 2 per GPU
- Optimizer: Adam with OneCycle learning rate schedule
- Learning rate: 0.003 with warmup and decay
- Gradient clipping: max norm 10
- Training epochs: 80 for KITTI

### Branch-Specific Workflows
For Waymo dataset development:
1. Checkout `waymo_lidar` branch → train single-modal detector
2. Checkout `waymo` branch → train cross-modal detector using single-modal weights
3. This two-stage approach ensures proper initialization of the LiDAR branch

### Output Structure
```
output/
└── <model_name>/
    └── <extra_tag>/
        ├── ckpt/              # Model checkpoints
        ├── log_train_*.txt    # Training logs
        ├── tensorboard/       # TensorBoard logs
        └── eval/              # Evaluation results
```

## Development Workflow

### Adding New Models
1. Create detector class in `pcdet/models/detectors/`
2. Register in `pcdet/models/detectors/__init__.py` `__all__` dict
3. Create config YAML in `tools/cfgs/<dataset>_models/`
4. Implement required methods: `__init__`, `forward`, `get_training_loss`, `post_processing`

### Debugging Tips
- Use `--fix_random_seed` for reproducible debugging
- Single GPU training is easier to debug than distributed
- Check data loading by examining `batch_dict` keys in forward pass
- Verify CUDA operations are built correctly: import and test `pcdet.ops` modules

### Working with Configs
- Override config values via `--set` flag: `--set OPTIMIZATION.BATCH_SIZE_PER_GPU 4`
- Model name in config (`MODEL.NAME`) must match detector registry
- Dataset config inheritance allows sharing common settings across models
