# UPIDet Docker Container Guide

Docker 컨테이너를 사용하여 UPIDet 환경을 쉽게 배포하고 Active Learning 실험을 수행할 수 있습니다.

## 📦 컨테이너 구성

### 포함 항목
- ✅ CUDA 11.7 + cuDNN
- ✅ Python 3.8.20
- ✅ PyTorch 1.10.2+cu113
- ✅ spconv-cu111==2.1.25
- ✅ UPIDet 코드베이스 (CUDA extensions 빌드됨)
- ✅ **학습된 checkpoint** (`checkpoint_epoch_80.pth`, 287MB)
- ✅ 모든 Python dependencies

### Volume Mount (컨테이너 외부)
- 📁 KITTI 데이터셋 → `/data/kitti` (호스트: 사용자의 KITTI 데이터 경로)
  - `training/`, `testing/` 디렉토리와 `*.pkl` 파일이 모두 포함된 경로
- 📁 Waymo 데이터셋 → `/data/waymo` (선택적)
- 📁 Output 결과 → `./docker_output`

## 🚀 Quick Start

### 0. 데이터셋 준비

사용하기 전에 KITTI 데이터셋이 다음 구조로 준비되어야 합니다:

```
/path/to/your/kitti/
├── training/
│   ├── calib/
│   ├── image_2/
│   ├── label_2/
│   └── velodyne/
├── testing/
│   ├── calib/
│   ├── image_2/
│   └── velodyne/
├── ImageSets/ (선택)
├── kitti_infos_train.pkl
├── kitti_infos_val.pkl
├── kitti_infos_test.pkl
└── kitti_dbinfos_train.pkl
```

`.pkl` 파일 생성 방법은 [CLAUDE.md](CLAUDE.md)의 "Dataset Preparation" 섹션을 참고하세요.

### 1. 사전 요구사항

```bash
# NVIDIA Docker 설치 확인
docker --version
nvidia-docker --version  # 또는 docker run --gpus all

# GPU 확인
nvidia-smi
```

### 2. 컨테이너 빌드

```bash
cd /home/svdeepflow/UPIDet

# Docker 이미지 빌드 (약 10-15분 소요)
docker build -t upidet:latest .

# 빌드 확인
docker images | grep upidet
# 예상 크기: ~7-8GB
```

### 3. 컨테이너 실행

#### Option A: Docker Compose 사용 (권장)

```bash
# 백그라운드 실행
docker-compose up -d upidet

# 컨테이너 진입
docker-compose exec upidet bash

# 종료
docker-compose down
```

#### Option B: Docker Run 직접 사용

```bash
# 대화형 모드로 실행
docker run --gpus all -it \
  --name upidet-container \
  --shm-size=16g \
  -v /path/to/your/kitti:/data/kitti:ro \
  -v $(pwd)/docker_output:/workspace/UPIDet/output \
  upidet:latest bash

# 백그라운드 실행 (서비스로)
docker run --gpus all -d \
  --name upidet-service \
  --shm-size=16g \
  -v /path/to/your/kitti:/data/kitti:ro \
  -v $(pwd)/docker_output:/workspace/UPIDet/output \
  upidet:latest tail -f /dev/null

# 실행 중인 컨테이너 접속
docker exec -it upidet-service bash
```

**참고**: `/path/to/your/kitti`는 KITTI 데이터셋 경로로 변경하세요.
- `training/`, `testing/` 디렉토리가 있어야 함
- `kitti_infos_*.pkl`, `kitti_dbinfos_*.pkl` 파일이 같은 디렉토리에 있어야 함

<details>
<summary>특수한 경우: pkl 파일과 raw 데이터가 분리된 경우</summary>

만약 `.pkl` 파일과 raw 데이터가 다른 경로에 있다면 (예: symlink로 연결):

```bash
# 두 경로를 모두 마운트
docker run --gpus all -it \
  --name upidet-container \
  --shm-size=16g \
  -v /path/to/pkl/files:/data/kitti:ro \
  -v /path/to/raw/data:/path/to/raw/data:ro \
  -v $(pwd)/docker_output:/workspace/UPIDet/output \
  upidet:latest bash
```

컨테이너 내에서 symlink가 호스트와 동일한 경로를 가리키도록 해야 합니다.
</details>

```

## 💡 사용 예제

### Inference 실행

```bash
# 컨테이너 내부에서
# 1. 데이터 경로 symlink 생성 (최초 1회)
mkdir -p /workspace/UPIDet/data
ln -sf /data/kitti /workspace/UPIDet/data/kitti

# 2. Inference 실행
cd /workspace/UPIDet/tools

# Single GPU inference
CUDA_VISIBLE_DEVICES=0 \
bash scripts/dist_test.sh 1 \
  --cfg_file ./cfgs/kitti_models/upidet.yaml \
  --ckpt /workspace/UPIDet/checkpoints/checkpoint_epoch_80.pth

# Multi-GPU inference (8 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/dist_test.sh 8 \
  --cfg_file ./cfgs/kitti_models/upidet.yaml \
  --ckpt /workspace/UPIDet/checkpoints/checkpoint_epoch_80.pth
```

### Python 스크립트로 Inference

```python
# example_inference.py
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

# Config 로드
cfg_file = '/workspace/UPIDet/tools/cfgs/kitti_models/upidet.yaml'
cfg_from_yaml_file(cfg_file, cfg)

# 모델 로드
model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=None)
model.load_params_from_file(
    filename='/workspace/UPIDet/checkpoints/checkpoint_epoch_80.pth',
    logger=None,
    to_cpu=False
)
model.cuda()
model.eval()

# 데이터 로드 및 inference
# ... (데이터 로더 구현)
```

### Training 실행

```bash
# 컨테이너 내부에서
# 1. 데이터 경로 symlink 생성 (최초 1회)
mkdir -p /workspace/UPIDet/data
ln -sf /data/kitti /workspace/UPIDet/data/kitti

# 2. MLflow 설정 (환경 변수)
# Option A: MLflow 비활성화 (컨테이너에서 권장)
export USE_MLFLOW=false

# Option B: 로컬 파일 시스템 사용
export MLFLOW_TRACKING_URI=file:///workspace/UPIDet/mlruns

# Option C: 외부 MLflow 서버 사용 (호스트에서)
# export MLFLOW_TRACKING_URI=http://your-mlflow-server:5001

# 3. Training 실행
cd /workspace/UPIDet/tools

# Single GPU training
CUDA_VISIBLE_DEVICES=0 python train.py \
  --cfg_file ./cfgs/kitti_models/upidet.yaml \
  --epochs 80 \
  --extra_tag my_experiment

# Multi-GPU training (8 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/dist_train.sh 8 \
  --cfg_file ./cfgs/kitti_models/upidet.yaml \
  --epochs 80 \
  --extra_tag my_experiment
```

**환경 변수 설명:**
- `USE_MLFLOW`: MLflow 사용 여부 (`true`/`false`, 기본값: `true`)
- `MLFLOW_TRACKING_URI`: MLflow tracking URI (기본값: `http://localhost:5001`)
  - `file:///path/to/mlruns`: 로컬 파일 시스템
  - `http://host:port`: 원격 MLflow 서버