# UPIDet Makefile
# Based on INSTALL.md - Clean setup from scratch

SHELL := /bin/bash

# ============================================================================
# Configuration
# ============================================================================

UV := $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
PYTHON := $(UV) run python
PIP := $(UV) pip install

PROJECT_ROOT := $(shell pwd)
TOOLS_DIR := $(PROJECT_ROOT)/tools
DATA_DIR := $(PROJECT_ROOT)/data
KITTI_DIR := $(DATA_DIR)/kitti
PRETRAINED_DIR := $(PROJECT_ROOT)/pretrained_models

CONFIG_FILE := cfgs/kitti_models/upidet.yaml
CKPT_PATH := $(PRETRAINED_DIR)/checkpoint_epoch_80.pth
MODEL_URL := https://drive.google.com/file/d/1clUCPAixSAAad5aSH08zJr32-8o--P0u/view?usp=sharing

BATCH_SIZE := 2
NGPUS := 4

# ============================================================================
# PHONY Targets
# ============================================================================

.PHONY: help setup check-env prepare-data download-model test demo demo-save clean

# ============================================================================
# Help
# ============================================================================

help: ## Show this help message
	@echo "UPIDet - Makefile Commands"
	@echo "=========================="
	@echo ""
	@echo "Setup Commands:"
	@echo "  make setup              - Setup environment from scratch"
	@echo "  make check-env          - Check environment setup"
	@echo ""
	@echo "Data Preparation:"
	@echo "  make prepare-data       - Generate KITTI info files"
	@echo "  make download-model     - Show instructions to download pretrained model"
	@echo ""
	@echo "Inference Commands:"
	@echo "  make demo               - Run demo inference (needs X11/GUI)"
	@echo "  make demo-save          - Run demo and save results (for SSH)"
	@echo "  make test               - Run evaluation on validation set"
	@echo "  make test-multi-gpu     - Run multi-GPU evaluation (default: 4 GPUs)"
	@echo ""
	@echo "Utility Commands:"
	@echo "  make clean              - Clean generated files and caches"
	@echo ""

# ============================================================================
# Setup
# ============================================================================

setup: ## Setup environment from scratch
	@echo "==> Setting up UPIDet environment..."
	@echo ""
	@echo "This will:"
	@echo "  1. Create Python 3.9 virtual environment"
	@echo "  2. Install PyTorch 1.10.2 + CUDA 11.3"
	@echo "  3. Install spconv-cu113"
	@echo "  4. Install dependencies"
	@echo "  5. Build CUDA extensions (requires CUDA toolkit 11.7)"
	@echo ""
	@read -p "Continue? [Y/n] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Nn]$$ ]]; then \
		echo "Setup cancelled."; \
		exit 1; \
	fi
	@echo ""
	@echo "Step 1/6: Creating virtual environment (Python 3.9)..."
	@if [ ! -d ".venv" ]; then \
		$(UV) venv --python 3.9; \
		echo "✓ Virtual environment created"; \
	else \
		echo "✓ Using existing .venv"; \
	fi
	@echo ""
	@echo "Step 2/6: Installing PyTorch 1.10.2 + CUDA 11.3..."
	$(UV) pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 torchaudio==0.10.2+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
	@echo "✓ PyTorch installed"
	@echo ""
	@echo "Step 3/6: Installing spconv..."
	$(UV) pip install spconv-cu113
	@echo "✓ spconv installed"
	@echo ""
	@echo "Step 4/6: Installing dependencies..."
	$(UV) pip install -r requirements.txt
	$(UV) pip install open3d mayavi
	$(UV) pip install opencv-python pycocotools gdown
	@echo "Fixing numpy version (opencv upgrades to 2.x, numba needs <1.22)..."
	$(UV) pip install "numpy>=1.21,<1.22"
	@echo "Installing kornia (compatible with PyTorch 1.10.2)..."
	$(UV) pip install "kornia<0.6"
	@echo "Fixing numba/llvmlite versions (PyTorch 1.10.2 compatibility)..."
	$(UV) pip install numba==0.53.1 llvmlite==0.36.0
	@echo "✓ Dependencies installed"
	@echo ""
	@echo "Step 5/6: Patching PyTorch CUDA version check..."
	@PYTORCH_PATH=$$($(PYTHON) -c "import torch; import os; print(os.path.dirname(torch.__file__))" 2>/dev/null); \
	CPP_EXT="$$PYTORCH_PATH/utils/cpp_extension.py"; \
	if grep -q "raise RuntimeError(CUDA_MISMATCH_MESSAGE" "$$CPP_EXT"; then \
		sed -i.backup '781s/raise RuntimeError(CUDA_MISMATCH_MESSAGE.format(cuda_str_version, torch.version.cuda))/warnings.warn("CUDA version mismatch: PyTorch {} but building with {}".format(torch.version.cuda, cuda_str_version))/' "$$CPP_EXT"; \
		echo "✓ PyTorch patched to allow CUDA 11.3 + toolkit 11.7"; \
	else \
		echo "✓ PyTorch already patched"; \
	fi
	@echo ""
	@echo "Step 6/6: Building CUDA extensions..."
	@echo "NOTE: Requires CUDA toolkit 11.7 installed"
	@echo "      Install with: sudo apt-get install -y cuda-toolkit-11-7"
	@echo ""
	@if [ ! -x "/usr/local/cuda-11.7/bin/nvcc" ]; then \
		echo "WARNING: CUDA 11.7 not found at /usr/local/cuda-11.7"; \
		echo "Please install it first, then run:"; \
		echo "  PATH=/usr/local/cuda-11.7/bin:\$$PATH LD_LIBRARY_PATH=/usr/local/cuda-11.7/lib64:\$$LD_LIBRARY_PATH uv pip install --no-build-isolation -e ."; \
		exit 1; \
	fi
	PATH=/usr/local/cuda-11.7/bin:$$PATH LD_LIBRARY_PATH=/usr/local/cuda-11.7/lib64:$$LD_LIBRARY_PATH $(UV) pip install --no-build-isolation -e .
	@echo ""
	@echo "✓ Setup complete!"
	@echo ""
	@echo "Verify installation:"
	@echo "  make check-env"

check-env: ## Check environment setup
	@echo "==> Checking environment..."
	@echo ""
	@echo "Python & UV:"
	@$(UV) --version
	@$(PYTHON) --version
	@echo ""
	@echo "PyTorch:"
	@$(PYTHON) -c "import torch; print('  Version:', torch.__version__); print('  CUDA available:', torch.cuda.is_available()); print('  CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"
	@echo ""
	@echo "PCDet:"
	@$(PYTHON) -c "import pcdet; print('  Version:', pcdet.__version__)"
	@echo ""
	@echo "spconv:"
	@$(PYTHON) -c "import spconv; print('  Version:', spconv.__version__)"
	@echo ""
	@echo "CUDA Extensions:"
	@$(PYTHON) -c "from pcdet.ops.iou3d_nms import iou3d_nms_utils; print('  ✓ Loaded successfully')"

# ============================================================================
# Data Preparation
# ============================================================================

prepare-data: ## Generate KITTI info files
	@echo "==> Generating KITTI info files..."
	@if [ ! -d "$(KITTI_DIR)/training/velodyne" ]; then \
		echo "ERROR: KITTI training data not found at $(KITTI_DIR)/training/"; \
		echo "Please download KITTI dataset first."; \
		echo "  http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d"; \
		exit 1; \
	fi
	$(PYTHON) -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
	@echo ""
	@echo "✓ Info files generated:"
	@ls -lh $(KITTI_DIR)/*.pkl 2>/dev/null || echo "  No pkl files found"
	@echo ""
	@echo "NOTE: For training UPIDet, you need KINS segmentation data."
	@echo "Download from: https://drive.google.com/drive/folders/1cyFt9MqHnKK620IKbRuTN6SiEvJP6r8d"
	@echo "Replace the generated pkl files with KINS versions."

download-model: ## Download pretrained model automatically
	@echo "==> Pretrained Model Download"
	@echo ""
	@if [ -f "$(CKPT_PATH)" ]; then \
		echo "✓ Model already exists at: $(CKPT_PATH)"; \
		ls -lh $(CKPT_PATH); \
	else \
		echo "Downloading model (287MB)..."; \
		mkdir -p $(PRETRAINED_DIR); \
		$(UV) run gdown --fuzzy $(MODEL_URL) -O $(CKPT_PATH); \
		echo ""; \
		echo "✓ Model downloaded successfully!"; \
		ls -lh $(CKPT_PATH); \
	fi

# ============================================================================
# Inference
# ============================================================================

demo: ## Run demo inference (visualization)
	@echo "==> Running demo inference..."
	@if [ ! -f "$(CKPT_PATH)" ]; then \
		echo "ERROR: Model not found: $(CKPT_PATH)"; \
		echo "Run 'make download-model' for instructions"; \
		exit 1; \
	fi
	cd $(TOOLS_DIR) && $(PYTHON) demo.py \
		--cfg_file $(CONFIG_FILE) \
		--ckpt $(CKPT_PATH) \
		--data_path $(KITTI_DIR)/training/velodyne \
		--ext .bin

demo-save: ## Run demo and save results to file (for SSH/headless)
	@echo "==> Running demo inference (save mode)..."
	@if [ ! -f "$(CKPT_PATH)" ]; then \
		echo "ERROR: Model not found: $(CKPT_PATH)"; \
		echo "Run 'make download-model' for instructions"; \
		exit 1; \
	fi
	cd $(TOOLS_DIR) && $(PYTHON) demo.py \
		--cfg_file $(CONFIG_FILE) \
		--ckpt $(CKPT_PATH) \
		--data_path $(KITTI_DIR)/training/velodyne \
		--ext .bin \
		--save_to_file \
		--num_samples 5 \
		--output_dir $(PROJECT_ROOT)/output/demo_results
	@echo ""
	@echo "Results saved to: $(PROJECT_ROOT)/output/demo_results"
	@echo "Download these files to visualize locally"

train: ## Train the model
	@echo "==> Starting training..."
	cd $(TOOLS_DIR) && $(PYTHON) train.py \
		--cfg_file $(CONFIG_FILE) \
		--batch_size $(BATCH_SIZE)

train-multi-gpu: ## Train with multiple GPUs
	@echo "==> Starting multi-GPU training ($(NGPUS) GPUs)..."
	@echo "Total batch size: $$(($(NGPUS) * $(BATCH_SIZE)))"
	cd $(TOOLS_DIR) && \
		unset CUDA_VISIBLE_DEVICES && \
		PYTHON_CMD="uv run python" \
		bash scripts/dist_train.sh $(NGPUS) \
		--cfg_file $(CONFIG_FILE) \
		--batch_size $$(($(NGPUS) * $(BATCH_SIZE)))

test: ## Run evaluation on validation set
	@echo "==> Running evaluation..."
	@if [ ! -f "$(CKPT_PATH)" ]; then \
		echo "ERROR: Model not found: $(CKPT_PATH)"; \
		exit 1; \
	fi
	cd $(TOOLS_DIR) && $(PYTHON) test.py \
		--cfg_file $(CONFIG_FILE) \
		--ckpt $(CKPT_PATH) \
		--batch_size $(BATCH_SIZE)

test-multi-gpu: ## Run multi-GPU evaluation
	@echo "==> Running multi-GPU evaluation ($(NGPUS) GPUs)..."
	@if [ ! -f "$(CKPT_PATH)" ]; then \
		echo "ERROR: Model not found: $(CKPT_PATH)"; \
		exit 1; \
	fi
	cd $(TOOLS_DIR) && bash scripts/dist_test.sh $(NGPUS) \
		--cfg_file $(CONFIG_FILE) \
		--ckpt $(CKPT_PATH) \
		--batch_size $(BATCH_SIZE)

# ============================================================================
# Utility
# ============================================================================

clean: ## Clean generated files and caches
	@echo "==> Cleaning..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/
	@echo "✓ Cleaned!"
