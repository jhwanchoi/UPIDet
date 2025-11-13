# UPIDet Makefile
# Complete automation for environment setup and training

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
KINS_FOLDER_URL := https://drive.google.com/drive/folders/1cyFt9MqHnKK620IKbRuTN6SiEvJP6r8d

# Environment versions (tested and working)
PYTHON_VERSION := 3.8.20
PYTORCH_VERSION := 1.10.2+cu113
SPCONV_VERSION := spconv-cu111==2.1.25
CUDA_VERSION := 11.7

BATCH_SIZE := 2
NGPUS := 8

# CUDA paths
CUDA_HOME := /usr/local/cuda-$(CUDA_VERSION)
export PATH := $(CUDA_HOME)/bin:$(PATH)
export LD_LIBRARY_PATH := $(CUDA_HOME)/lib64:$(LD_LIBRARY_PATH)

# ============================================================================
# PHONY Targets
# ============================================================================

.PHONY: help setup setup-all setup-cuda setup-uv setup-aws check-env check-aws \
        prepare-data download-model download-kins apply-kins \
        train train-multi-gpu test test-multi-gpu demo demo-save clean

# ============================================================================
# Help
# ============================================================================

help: ## Show this help message
	@echo "UPIDet - Makefile Commands"
	@echo "=============================="
	@echo ""
	@echo "🚀 Quick Start (Complete Setup):"
	@echo "  make setup-all          - Full automated setup (CUDA → UV → Python → Data → AWS)"
	@echo ""
	@echo "⚙️  Setup Commands (Step-by-step):"
	@echo "  make setup-cuda         - Install CUDA $(CUDA_VERSION) toolkit"
	@echo "  make setup-uv           - Install UV package manager"
	@echo "  make setup              - Setup Python environment and dependencies"
	@echo "  make setup-aws          - Configure AWS credentials for MLflow"
	@echo "  make check-env          - Verify environment setup"
	@echo "  make check-aws          - Check AWS credentials"
	@echo ""
	@echo "📦 Data Preparation:"
	@echo "  make prepare-data       - Generate KITTI info files"
	@echo "  make download-kins      - Download KINS segmentation data"
	@echo "  make apply-kins         - Apply KINS data (replace pkl files)"
	@echo "  make download-model     - Download pretrained model (287MB)"
	@echo ""
	@echo "🎯 Training:"
	@echo "  make train              - Single GPU training"
	@echo "  make train-multi-gpu    - Multi-GPU training (default: $(NGPUS) GPUs)"
	@echo ""
	@echo "🧪 Testing & Demo:"
	@echo "  make test               - Evaluate on validation set"
	@echo "  make test-multi-gpu     - Multi-GPU evaluation"
	@echo "  make demo               - Run demo inference (needs display)"
	@echo "  make demo-save          - Save demo results (headless mode)"
	@echo ""
	@echo "🧹 Utility:"
	@echo "  make clean              - Clean generated files and caches"
	@echo ""
	@echo "💡 Environment Info:"
	@echo "  Python: $(PYTHON_VERSION) | PyTorch: $(PYTORCH_VERSION) | CUDA: $(CUDA_VERSION)"
	@echo "  spconv: $(SPCONV_VERSION) | GPUs: $(NGPUS)"
	@echo ""

# ============================================================================
# Setup - Complete Automation
# ============================================================================

setup-all: ## Full automated setup (run all setup steps)
	@echo "🚀 Starting complete UPIDet environment setup..."
	@echo "This will take 15-30 minutes depending on download speeds"
	@echo ""
	$(MAKE) setup-cuda
	$(MAKE) setup-uv
	$(MAKE) setup
	@echo ""
	@echo "✅ Environment setup complete!"
	@echo ""
	@echo "📦 Next steps:"
	@echo "  1. Download KITTI dataset manually (see README)"
	@echo "  2. make prepare-data     # Generate info files"
	@echo "  3. make download-kins    # Download KINS data"
	@echo "  4. make apply-kins       # Apply KINS data"
	@echo "  5. make setup-aws        # Configure AWS credentials"
	@echo "  6. make train-multi-gpu  # Start training!"

setup-cuda: ## Install CUDA toolkit
	@echo "==> Checking CUDA $(CUDA_VERSION) installation..."
	@if [ -x "$(CUDA_HOME)/bin/nvcc" ]; then \
		echo "✓ CUDA $(CUDA_VERSION) already installed at $(CUDA_HOME)"; \
		$(CUDA_HOME)/bin/nvcc --version; \
	else \
		echo "❌ CUDA $(CUDA_VERSION) not found at $(CUDA_HOME)"; \
		echo ""; \
		echo "Please install CUDA $(CUDA_VERSION) toolkit:"; \
		echo ""; \
		echo "  cd /tmp"; \
		echo "  wget https://developer.download.nvidia.com/compute/cuda/$(CUDA_VERSION).0/local_installers/cuda_$(CUDA_VERSION).0_515.43.04_linux.run"; \
		echo "  sudo sh cuda_$(CUDA_VERSION).0_515.43.04_linux.run --toolkit --silent --override"; \
		echo ""; \
		echo "Then run this command again."; \
		exit 1; \
	fi

setup-uv: ## Install UV package manager
	@echo "==> Checking UV installation..."
	@if command -v uv &> /dev/null; then \
		echo "✓ UV already installed: $$(uv --version)"; \
	else \
		echo "Installing UV..."; \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
		echo "✓ UV installed: $$($(UV) --version)"; \
		echo "Note: You may need to restart your shell or run:"; \
		echo "  source $$HOME/.cargo/env"; \
	fi

setup: ## Setup Python environment and dependencies
	@echo "==> Setting up UPIDet environment..."
	@echo ""
	@echo "Configuration:"
	@echo "  Python: $(PYTHON_VERSION)"
	@echo "  PyTorch: $(PYTORCH_VERSION)"
	@echo "  spconv: $(SPCONV_VERSION)"
	@echo "  CUDA: $(CUDA_VERSION)"
	@echo ""
	@if [ ! -x "$(CUDA_HOME)/bin/nvcc" ]; then \
		echo "❌ ERROR: CUDA not found. Run 'make setup-cuda' first"; \
		exit 1; \
	fi
	@echo "Step 1/7: Creating Python $(PYTHON_VERSION) virtual environment..."
	@if [ ! -d ".venv" ]; then \
		$(UV) python install $(PYTHON_VERSION); \
		$(UV) venv --python $(PYTHON_VERSION); \
		echo "✓ Virtual environment created"; \
	else \
		echo "✓ Using existing .venv"; \
	fi
	@echo ""
	@echo "Step 2/7: Installing PyTorch $(PYTORCH_VERSION)..."
	$(UV) pip install torch==$(PYTORCH_VERSION) torchvision==0.11.3+cu113 torchaudio==0.10.2+cu113 \
		-f https://download.pytorch.org/whl/cu113/torch_stable.html
	@echo "✓ PyTorch installed"
	@echo ""
	@echo "Step 3/7: Installing spconv..."
	$(UV) pip install $(SPCONV_VERSION)
	@echo "✓ spconv installed"
	@echo ""
	@echo "Step 4/7: Installing setuptools and wheel..."
	$(UV) pip install setuptools wheel
	@echo "✓ setuptools and wheel installed"
	@echo ""
	@echo "Step 5/7: Installing dependencies (excluding pcdet)..."
	@python3 -c "with open('requirements.txt', 'r') as f: lines = [l for l in f if not l.startswith('-e file://')]; \
		with open('.requirements_filtered.txt', 'w') as out: out.writelines(lines)"
	$(UV) pip install -r .requirements_filtered.txt
	@rm -f .requirements_filtered.txt
	@echo "✓ Dependencies installed"
	@echo ""
	@echo "Step 6/7: Building CUDA extensions..."
	@rm -rf build/ pcdet.egg-info/
	$(UV) pip install --no-build-isolation -e .
	@echo "✓ CUDA extensions built"
	@echo ""
	@echo "Step 7/7: Verifying installation..."
	@$(MAKE) check-env
	@echo ""
	@echo "✅ Setup complete!"
	@echo ""
	@echo "Next: make prepare-data (after downloading KITTI dataset)"

setup-aws: ## Configure AWS credentials for MLflow
	@echo "==> Configuring AWS credentials for MLflow..."
	@echo ""
	@if [ -f "$$HOME/.aws/credentials" ]; then \
		echo "✓ AWS credentials file exists"; \
		$(MAKE) check-aws; \
	else \
		echo "AWS credentials not found."; \
		echo ""; \
		echo "Please run: aws configure"; \
		echo ""; \
		echo "Or manually create ~/.aws/credentials:"; \
		echo "  mkdir -p ~/.aws"; \
		echo "  cat > ~/.aws/credentials << EOF"; \
		echo "  [default]"; \
		echo "  aws_access_key_id = YOUR_ACCESS_KEY"; \
		echo "  aws_secret_access_key = YOUR_SECRET_KEY"; \
		echo "  EOF"; \
		echo ""; \
		exit 1; \
	fi

check-env: ## Check environment setup
	@echo "==> Checking environment..."
	@echo ""
	@echo "UV & Python:"
	@$(UV) --version
	@$(PYTHON) --version
	@echo ""
	@echo "CUDA:"
	@if [ -x "$(CUDA_HOME)/bin/nvcc" ]; then \
		$(CUDA_HOME)/bin/nvcc --version | head -n 4; \
	else \
		echo "  ❌ CUDA not found at $(CUDA_HOME)"; \
	fi
	@echo ""
	@echo "PyTorch:"
	@$(PYTHON) -c "import torch; print('  Version:', torch.__version__); print('  CUDA available:', torch.cuda.is_available()); print('  CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A'); print('  Num GPUs:', torch.cuda.device_count())"
	@echo ""
	@echo "spconv:"
	@$(PYTHON) -c "import spconv; print('  Version:', spconv.__version__)"
	@echo ""
	@echo "PCDet:"
	@$(PYTHON) -c "import pcdet; print('  Version:', pcdet.__version__)"
	@echo ""
	@echo "CUDA Extensions:"
	@$(PYTHON) -c "from pcdet.ops.iou3d_nms import iou3d_nms_utils; print('  ✓ iou3d_nms: OK')" 2>&1 || echo "  ❌ iou3d_nms: FAILED"
	@$(PYTHON) -c "from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils; print('  ✓ roiaware_pool3d: OK')" 2>&1 || echo "  ❌ roiaware_pool3d: FAILED"
	@$(PYTHON) -c "from pcdet.ops.pointnet2.pointnet2_batch import pointnet2_utils; print('  ✓ pointnet2: OK')" 2>&1 || echo "  ❌ pointnet2: FAILED"
	@echo ""
	@echo "✅ Environment check complete!"

check-aws: ## Check AWS credentials
	@echo "==> Checking AWS credentials..."
	@if [ -f "$$HOME/.aws/credentials" ]; then \
		echo "✓ Credentials file exists: $$HOME/.aws/credentials"; \
		if command -v aws &> /dev/null; then \
			echo "✓ AWS CLI installed"; \
			aws sts get-caller-identity 2>&1 > /dev/null && echo "✓ Credentials valid" || echo "⚠️  Credentials may be invalid"; \
		else \
			echo "⚠️  AWS CLI not installed (optional)"; \
		fi; \
	else \
		echo "❌ AWS credentials not found"; \
		echo "Run: make setup-aws"; \
	fi

# ============================================================================
# Data Preparation
# ============================================================================

download-kitti: ## Download KITTI dataset (requires aria2c and ~41GB space)
	@echo "==> Downloading KITTI 3D Object Detection dataset..."
	@echo "This will download ~41GB of data (velodyne: 29GB, image_2: 12GB)"
	@echo ""
	@if ! command -v aria2c &> /dev/null; then \
		echo "❌ ERROR: aria2c is required for downloading large KITTI files"; \
		echo ""; \
		echo "Please install aria2c:"; \
		echo "  sudo apt-get update"; \
		echo "  sudo apt-get install -y aria2"; \
		echo ""; \
		echo "aria2c provides multi-threaded downloads (16x faster than wget)"; \
		exit 1; \
	fi
	@echo "✓ aria2c found: $$(aria2c --version | head -n 1)"
	@echo ""
	@mkdir -p /tmp/kitti_download
	@cd /tmp/kitti_download && \
	echo "Downloading velodyne point clouds (29GB, ~5-10 min with aria2c)..."; \
	aria2c -x 16 -s 16 https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_velodyne.zip -o data_object_velodyne.zip && \
	echo "✓ Velodyne downloaded" && \
	echo "" && \
	echo "Downloading image_2 (12GB, ~3-5 min with aria2c)..."; \
	aria2c -x 16 -s 16 https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip -o data_object_image_2.zip && \
	echo "✓ Image_2 downloaded" && \
	echo "" && \
	echo "Downloading calibration (16MB)..."; \
	aria2c -x 16 -s 16 https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_calib.zip -o data_object_calib.zip && \
	echo "✓ Calibration downloaded" && \
	echo "" && \
	echo "Downloading labels (5MB)..."; \
	aria2c -x 16 -s 16 https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip -o data_object_label_2.zip && \
	echo "✓ Labels downloaded"
	@echo ""
	@echo "✓ All downloads complete! Extracting..."
	@cd /tmp/kitti_download && \
	echo "Extracting velodyne..." && unzip -q data_object_velodyne.zip && \
	echo "Extracting image_2..." && unzip -q data_object_image_2.zip && \
	echo "Extracting calib..." && unzip -q data_object_calib.zip && \
	echo "Extracting labels..." && unzip -q data_object_label_2.zip
	@echo "✓ Extraction complete!"
	@echo ""
	@echo "Moving to $(KITTI_DIR)..."
	@mkdir -p $(KITTI_DIR)
	@if [ -d "/tmp/kitti_download/training" ]; then \
		mv /tmp/kitti_download/training $(KITTI_DIR)/ || cp -r /tmp/kitti_download/training $(KITTI_DIR)/; \
	fi
	@if [ -d "/tmp/kitti_download/testing" ]; then \
		mv /tmp/kitti_download/testing $(KITTI_DIR)/ || cp -r /tmp/kitti_download/testing $(KITTI_DIR)/; \
	fi
	@rm -rf /tmp/kitti_download/*.zip
	@echo "✓ KITTI dataset installed to $(KITTI_DIR)/"
	@echo ""
	@echo "Dataset structure:"
	@ls -lh $(KITTI_DIR)/
	@echo ""
	@echo "Next: make prepare-data"

prepare-data: ## Generate KITTI info files
	@echo "==> Generating KITTI info files..."
	@if [ ! -d "$(KITTI_DIR)/training/velodyne" ]; then \
		echo "❌ ERROR: KITTI training data not found at $(KITTI_DIR)/training/"; \
		echo ""; \
		echo "Please download KITTI 3D Object Detection dataset:"; \
		echo "  http://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d"; \
		echo ""; \
		echo "Required files:"; \
		echo "  - Left color images (12 GB)"; \
		echo "  - Velodyne point clouds (29 GB)"; \
		echo "  - Camera calibration (16 MB)"; \
		echo "  - Training labels (5 MB)"; \
		echo ""; \
		echo "Then organize as:"; \
		echo "  $(KITTI_DIR)/training/{calib,velodyne,label_2,image_2}"; \
		echo "  $(KITTI_DIR)/testing/{calib,velodyne,image_2}"; \
		exit 1; \
	fi
	@echo "Generating info files (this may take a few minutes)..."
	$(PYTHON) -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
	@echo ""
	@echo "✓ Info files generated:"
	@ls -lh $(KITTI_DIR)/*.pkl
	@echo ""
	@echo "⚠️  IMPORTANT: UPIDet requires KINS segmentation data!"
	@echo "Next step: make download-kins"

download-kins: ## Download KINS segmentation data
	@echo "==> Downloading KINS segmentation data..."
	@if [ -d "/tmp/kins_download/upidet_release" ]; then \
		echo "⚠️  KINS data already downloaded in /tmp/kins_download"; \
		echo "Run 'make apply-kins' to apply it"; \
	else \
		echo "This will download ~600MB from Google Drive..."; \
		mkdir -p /tmp/kins_download; \
		cd /tmp/kins_download && $(UV) run gdown --folder $(KINS_FOLDER_URL); \
		echo ""; \
		echo "✓ KINS data downloaded to /tmp/kins_download/upidet_release/"; \
		ls -lh /tmp/kins_download/upidet_release/*.pkl; \
		echo ""; \
		echo "Next: make apply-kins"; \
	fi

apply-kins: ## Apply KINS data (replace pkl files)
	@echo "==> Applying KINS segmentation data..."
	@if [ ! -d "/tmp/kins_download/upidet_release" ]; then \
		echo "❌ ERROR: KINS data not found"; \
		echo "Run: make download-kins"; \
		exit 1; \
	fi
	@echo "Backing up original pkl files..."
	@mkdir -p $(KITTI_DIR)/backup_original_pkl
	@cp $(KITTI_DIR)/kitti_dbinfos_train.pkl $(KITTI_DIR)/backup_original_pkl/ 2>/dev/null || true
	@cp $(KITTI_DIR)/kitti_infos_train.pkl $(KITTI_DIR)/backup_original_pkl/ 2>/dev/null || true
	@cp $(KITTI_DIR)/kitti_infos_val.pkl $(KITTI_DIR)/backup_original_pkl/ 2>/dev/null || true
	@echo "Copying KINS pkl files..."
	@cp /tmp/kins_download/upidet_release/kitti_dbinfos_train.pkl $(KITTI_DIR)/
	@cp /tmp/kins_download/upidet_release/kitti_infos_train.pkl $(KITTI_DIR)/
	@cp /tmp/kins_download/upidet_release/kitti_infos_val.pkl $(KITTI_DIR)/
	@echo ""
	@echo "✓ KINS data applied successfully!"
	@echo "Updated files:"
	@ls -lh $(KITTI_DIR)/kitti_dbinfos_train.pkl
	@ls -lh $(KITTI_DIR)/kitti_infos_train.pkl
	@ls -lh $(KITTI_DIR)/kitti_infos_val.pkl
	@echo ""
	@echo "Original files backed up to: $(KITTI_DIR)/backup_original_pkl/"
	@echo ""
	@echo "✅ Data preparation complete!"
	@echo "Next: make setup-aws (if not done), then make train-multi-gpu"

download-model: ## Download pretrained model
	@echo "==> Downloading pretrained model..."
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
