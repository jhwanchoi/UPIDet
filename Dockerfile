# =============================================================================
# UPIDet Docker Image
# Cross-modal 3D Object Detection for Active Learning
# =============================================================================

# Stage 1: Builder
# Build CUDA extensions and install dependencies
FROM nvidia/cuda:11.7.1-devel-ubuntu20.04 as builder

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda-11.7
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    build-essential \
    libssl-dev \
    zlib1g-dev \
    libbz2-dev \
    libreadline-dev \
    libsqlite3-dev \
    libncursesw5-dev \
    xz-utils \
    tk-dev \
    libxml2-dev \
    libxmlsec1-dev \
    libffi-dev \
    liblzma-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python 3.8.20
WORKDIR /tmp
RUN wget https://www.python.org/ftp/python/3.8.20/Python-3.8.20.tgz && \
    tar -xzf Python-3.8.20.tgz && \
    cd Python-3.8.20 && \
    ./configure --enable-optimizations --enable-shared && \
    make -j$(nproc) && \
    make altinstall && \
    ldconfig && \
    cd .. && \
    rm -rf Python-3.8.20 Python-3.8.20.tgz

# Set Python 3.8 as default
RUN ln -sf /usr/local/bin/python3.8 /usr/local/bin/python && \
    ln -sf /usr/local/bin/python3.8 /usr/local/bin/python3 && \
    ln -sf /usr/local/bin/pip3.8 /usr/local/bin/pip

# Copy source code
WORKDIR /workspace/UPIDet
COPY . .

# Install PyTorch and dependencies
RUN pip install torch==1.10.2+cu113 --extra-index-url https://download.pytorch.org/whl/cu113 && \
    pip install spconv-cu111==2.1.25 && \
    pip install setuptools wheel && \
    pip install 'numba<0.56'

# Install other dependencies (excluding -e file:// and torch-related packages)
RUN cat requirements_uv_freeze.txt | \
    grep -v "^-e file://" | \
    grep -v "^torch==" | \
    grep -v "^torchaudio==" | \
    grep -v "^torchvision==" | \
    grep -v "^spconv" > /tmp/filtered_requirements.txt && \
    pip install -r /tmp/filtered_requirements.txt

# Build CUDA extensions with explicit architecture list
# RTX 3090: 8.6, A100: 8.0, V100: 7.0
ENV TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6"
RUN pip install --no-build-isolation -e .

# =============================================================================
# Stage 2: Runtime
# Lightweight image with only necessary files
FROM nvidia/cuda:11.7.1-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV CUDA_HOME=/usr/local/cuda-11.7
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install minimal runtime dependencies
RUN apt-get update && apt-get install -y \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Copy Python and installed packages from builder
COPY --from=builder /usr/local/bin/python3.8 /usr/local/bin/python3.8
COPY --from=builder /usr/local/bin/pip3.8 /usr/local/bin/pip3.8
COPY --from=builder /usr/local/lib/python3.8 /usr/local/lib/python3.8
COPY --from=builder /usr/local/lib/libpython3.8.so.1.0 /usr/local/lib/
RUN ldconfig && \
    ln -sf /usr/local/bin/python3.8 /usr/local/bin/python && \
    ln -sf /usr/local/bin/python3.8 /usr/local/bin/python3 && \
    ln -sf /usr/local/bin/pip3.8 /usr/local/bin/pip

# Copy UPIDet code and built extensions
WORKDIR /workspace/UPIDet
COPY --from=builder /workspace/UPIDet/pcdet /workspace/UPIDet/pcdet
COPY --from=builder /workspace/UPIDet/tools /workspace/UPIDet/tools
COPY --from=builder /workspace/UPIDet/setup.py /workspace/UPIDet/setup.py
COPY --from=builder /workspace/UPIDet/README.md /workspace/UPIDet/README.md
COPY --from=builder /workspace/UPIDet/CLAUDE.md /workspace/UPIDet/CLAUDE.md

# Copy trained checkpoint
COPY --from=builder /workspace/UPIDet/output/kitti_models/upidet/default/ckpt/checkpoint_epoch_80.pth \
    /workspace/UPIDet/checkpoints/checkpoint_epoch_80.pth

# Copy config files
COPY --from=builder /workspace/UPIDet/tools/cfgs /workspace/UPIDet/tools/cfgs

# Set environment
ENV PYTHONPATH="/workspace/UPIDet:${PYTHONPATH}"

# Create mount points for data
RUN mkdir -p /data/kitti /data/waymo

# Default command
CMD ["/bin/bash"]

# Metadata
LABEL maintainer="svdeepflow"
LABEL description="UPIDet: Cross-modal 3D Object Detection for Active Learning"
LABEL version="1.0"
LABEL cuda.version="11.7"
LABEL pytorch.version="1.10.2"
