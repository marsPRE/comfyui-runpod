# ============================================================
# ComfyUI RunPod Serverless Worker
# Base: CUDA 12.1 + cuDNN 8 runtime on Ubuntu 22.04
# ============================================================
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

# System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        git \
        curl \
        wget \
        aria2 \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install ComfyUI
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI /app/ComfyUI

# Install PyTorch (CUDA 12.1) + ComfyUI dependencies
RUN pip3 install --no-cache-dir \
        torch==2.3.0 \
        torchvision==0.18.0 \
        torchaudio==2.3.0 \
        --index-url https://download.pytorch.org/whl/cu121

RUN pip3 install --no-cache-dir -r /app/ComfyUI/requirements.txt

# Install handler dependencies
COPY requirements.txt /app/requirements.txt
RUN pip3 install --no-cache-dir -r /app/requirements.txt

# Copy application files
COPY handler.py  /app/handler.py
COPY startup.sh  /app/startup.sh
COPY workflows/  /app/workflows/
RUN chmod +x /app/startup.sh

# ---- Environment defaults ----
ENV MODEL_DIR=/runpod-volume/models
ENV COMFYUI_PORT=8188
ENV COMFYUI_PATH=/app/ComfyUI
ENV HF_TOKEN=""
ENV CIVITAI_TOKEN=""

CMD ["/app/startup.sh"]
