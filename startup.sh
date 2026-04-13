#!/bin/bash
# startup.sh — Downloads Flux models to Network Volume if not cached,
# then starts the Python handler (which launches ComfyUI internally).
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/runpod-volume/models}"
COMFYUI_PATH="${COMFYUI_PATH:-/app/ComfyUI}"
HF_TOKEN="${HF_TOKEN:-}"

echo "=========================================="
echo " comfyui-runpod startup"
echo "=========================================="
echo "MODEL_DIR    : ${MODEL_DIR}"
echo "COMFYUI_PATH : ${COMFYUI_PATH}"
echo "=========================================="

# ------------------------------------------------------------------
# 1. Create directory structure on Network Volume
# ------------------------------------------------------------------
for d in \
    "${MODEL_DIR}/checkpoints" \
    "${MODEL_DIR}/vae" \
    "${MODEL_DIR}/clip" \
    "${MODEL_DIR}/loras" \
    "${MODEL_DIR}/unet"
do
    mkdir -p "$d"
done

# Create symlinks from ComfyUI model dirs → Network Volume
ln -sfn "${MODEL_DIR}/checkpoints" "${COMFYUI_PATH}/models/checkpoints"
ln -sfn "${MODEL_DIR}/vae"         "${COMFYUI_PATH}/models/vae"
ln -sfn "${MODEL_DIR}/clip"        "${COMFYUI_PATH}/models/clip"
ln -sfn "${MODEL_DIR}/loras"       "${COMFYUI_PATH}/models/loras"
ln -sfn "${MODEL_DIR}/unet"        "${COMFYUI_PATH}/models/unet"

echo "[startup] Symlinks created."

# ------------------------------------------------------------------
# 2. Download helper (aria2c for speed, fallback to wget)
# ------------------------------------------------------------------
download_if_missing() {
    local dest="$1"
    local url="$2"
    local label="$3"

    if [ -f "${dest}" ]; then
        echo "[startup] CACHED  : ${label}"
    else
        echo "[startup] DOWNLOADING: ${label}"
        mkdir -p "$(dirname "${dest}")"
        if command -v aria2c &>/dev/null; then
            aria2c --console-log-level=warn -x 8 -s 8 -k 1M \
                --header="Authorization: Bearer ${HF_TOKEN}" \
                -o "$(basename "${dest}")" -d "$(dirname "${dest}")" "${url}"
        else
            wget --quiet --show-progress \
                --header="Authorization: Bearer ${HF_TOKEN}" \
                -O "${dest}" "${url}"
        fi
        echo "[startup] DONE    : ${label}"
    fi
}

HF_BASE="https://huggingface.co"

# ------------------------------------------------------------------
# 3. Flux.1-dev — UNet (~24 GB)
# ------------------------------------------------------------------
download_if_missing \
    "${MODEL_DIR}/unet/flux1-dev.safetensors" \
    "${HF_BASE}/black-forest-labs/FLUX.1-dev/resolve/main/flux1-dev.safetensors" \
    "Flux.1-dev UNet"

# ------------------------------------------------------------------
# 4. Flux VAE (~335 MB)
# ------------------------------------------------------------------
download_if_missing \
    "${MODEL_DIR}/vae/ae.safetensors" \
    "${HF_BASE}/black-forest-labs/FLUX.1-dev/resolve/main/ae.safetensors" \
    "Flux VAE"

# ------------------------------------------------------------------
# 5. CLIP models
# ------------------------------------------------------------------
download_if_missing \
    "${MODEL_DIR}/clip/clip_l.safetensors" \
    "${HF_BASE}/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors" \
    "CLIP-L"

download_if_missing \
    "${MODEL_DIR}/clip/t5xxl_fp16.safetensors" \
    "${HF_BASE}/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp16.safetensors" \
    "T5-XXL FP16"

echo "[startup] All models checked."
echo "[startup] Starting Python handler..."
exec python3 /app/handler.py
