#!/bin/bash
# startup.sh — Creates symlinks from ComfyUI model dirs to Network Volume,
# then starts the Python handler (which launches ComfyUI internally).
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/runpod-volume/models}"
COMFYUI_PATH="${COMFYUI_PATH:-/app/ComfyUI}"

echo "=========================================="
echo " comfyui-runpod startup"
echo "=========================================="
echo "MODEL_DIR    : ${MODEL_DIR}"
echo "COMFYUI_PATH : ${COMFYUI_PATH}"
echo "=========================================="

# 1. Create directory structure on Network Volume
for d in \
    "${MODEL_DIR}/checkpoints" \
    "${MODEL_DIR}/diffusion_models" \
    "${MODEL_DIR}/text_encoders" \
    "${MODEL_DIR}/vae" \
    "${MODEL_DIR}/clip" \
    "${MODEL_DIR}/loras" \
    "${MODEL_DIR}/unet"
do
    mkdir -p "$d"
done

# 2. Symlink ComfyUI model dirs to Network Volume
ln -sfn "${MODEL_DIR}/checkpoints"      "${COMFYUI_PATH}/models/checkpoints"
ln -sfn "${MODEL_DIR}/diffusion_models" "${COMFYUI_PATH}/models/diffusion_models"
ln -sfn "${MODEL_DIR}/text_encoders"    "${COMFYUI_PATH}/models/text_encoders"
ln -sfn "${MODEL_DIR}/vae"              "${COMFYUI_PATH}/models/vae"
ln -sfn "${MODEL_DIR}/clip"             "${COMFYUI_PATH}/models/clip"
ln -sfn "${MODEL_DIR}/loras"            "${COMFYUI_PATH}/models/loras"
ln -sfn "${MODEL_DIR}/unet"             "${COMFYUI_PATH}/models/unet"

echo "[startup] Symlinks created."

# 3. Verify expected models exist (warn, don't fail)
check_model() {
    local path="$1" label="$2"
    if [ -f "$path" ]; then
        echo "[startup] OK      : $label"
    else
        echo "[startup] MISSING : $label -- place it at $path"
    fi
}

check_model "${MODEL_DIR}/diffusion_models/flux-2-klein-9b-fp8.safetensors" "Flux.2 Klein 9B UNet"
check_model "${MODEL_DIR}/text_encoders/qwen_3_8b_fp8mixed.safetensors"     "Qwen 3 8B text encoder"
check_model "${MODEL_DIR}/vae/flux2-vae.safetensors"                        "Flux.2 VAE"

echo "[startup] Starting Python handler..."
exec python3 /app/handler.py
