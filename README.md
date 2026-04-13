# comfyui-runpod

> RunPod Serverless worker — ComfyUI mit Flux.1-dev und LoRA-Support

---

## Deutsch

### Überblick

Dieses Projekt stellt ComfyUI als RunPod Serverless-Endpunkt bereit.  
Modelle (Flux.1-dev, VAE, CLIP) werden beim ersten Start auf das Network Volume heruntergeladen und dort gecacht — folgende Starts sind sofort bereit.

### Features

- NVIDIA CUDA 12.1 + cuDNN 8 Basis-Image
- ComfyUI mit Flux.1-dev (Text-zu-Bild)
- Network Volume Caching für alle Modelle (~26 GB gesamt)
- LoRA-Support (Dateien in `/runpod-volume/models/loras/`)
- Handler akzeptiert beliebige ComfyUI Workflow-JSONs
- Rückgabe der generierten Bilder als base64 Data-URLs

### Deployment auf RunPod

1. **Repository forken** und GitHub Actions aktivieren
2. **HF_TOKEN** als Secret im Repo hinterlegen (für Flux-Download)
3. **GHCR-Paket öffentlich stellen**
4. **Network Volume erstellen** (min. 100 GB) und Modelle vorher herunterladen
5. **RunPod Serverless Endpunkt erstellen:**
   - Container Image: `ghcr.io/<dein-user>/comfyui-runpod:latest`
   - GPU: RTX 4090 (min. 24 GB VRAM)
   - Min Workers: 0 | Max Workers: 1
   - Idle Timeout: 60 s
   - Network Volume mounten auf `/runpod-volume`
   - Umgebungsvariable: `HF_TOKEN=hf_...`

### Verwendung

```bash
export RUNPOD_API_KEY=dein_api_key
export RUNPOD_ENDPOINT_ID=dein_endpoint_id

# Bild generieren und speichern
python client.py --save bild.png "ein Drache über einer futuristischen Stadt"

# Mit LoRA
python client.py --lora mein_style.safetensors --lora-strength 0.8 \
    "portrait of a warrior"

# Benutzerdefinierte Auflösung und Schritte
python client.py --width 1280 --height 720 --steps 30 "landscape at sunset"
```

---

## English

### Overview

This project deploys ComfyUI as a RunPod Serverless endpoint.  
Models (Flux.1-dev, VAE, CLIP) are downloaded to the Network Volume on first startup and cached — subsequent starts are immediately ready.

### Features

- NVIDIA CUDA 12.1 + cuDNN 8 base image
- ComfyUI with Flux.1-dev (text-to-image)
- Network Volume caching for all models (~26 GB total)
- LoRA support (place files in `/runpod-volume/models/loras/`)
- Handler accepts any ComfyUI workflow JSON
- Returns generated images as base64 data-URLs

### Network Volume Model Layout

```
/runpod-volume/models/
├── unet/
│   └── flux1-dev.safetensors       (~24 GB)
├── vae/
│   └── ae.safetensors              (~335 MB)
├── clip/
│   ├── clip_l.safetensors          (~246 MB)
│   └── t5xxl_fp16.safetensors      (~9.8 GB)
└── loras/                          (your LoRA files)
```

### Environment Variables

| Variable        | Default                | Description                        |
|-----------------|------------------------|------------------------------------|
| `MODEL_DIR`     | `/runpod-volume/models`| Root model cache directory         |
| `COMFYUI_PORT`  | `8188`                 | Internal ComfyUI server port       |
| `COMFYUI_PATH`  | `/app/ComfyUI`         | ComfyUI installation path          |
| `HF_TOKEN`      | *(required)*           | HuggingFace token for model access |
| `CIVITAI_TOKEN` | *(optional)*           | CivitAI token for LoRA downloads   |

### Job Input Schema

```json
{
  "input": {
    "prompt":          "a beautiful landscape",
    "negative_prompt": "blurry, low quality",
    "seed":            42,
    "width":           1024,
    "height":          1024,
    "steps":           20,
    "cfg":             3.5,
    "lora_name":       "my_style.safetensors",
    "lora_strength":   0.8,
    "workflow_name":   "flux_txt2img.json"
  }
}
```

Alternatively pass a full ComfyUI API workflow under `"workflow"`.

### Deployment on RunPod

1. **Fork this repository** and enable GitHub Actions
2. **Add `HF_TOKEN`** as a repository secret
3. **Make the GHCR package public**
4. **Create Network Volume** (min. 100 GB)
5. **Pre-populate models** using a temporary RunPod pod mounted to the same volume
6. **Create RunPod Serverless Endpoint:**
   - Container Image: `ghcr.io/<your-user>/comfyui-runpod:latest`
   - GPU: RTX 4090 (min. 24 GB VRAM)
   - Min Workers: 0 | Max Workers: 1
   - Idle Timeout: 60 s
   - Mount Network Volume at `/runpod-volume`
   - Set `HF_TOKEN` environment variable

### License

MIT
